//! Drawing video frames on the GPU. ffmpeg hands over 4:2:0 frames (1.5 bytes per pixel instead of
//! RGBA's 4), and a shader converts them to RGB while drawing. GPU-decoded frames arrive natively
//! as NV12 (2 planes: Y + interleaved UV, 2 texture uploads & samples); CPU-decoded frames arrive
//! natively as planar YUV 4:2:0 (3 planes: Y, U, V), avoiding pixel-format conversions on either
//! side.
//!
//! Frame byte buffers are recycled through a per-video [`FramePool`] to avoid per-frame multi-MB
//! heap allocations and copies.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use eframe::egui::{self, Rect};
use eframe::egui_wgpu::{self, wgpu};

/// GPU textures of a video not drawn for this many egui passes are freed. A video drawn again
/// later gets new ones.
const UNUSED_PASSES: u64 = 600;
/// Run unused-video cleanup at most once every this many passes.
const GC_INTERVAL: u64 = 60;
/// Maximum recycled frame buffers kept per video.
const POOL_LIMIT: usize = 10;

static NEXT_FRAME_SEQ: AtomicU64 = AtomicU64::new(1);

/// Layout of the 4:2:0 bytes inside a [`Frame`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// Two planes: Y (`w * h`), then interleaved UV (`(w / 2) * (h / 2) * 2`). Native NVDEC output.
    Nv12,
    /// Three planes: Y (`w * h`), then U (`(w / 2) * (h / 2)`), then V (`(w / 2) * (h / 2)`).
    /// Native CPU decoder output.
    Yuv420p,
}

/// How a frame's YUV values map to RGB.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub struct Color {
    /// BT.601 matrix (standard-definition video) instead of BT.709.
    pub bt601: bool,
    /// Values use the full 0–255 range instead of the 16–235 "TV" range.
    pub full_range: bool,
}

/// Reusable buffer pool for decoded video frames so reading frames from ffmpeg does zero
/// per-frame allocations and zero extra copies.
#[derive(Clone)]
pub struct FramePool {
    inner: Arc<Mutex<Vec<Vec<u8>>>>,
    bytes: usize,
}

impl FramePool {
    pub fn new(size: [usize; 2]) -> Self {
        Self { inner: Arc::new(Mutex::new(Vec::with_capacity(POOL_LIMIT))), bytes: Frame::bytes(size) }
    }

    /// Take a buffer of `self.bytes` bytes from the pool, or allocate one if empty.
    pub fn acquire(&self) -> Vec<u8> {
        if let Some(mut buf) = self.inner.lock().unwrap().pop() {
            if buf.len() != self.bytes {
                buf.resize(self.bytes, 0);
            }
            return buf;
        }
        vec![0u8; self.bytes]
    }

    /// Wrap an already-filled buffer into a [`Frame`] whose `Drop` returns the buffer to this pool.
    pub fn wrap(&self, size: [usize; 2], data: Vec<u8>, format: PixelFormat, color: Color) -> Frame {
        Frame {
            seq: NEXT_FRAME_SEQ.fetch_add(1, Ordering::Relaxed),
            size,
            data,
            format,
            color,
            pool: Some(Arc::downgrade(&self.inner)),
        }
    }
}

/// One decoded 4:2:0 frame. Both dimensions are even.
pub struct Frame {
    seq: u64,
    pub size: [usize; 2],
    pub data: Vec<u8>,
    pub format: PixelFormat,
    pub color: Color,
    pool: Option<Weak<Mutex<Vec<Vec<u8>>>>>,
}

impl Frame {
    pub fn bytes(size: [usize; 2]) -> usize {
        size[0] * size[1] * 3 / 2
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        if let Some(pool) = self.pool.take().and_then(|w| w.upgrade()) {
            let mut buffers = pool.lock().unwrap();
            if buffers.len() < POOL_LIMIT {
                buffers.push(std::mem::take(&mut self.data));
            }
        }
    }
}

/// Set up the shaders and pipelines. Call once at startup; without it videos draw nothing.
pub fn init(render_state: &egui_wgpu::RenderState) {
    let device = &render_state.device;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("yuv"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let uniform_entry = wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let texture_entry = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let sampler_entry = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    };

    let layout_yuv420p = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("yuv420p"),
        entries: &[uniform_entry, texture_entry(1), texture_entry(2), texture_entry(3), sampler_entry(4)],
    });
    let layout_nv12 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("nv12"),
        entries: &[uniform_entry, texture_entry(1), texture_entry(2), sampler_entry(4)],
    });

    let make_pipeline = |label: &str, layout: &wgpu::BindGroupLayout, entry_point: &str| {
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: render_state.target_format,
                    // Premultiplied alpha, like egui's own shapes.
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, ..Default::default() },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    };

    let pipeline_yuv420p = make_pipeline("yuv420p", &layout_yuv420p, "fs_yuv420p");
    let pipeline_nv12 = make_pipeline("nv12", &layout_nv12, "fs_nv12");

    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("yuv"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    render_state.renderer.write().callback_resources.insert(Resources {
        pipeline_yuv420p,
        layout_yuv420p,
        pipeline_nv12,
        layout_nv12,
        sampler,
        srgb_target: render_state.target_format.is_srgb(),
        videos: HashMap::new(),
        last_gc_pass: 0,
    });
}

struct Resources {
    pipeline_yuv420p: wgpu::RenderPipeline,
    layout_yuv420p: wgpu::BindGroupLayout,
    pipeline_nv12: wgpu::RenderPipeline,
    layout_nv12: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// The window's surface is sRGB, so the shader must output linear colour.
    srgb_target: bool,
    videos: HashMap<u64, Video>,
    last_gc_pass: u64,
}

enum VideoPlanes {
    Nv12([wgpu::Texture; 2]),
    Yuv420p([wgpu::Texture; 3]),
}

struct Video {
    size: [usize; 2],
    format: PixelFormat,
    planes: VideoPlanes,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// Monotonic sequence number of the frame currently uploaded into `planes`.
    shown_seq: u64,
    last_uniforms: Option<Uniforms>,
    last_pass: u64,
}

/// A shape drawing video `id` showing `frame` in `rect`, with corners rounded by `radius`
/// (both in points), turned `turns` quarter turns clockwise. `rect` is the turned size. Painted
/// in order with egui's shapes, so overlays drawn after it cover it.
pub fn shape(id: u64, frame: Arc<Frame>, rect: Rect, radius: f32, turns: u8, pass: u64) -> egui::Shape {
    egui::Shape::Callback(egui_wgpu::Callback::new_paint_callback(rect, Paint { id, frame, rect, radius, turns, pass }))
}

struct Paint {
    id: u64,
    frame: Arc<Frame>,
    rect: Rect,
    radius: f32,
    turns: u8,
    pass: u64,
}

/// Matches `U` in the shader.
#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct Uniforms {
    /// Video rect in pixels: min x, min y, width, height.
    rect: [f32; 4],
    screen: [f32; 2],
    radius: f32,
    /// Bit 0: BT.601. Bit 1: full range. Bit 2: sRGB target. Bits 3 and 4: clockwise quarter turns.
    flags: u32,
}

impl Uniforms {
    fn bytes(&self) -> &[u8] {
        // SAFETY: `repr(C)`, made only of 4-byte fields, so no padding.
        unsafe { std::slice::from_raw_parts((self as *const Self).cast(), size_of::<Self>()) }
    }
}

impl egui_wgpu::CallbackTrait for Paint {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen: &egui_wgpu::ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = resources.get_mut::<Resources>() else { return Vec::new() };
        if self.pass >= res.last_gc_pass + GC_INTERVAL {
            res.last_gc_pass = self.pass;
            res.videos.retain(|_, v| v.last_pass + UNUSED_PASSES >= self.pass);
        }
        let frame = &*self.frame;
        if res.videos.get(&self.id).is_none_or(|v| v.size != frame.size || v.format != frame.format) {
            let video = Video::new(device, res, frame.size, frame.format);
            res.videos.insert(self.id, video);
        }
        let video = res.videos.get_mut(&self.id).expect("inserted above");
        video.last_pass = self.pass;
        if video.shown_seq != frame.seq {
            video.upload(queue, frame);
            video.shown_seq = frame.seq;
        }
        let ppp = screen.pixels_per_point;
        let flags = u32::from(frame.color.bt601)
            | u32::from(frame.color.full_range) << 1
            | u32::from(res.srgb_target) << 2
            | u32::from(self.turns % 4) << 3;
        let uniforms = Uniforms {
            rect: [self.rect.min.x * ppp, self.rect.min.y * ppp, self.rect.width() * ppp, self.rect.height() * ppp],
            screen: [screen.size_in_pixels[0] as f32, screen.size_in_pixels[1] as f32],
            radius: self.radius * ppp,
            flags,
        };
        if video.last_uniforms != Some(uniforms) {
            queue.write_buffer(&video.uniform, 0, uniforms.bytes());
            video.last_uniforms = Some(uniforms);
        }
        Vec::new()
    }

    fn paint(&self, info: egui::PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, resources: &egui_wgpu::CallbackResources) {
        let Some(res) = resources.get::<Resources>() else { return };
        let Some(video) = res.videos.get(&self.id) else { return };
        // egui sets the viewport to the rect clamped to the screen, which would squash a video
        // that's partly off-screen. Use the whole screen and place the quad in the shader;
        // egui's scissor rect still clips it.
        let [w, h] = info.screen_size_px;
        pass.set_viewport(0.0, 0.0, w as f32, h as f32, 0.0, 1.0);
        let pipeline = match video.format {
            PixelFormat::Nv12 => &res.pipeline_nv12,
            PixelFormat::Yuv420p => &res.pipeline_yuv420p,
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &video.bind_group, &[]);
        pass.draw(0..4, 0..1);
    }
}

impl Video {
    fn new(device: &wgpu::Device, res: &Resources, size: [usize; 2], format: PixelFormat) -> Self {
        let [w, h] = size.map(|v| v as u32);
        let make_tex = |w: u32, h: u32, tex_format: wgpu::TextureFormat| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("yuv plane"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: tex_format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("yuv uniforms"),
            size: size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (planes, bind_group) = match format {
            PixelFormat::Nv12 => {
                let y = make_tex(w, h, wgpu::TextureFormat::R8Unorm);
                let uv = make_tex(w / 2, h / 2, wgpu::TextureFormat::Rg8Unorm);
                let y_view = y.create_view(&Default::default());
                let uv_view = uv.create_view(&Default::default());
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("nv12"),
                    layout: &res.layout_nv12,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&y_view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&uv_view) },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&res.sampler) },
                    ],
                });
                (VideoPlanes::Nv12([y, uv]), bind_group)
            }
            PixelFormat::Yuv420p => {
                let planes = [
                    make_tex(w, h, wgpu::TextureFormat::R8Unorm),
                    make_tex(w / 2, h / 2, wgpu::TextureFormat::R8Unorm),
                    make_tex(w / 2, h / 2, wgpu::TextureFormat::R8Unorm),
                ];
                let views = planes.each_ref().map(|p| p.create_view(&Default::default()));
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("yuv420p"),
                    layout: &res.layout_yuv420p,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[0]) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&views[1]) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&views[2]) },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&res.sampler) },
                    ],
                });
                (VideoPlanes::Yuv420p(planes), bind_group)
            }
        };
        Self { size, format, planes, uniform, bind_group, shown_seq: 0, last_uniforms: None, last_pass: 0 }
    }

    fn upload(&self, queue: &wgpu::Queue, frame: &Frame) {
        let [w, h] = frame.size;
        let luma = w * h;
        match &self.planes {
            VideoPlanes::Nv12([y_tex, uv_tex]) => {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: y_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    &frame.data[..luma],
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w as u32), rows_per_image: Some(h as u32) },
                    wgpu::Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 },
                );
                let uv_w = w / 2;
                let uv_h = h / 2;
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: uv_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    &frame.data[luma..luma + uv_w * uv_h * 2],
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some((uv_w * 2) as u32), rows_per_image: Some(uv_h as u32) },
                    wgpu::Extent3d { width: uv_w as u32, height: uv_h as u32, depth_or_array_layers: 1 },
                );
            }
            VideoPlanes::Yuv420p(planes) => {
                let chroma = luma / 4;
                let offsets = [0, luma, luma + chroma];
                let dims = [[w, h], [w / 2, h / 2], [w / 2, h / 2]];
                for ((texture, offset), [pw, ph]) in planes.iter().zip(offsets).zip(dims) {
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                        &frame.data[offset..offset + pw * ph],
                        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pw as u32), rows_per_image: Some(ph as u32) },
                        wgpu::Extent3d { width: pw as u32, height: ph as u32, depth_or_array_layers: 1 },
                    );
                }
            }
        }
    }
}

const SHADER: &str = r"
struct U {
    rect: vec4<f32>,
    screen: vec2<f32>,
    radius: f32,
    flags: u32,
};
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var ty: texture_2d<f32>;
@group(0) @binding(2) var tu: texture_2d<f32>;
@group(0) @binding(3) var tv: texture_2d<f32>;
@group(0) @binding(4) var smp: sampler;

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Out {
    let uv = vec2<f32>(f32(i & 1u), f32(i >> 1u));
    let px = u.rect.xy + uv * u.rect.zw;
    var out: Out;
    out.pos = vec4<f32>(px.x / u.screen.x * 2.0 - 1.0, 1.0 - px.y / u.screen.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

fn sample_uv(in_uv: vec2<f32>) -> vec2<f32> {
    switch (u.flags >> 3u) & 3u {
        case 1u: { return vec2<f32>(in_uv.y, 1.0 - in_uv.x); }
        case 2u: { return vec2<f32>(1.0 - in_uv.x, 1.0 - in_uv.y); }
        case 3u: { return vec2<f32>(1.0 - in_uv.y, in_uv.x); }
        default: { return in_uv; }
    }
}

fn shade_yuv(in_uv: vec2<f32>, y_in: f32, cb_in: f32, cr_in: f32) -> vec4<f32> {
    var y = y_in;
    var cb = cb_in;
    var cr = cr_in;
    if (u.flags & 2u) == 0u {
        y = (y - 16.0 / 255.0) * (255.0 / 219.0);
        cb = cb * (255.0 / 224.0);
        cr = cr * (255.0 / 224.0);
    }
    var rgb: vec3<f32>;
    if (u.flags & 1u) != 0u {
        rgb = vec3<f32>(y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb);
    } else {
        rgb = vec3<f32>(y + 1.5748 * cr, y - 0.1873 * cb - 0.4681 * cr, y + 1.8556 * cb);
    }
    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if (u.flags & 4u) != 0u {
        rgb = to_linear(rgb);
    }
    // Rounded corners: signed distance to the rounded rect, one pixel of anti-aliasing.
    let half = u.rect.zw * 0.5;
    let r = min(u.radius, min(half.x, half.y));
    let p = (in_uv - 0.5) * u.rect.zw;
    let q = abs(p) - half + vec2<f32>(r);
    let d = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
    let a = clamp(0.5 - d, 0.0, 1.0);
    return vec4<f32>(rgb * a, a);
}

@fragment
fn fs_nv12(in: Out) -> @location(0) vec4<f32> {
    let t = sample_uv(in.uv);
    let y = textureSample(ty, smp, t).r;
    let uv = textureSample(tu, smp, t).rg - vec2<f32>(0.5);
    return shade_yuv(in.uv, y, uv.x, uv.y);
}

@fragment
fn fs_yuv420p(in: Out) -> @location(0) vec4<f32> {
    let t = sample_uv(in.uv);
    let y = textureSample(ty, smp, t).r;
    let cb = textureSample(tu, smp, t).r - 0.5;
    let cr = textureSample(tv, smp, t).r - 0.5;
    return shade_yuv(in.uv, y, cb, cr);
}
";
