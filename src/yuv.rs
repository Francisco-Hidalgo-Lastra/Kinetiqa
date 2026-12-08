//! Drawing video frames on the GPU. ffmpeg hands over planar YUV 4:2:0 frames, 1.5 bytes per
//! pixel instead of RGBA's 4, and a shader converts them to RGB while drawing. That leaves ffmpeg
//! no colour conversion to do on the CPU and cuts the data piped, kept and uploaded per frame.
//!
//! Each video keeps three single-channel textures (Y at full size, U and V at half size) in
//! egui-wgpu's callback resources, keyed by the video's id.

use std::collections::HashMap;
use std::sync::Arc;

use eframe::egui::{self, Rect};
use eframe::egui_wgpu::{self, wgpu};

/// GPU textures of a video not drawn for this many egui passes are freed. A video drawn again
/// later gets new ones.
const UNUSED_PASSES: u64 = 600;

/// How a frame's YUV values map to RGB.
#[derive(Clone, Copy, PartialEq, Default)]
pub struct Color {
    /// BT.601 matrix (standard-definition video) instead of BT.709.
    pub bt601: bool,
    /// Values use the full 0–255 range instead of the 16–235 "TV" range.
    pub full_range: bool,
}

/// One decoded frame: the Y plane, then U, then V. Both sizes are even.
pub struct Frame {
    pub size: [usize; 2],
    pub data: Vec<u8>,
    pub color: Color,
}

impl Frame {
    pub fn bytes(size: [usize; 2]) -> usize {
        size[0] * size[1] * 3 / 2
    }
}

/// Set up the shader. Call once at startup; without it videos draw nothing.
pub fn init(render_state: &egui_wgpu::RenderState) {
    let device = &render_state.device;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("yuv"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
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
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("yuv"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            texture_entry(1),
            texture_entry(2),
            texture_entry(3),
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("yuv"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("yuv"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs"),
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
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("yuv"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    render_state.renderer.write().callback_resources.insert(Resources {
        pipeline,
        layout,
        sampler,
        srgb_target: render_state.target_format.is_srgb(),
        videos: HashMap::new(),
    });
}

struct Resources {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// The window's surface is sRGB, so the shader must output linear colour.
    srgb_target: bool,
    videos: HashMap<u64, Video>,
}

struct Video {
    size: [usize; 2],
    planes: [wgpu::Texture; 3],
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// The frame in the textures, compared by pointer so each frame is uploaded once.
    shown: *const Frame,
    last_pass: u64,
}

// `shown` is only compared, never dereferenced.
unsafe impl Send for Video {}
unsafe impl Sync for Video {}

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
#[derive(Clone, Copy)]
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
        res.videos.retain(|_, v| v.last_pass + UNUSED_PASSES >= self.pass);
        let frame = &*self.frame;
        if res.videos.get(&self.id).is_none_or(|v| v.size != frame.size) {
            let video = Video::new(device, res, frame.size);
            res.videos.insert(self.id, video);
        }
        let video = res.videos.get_mut(&self.id).expect("inserted above");
        video.last_pass = self.pass;
        if !std::ptr::eq(video.shown, frame) {
            video.upload(queue, frame);
            video.shown = frame;
        }
        let ppp = screen.pixels_per_point;
        let flags = u32::from(frame.color.bt601) | u32::from(frame.color.full_range) << 1 | u32::from(res.srgb_target) << 2 | u32::from(self.turns % 4) << 3;
        let uniforms = Uniforms {
            rect: [self.rect.min.x * ppp, self.rect.min.y * ppp, self.rect.width() * ppp, self.rect.height() * ppp],
            screen: [screen.size_in_pixels[0] as f32, screen.size_in_pixels[1] as f32],
            radius: self.radius * ppp,
            flags,
        };
        queue.write_buffer(&video.uniform, 0, uniforms.bytes());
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
        pass.set_pipeline(&res.pipeline);
        pass.set_bind_group(0, &video.bind_group, &[]);
        pass.draw(0..4, 0..1);
    }
}

impl Video {
    fn new(device: &wgpu::Device, res: &Resources, size: [usize; 2]) -> Self {
        let [w, h] = size.map(|v| v as u32);
        let plane = |w: u32, h: u32| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("yuv plane"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let planes = [plane(w, h), plane(w / 2, h / 2), plane(w / 2, h / 2)];
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("yuv uniforms"),
            size: size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let views = planes.each_ref().map(|p| p.create_view(&Default::default()));
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("yuv"),
            layout: &res.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[0]) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&views[1]) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&views[2]) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&res.sampler) },
            ],
        });
        Self { size, planes, uniform, bind_group, shown: std::ptr::null(), last_pass: 0 }
    }

    fn upload(&self, queue: &wgpu::Queue, frame: &Frame) {
        let [w, h] = frame.size;
        let luma = w * h;
        let chroma = luma / 4;
        let offsets = [0, luma, luma + chroma];
        let dims = [[w, h], [w / 2, h / 2], [w / 2, h / 2]];
        for ((texture, offset), [pw, ph]) in self.planes.iter().zip(offsets).zip(dims) {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                &frame.data[offset..offset + pw * ph],
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pw as u32), rows_per_image: Some(ph as u32) },
                wgpu::Extent3d { width: pw as u32, height: ph as u32, depth_or_array_layers: 1 },
            );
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

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    // `in.uv` is the spot on the turned rect; `t` is where that spot is in the frame.
    var t = in.uv;
    switch (u.flags >> 3u) & 3u {
        case 1u: { t = vec2<f32>(in.uv.y, 1.0 - in.uv.x); }
        case 2u: { t = vec2<f32>(1.0 - in.uv.x, 1.0 - in.uv.y); }
        case 3u: { t = vec2<f32>(1.0 - in.uv.y, in.uv.x); }
        default: {}
    }
    var y = textureSample(ty, smp, t).r;
    var cb = textureSample(tu, smp, t).r - 0.5;
    var cr = textureSample(tv, smp, t).r - 0.5;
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
    let p = (in.uv - 0.5) * u.rect.zw;
    let q = abs(p) - half + vec2<f32>(r);
    let d = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
    let a = clamp(0.5 - d, 0.0, 1.0);
    return vec4<f32>(rgb * a, a);
}
";
