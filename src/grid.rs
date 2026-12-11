//! GPU-rendered dot grid background for the infinite board.
//!
//! Draws the canvas fill and both minor and major anti-aliased dots in a single full-canvas quad
//! (4 vertices) instead of tessellating thousands of egui circle shapes every frame. Falls back
//! to a single batched mesh if wgpu isn't initialized (e.g. in headless tests).

use std::sync::atomic::{AtomicBool, Ordering};

use eframe::egui::{self, Color32, Mesh, Pos2, Rect, Vec2};
use eframe::egui_wgpu::{self, wgpu};

use crate::theme;

const BOARD_SPACING: f32 = 28.0;
const MAJOR_EVERY: i64 = 4;
/// Dots closer than this on screen get coarsened, so zooming far out doesn't overcrowd the view.
const MIN_SCREEN_SPACING: f32 = 7.0;

static INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Set up the dot-grid pipeline. Call once at startup alongside [`crate::yuv::init`].
pub fn init(render_state: &egui_wgpu::RenderState) {
    let device = &render_state.device;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("dot_grid"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("dot_grid"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("dot_grid"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("dot_grid"),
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
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, ..Default::default() },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dot_grid uniforms"),
        size: size_of::<Uniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dot_grid"),
        layout: &layout,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() }],
    });
    render_state.renderer.write().callback_resources.insert(Resources {
        pipeline,
        uniform,
        bind_group,
        srgb_target: render_state.target_format.is_srgb(),
        last_uniforms: None,
    });
    INITIALIZED.store(true, Ordering::Relaxed);
}

/// Whether the GPU dot-grid pipeline is active.
pub fn is_gpu_ready() -> bool {
    INITIALIZED.load(Ordering::Relaxed)
}

#[cfg(test)]
pub fn set_gpu_ready_for_test(ready: bool) {
    INITIALIZED.store(ready, Ordering::Relaxed);
}

/// Paint the canvas background and dot grid. `origin` is where board `(0, 0)` sits relative to
/// `canvas.left_top()`.
pub fn paint(painter: &egui::Painter, canvas: Rect, origin: Vec2, zoom: f32) {
    let mut board_spacing = BOARD_SPACING;
    while board_spacing * zoom < MIN_SCREEN_SPACING {
        board_spacing *= MAJOR_EVERY as f32;
    }
    let spacing = board_spacing * zoom;
    if is_gpu_ready() {
        let period = spacing * MAJOR_EVERY as f32;
        let wrapped = Vec2::new(origin.x.rem_euclid(period), origin.y.rem_euclid(period));
        painter.add(egui::Shape::Callback(egui_wgpu::Callback::new_paint_callback(
            canvas,
            Paint { canvas, wrapped, spacing },
        )));
    } else {
        painter.rect_filled(canvas, egui::CornerRadius::ZERO, theme::CANVAS);
        paint_fallback_mesh(painter, canvas, origin, spacing);
    }
}

/// Fast CPU fallback: packs all dots into a single `egui::Mesh` of quads instead of thousands of
/// individual `Shape::Circle` tessellations.
fn paint_fallback_mesh(painter: &egui::Painter, canvas: Rect, origin: Vec2, spacing: f32) {
    let ox = origin.x.rem_euclid(spacing);
    let oy = origin.y.rem_euclid(spacing);
    let first_col = ((ox - origin.x) / spacing).round() as i64;
    let mut row = ((oy - origin.y) / spacing).round() as i64;
    let cols = ((canvas.width() - ox) / spacing).ceil().max(0.0) as usize + 1;
    let rows = ((canvas.height() - oy) / spacing).ceil().max(0.0) as usize + 1;
    let count = cols.saturating_mul(rows);
    let mut mesh = Mesh::default();
    mesh.vertices.reserve(count * 4);
    mesh.indices.reserve(count * 6);
    let mut y = canvas.top() + oy;
    while y < canvas.bottom() {
        let row_major = row.rem_euclid(MAJOR_EVERY) == 0;
        let mut col = first_col;
        let mut x = canvas.left() + ox;
        while x < canvas.right() {
            let major = row_major && col.rem_euclid(MAJOR_EVERY) == 0;
            let (r, color) = if major { (1.5, theme::DOT_MAJOR) } else { (1.0, theme::DOT) };
            let base = mesh.vertices.len() as u32;
            mesh.vertices.push(egui::epaint::Vertex { pos: Pos2::new(x - r, y - r), uv: egui::epaint::WHITE_UV, color });
            mesh.vertices.push(egui::epaint::Vertex { pos: Pos2::new(x + r, y - r), uv: egui::epaint::WHITE_UV, color });
            mesh.vertices.push(egui::epaint::Vertex { pos: Pos2::new(x + r, y + r), uv: egui::epaint::WHITE_UV, color });
            mesh.vertices.push(egui::epaint::Vertex { pos: Pos2::new(x - r, y + r), uv: egui::epaint::WHITE_UV, color });
            mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            x += spacing;
            col += 1;
        }
        y += spacing;
        row += 1;
    }
    if !mesh.is_empty() {
        painter.add(egui::Shape::mesh(mesh));
    }
}

struct Resources {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    srgb_target: bool,
    last_uniforms: Option<Uniforms>,
}

struct Paint {
    canvas: Rect,
    wrapped: Vec2,
    spacing: f32,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct Uniforms {
    /// Canvas rect in pixels: min x, min y, width, height.
    rect: [f32; 4],
    /// Screen size in pixels.
    screen: [f32; 2],
    /// Wrapped origin of a major dot inside the canvas, in pixels (relative to rect.xy).
    origin: [f32; 2],
    /// Grid spacing in pixels, pixels_per_point, srgb_target (0 or 1), padding.
    params: [f32; 4],
    bg: [f32; 4],
    dot: [f32; 4],
    dot_major: [f32; 4],
}

impl Uniforms {
    fn bytes(&self) -> &[u8] {
        // SAFETY: `repr(C)`, made only of `f32` fields, so no padding.
        unsafe { std::slice::from_raw_parts((self as *const Self).cast(), size_of::<Self>()) }
    }
}

fn color_f32(c: Color32) -> [f32; 4] {
    [c.r() as f32 / 255.0, c.g() as f32 / 255.0, c.b() as f32 / 255.0, 1.0]
}

impl egui_wgpu::CallbackTrait for Paint {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen: &egui_wgpu::ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = resources.get_mut::<Resources>() else { return Vec::new() };
        let ppp = screen.pixels_per_point;
        let uniforms = Uniforms {
            rect: [self.canvas.min.x * ppp, self.canvas.min.y * ppp, self.canvas.width() * ppp, self.canvas.height() * ppp],
            screen: [screen.size_in_pixels[0] as f32, screen.size_in_pixels[1] as f32],
            origin: [self.wrapped.x * ppp, self.wrapped.y * ppp],
            params: [self.spacing * ppp, ppp, if res.srgb_target { 1.0 } else { 0.0 }, 0.0],
            bg: color_f32(theme::CANVAS),
            dot: color_f32(theme::DOT),
            dot_major: color_f32(theme::DOT_MAJOR),
        };
        if res.last_uniforms != Some(uniforms) {
            queue.write_buffer(&res.uniform, 0, uniforms.bytes());
            res.last_uniforms = Some(uniforms);
        }
        Vec::new()
    }

    fn paint(&self, info: egui::PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, resources: &egui_wgpu::CallbackResources) {
        let Some(res) = resources.get::<Resources>() else { return };
        let [w, h] = info.screen_size_px;
        pass.set_viewport(0.0, 0.0, w as f32, h as f32, 0.0, 1.0);
        pass.set_pipeline(&res.pipeline);
        pass.set_bind_group(0, &res.bind_group, &[]);
        pass.draw(0..4, 0..1);
    }
}

const SHADER: &str = r"
struct U {
    rect: vec4<f32>,
    screen: vec2<f32>,
    origin: vec2<f32>,
    params: vec4<f32>,
    bg: vec4<f32>,
    dot: vec4<f32>,
    dot_major: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: U;

struct Out {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Out {
    let uv = vec2<f32>(f32(i & 1u), f32(i >> 1u));
    let px = u.rect.xy + uv * u.rect.zw;
    var out: Out;
    out.pos = vec4<f32>(px.x / u.screen.x * 2.0 - 1.0, 1.0 - px.y / u.screen.y * 2.0, 0.0, 1.0);
    return out;
}

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    let spacing = u.params.x;
    let ppp = u.params.y;
    let rel = (in.pos.xy - u.rect.xy) - u.origin;
    let cell = round(rel / spacing);
    let d = length(rel - cell * spacing);
    let ci = i32(cell.x);
    let ri = i32(cell.y);
    let major = ((ci & 3) == 0) && ((ri & 3) == 0);
    let radius = select(1.1 * ppp, 1.6 * ppp, major);
    let a = clamp(radius + 0.5 - d, 0.0, 1.0);
    let dot_rgb = select(u.dot.rgb, u.dot_major.rgb, major);
    var rgb = mix(u.bg.rgb, dot_rgb, a);
    if u.params.z > 0.5 {
        rgb = to_linear(rgb);
    }
    return vec4<f32>(rgb, 1.0);
}
";
