//! Flowchart shapes: the kinds offered in the toolbar's "Shapes" menu, how each one is painted,
//! where its label goes, and where an arrow touches its outline. Everything here works in
//! screen space; callers pass the item's on-screen rect and the current zoom.

use std::sync::{Arc, OnceLock};

use eframe::egui::{self, Align, Color32, FontId, Galley, Mesh, Painter, Pos2, Rect, Stroke, Vec2};
use serde::{Deserialize, Serialize};

use crate::theme;

/// Label font size at 100% zoom (scaled with the zoom).
pub const FONT_SIZE: f32 = 15.0;
/// Labels smaller than this on screen aren't drawn (they'd just be noise when zoomed far out).
const MIN_FONT_SIZE: f32 = 4.0;
/// Arrow label font size at 100% zoom (scaled with the zoom).
pub const LINK_FONT_SIZE: f32 = 13.0;
/// Width arrow labels wrap at, at 100% zoom.
pub const LINK_LABEL_WIDTH: f32 = 160.0;
/// Space between a shape's outline and its label, at 100% zoom.
const TEXT_PADDING: f32 = 8.0;

/// Shape colors on offer (the outline color; the fill is a dark tint of it).
pub const PALETTE: [(&str, Color32); 8] = [
    ("Gray", Color32::from_rgb(160, 160, 174)),
    ("Coral", theme::ACCENT),
    ("Amber", Color32::from_rgb(240, 180, 80)),
    ("Green", Color32::from_rgb(110, 200, 130)),
    ("Teal", Color32::from_rgb(80, 200, 200)),
    ("Blue", Color32::from_rgb(105, 150, 255)),
    ("Violet", Color32::from_rgb(170, 130, 250)),
    ("Pink", Color32::from_rgb(240, 120, 180)),
];

/// Cached shaped text galley, avoiding per-frame `LayoutJob` allocation, font locking, and
/// 1-ULP pan jitter cache misses.
#[derive(Default)]
pub struct GalleyCache {
    /// Cached key: `(font_size_bits, wrap_width_bits, text_len, text_hash, is_placeholder)`.
    key: (u32, u32, usize, u64, bool),
    galley: Option<Arc<Galley>>,
}

impl GalleyCache {
    /// Return the cached galley if inputs match, otherwise shape and cache it.
    pub fn get_or_layout(
        &mut self,
        painter: &Painter,
        text: &str,
        font_size: f32,
        wrap_width: f32,
        color: Color32,
        is_placeholder: bool,
    ) -> Arc<Galley> {
        let key = (font_size.to_bits(), wrap_width.to_bits(), text.len(), fnv1a(text.as_bytes()), is_placeholder);
        if self.key == key
            && let Some(galley) = &self.galley
        {
            return Arc::clone(galley);
        }
        let mut job = egui::text::LayoutJob::simple(text.to_owned(), FontId::proportional(font_size), color, wrap_width);
        job.halign = Align::Center;
        let galley = painter.layout_job(job);
        self.key = key;
        self.galley = Some(Arc::clone(&galley));
        galley
    }
}

#[inline]
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Precomputed unit-circle `(cos, sin)` tables for `Database` and sine wave for `Document`,
/// eliminating hundreds of `sin`/`cos` calls per frame.
struct TrigTables {
    /// `PI..=2*PI` (25 points) for top-back rim of Database cylinder.
    db_back: [(f32, f32); 25],
    /// `0..=PI` (25 points) for front rims of Database cylinder.
    db_front: [(f32, f32); 25],
    /// `(u, sin(u * TAU))` for `Document` wavy bottom (33 points, right to left).
    doc_wave: [(f32, f32); 33],
}

fn trig_tables() -> &'static TrigTables {
    static TABLES: OnceLock<TrigTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        use std::f32::consts::{PI, TAU};
        let mut db_back = [(0.0, 0.0); 25];
        let mut db_front = [(0.0, 0.0); 25];
        for i in 0..=24 {
            let t = i as f32 / 24.0;
            let ab = PI + PI * t;
            db_back[i] = (ab.cos(), ab.sin());
            let af = PI * t;
            db_front[i] = (af.cos(), af.sin());
        }
        let mut doc_wave = [(0.0, 0.0); 33];
        for i in 0..=32 {
            let u = 1.0 - i as f32 / 32.0;
            doc_wave[i] = (u, (u * TAU).sin());
        }
        TrigTables { db_back, db_front, doc_wave }
    })
}

/// The standard flowchart symbols, plus a frameless text label.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShapeKind {
    Process,
    Terminal,
    Decision,
    Data,
    Document,
    Database,
    Predefined,
    Preparation,
    Manual,
    Ellipse,
    Text,
}

impl ShapeKind {
    /// Menu order.
    pub const ALL: [Self; 11] = [
        Self::Process,
        Self::Terminal,
        Self::Decision,
        Self::Data,
        Self::Document,
        Self::Database,
        Self::Predefined,
        Self::Preparation,
        Self::Manual,
        Self::Ellipse,
        Self::Text,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Process => "Process",
            Self::Terminal => "Start / End",
            Self::Decision => "Decision",
            Self::Data => "Input / Output",
            Self::Document => "Document",
            Self::Database => "Database",
            Self::Predefined => "Subprocess",
            Self::Preparation => "Preparation",
            Self::Manual => "Manual step",
            Self::Ellipse => "Ellipse",
            Self::Text => "Text",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Self::Process => "A step or action",
            Self::Terminal => "Where the flow starts or ends",
            Self::Decision => "A question that branches (yes / no)",
            Self::Data => "Data going in or out",
            Self::Document => "A document or report",
            Self::Database => "Stored data",
            Self::Predefined => "A process defined elsewhere",
            Self::Preparation => "Setup before a step",
            Self::Manual => "A step done by hand",
            Self::Ellipse => "A connector, or a free-form circle",
            Self::Text => "A free text label, no outline",
        }
    }

    /// Size (board units) a new shape of this kind gets.
    pub fn default_size(self) -> Vec2 {
        match self {
            Self::Decision => Vec2::new(170.0, 110.0),
            Self::Ellipse => Vec2::new(110.0, 110.0),
            Self::Database => Vec2::new(130.0, 110.0),
            Self::Terminal => Vec2::new(160.0, 64.0),
            Self::Text => Vec2::new(160.0, 44.0),
            _ => Vec2::new(170.0, 86.0),
        }
    }

    /// Starting color, so a fresh diagram already reads by kind.
    pub fn default_color(self) -> Color32 {
        let name = match self {
            Self::Terminal => "Green",
            Self::Decision => "Amber",
            Self::Data | Self::Document => "Blue",
            Self::Database => "Violet",
            Self::Predefined | Self::Preparation | Self::Manual => "Teal",
            _ => "Gray",
        };
        PALETTE.iter().find(|(n, _)| *n == name).map_or(PALETTE[0].1, |(_, c)| *c)
    }
}

/// Pre-tessellated GPU mesh cache for a shape (body + text) so stationary frames and panning
/// skip polygon/ellipse/text tessellation completely.
#[derive(Default)]
pub struct ShapeMeshCache {
    key: u64,
    origin: Pos2,
    pan_steps: u16,
    meshes: Vec<Arc<Mesh>>,
    /// Pre-tessellated text mesh when the label overflows the shape rect and needs per-shape
    /// scissor clipping.
    overflow_meshes: Vec<Arc<Mesh>>,
}

/// Pre-tessellated shadow mesh cache for media items, avoiding per-frame blurred-rect tessellation.
#[derive(Default)]
pub struct ShadowCache {
    key: (u32, u32, u32, u32),
    origin: Pos2,
    pan_steps: u16,
    mesh: Option<Arc<Mesh>>,
}

impl ShadowCache {
    /// Paint `shadow` for `rect` (board-space `item_size`, `zoom`), reusing the tessellated mesh
    /// across stationary and panned frames.
    pub fn paint(&mut self, painter: &Painter, ctx: &egui::Context, rect: Rect, item_size: Vec2, radius: f32, zoom: f32) {
        let ppp = ctx.pixels_per_point();
        let key = (item_size.x.to_bits(), item_size.y.to_bits(), zoom.to_bits(), ppp.to_bits());
        let needs_rebuild = self.mesh.is_none() || self.key != key || self.pan_steps >= 512;
        if needs_rebuild {
            let local_rect = Rect::from_min_size(rect.min, item_size * zoom);
            let shape = theme::ITEM_SHADOW.as_shape(local_rect, radius);
            let clipped = ctx.tessellate(vec![egui::epaint::ClippedShape::new(Rect::EVERYTHING, shape)], ppp);
            self.mesh = clipped.into_iter().find_map(|p| match p.primitive {
                egui::epaint::Primitive::Mesh(m) if !m.is_empty() => Some(Arc::new(m)),
                _ => None,
            });
            self.key = key;
            self.origin = rect.min;
            self.pan_steps = 0;
        }
        if let Some(mesh) = &mut self.mesh {
            let delta = rect.min - self.origin;
            if delta != Vec2::ZERO {
                Arc::make_mut(mesh).translate(delta);
                self.origin = rect.min;
                self.pan_steps += 1;
            }
            painter.add(egui::Shape::Mesh(Arc::clone(mesh)));
        }
    }
}

/// A shape item on the board.
pub struct Shape {
    pub kind: ShapeKind,
    pub text: String,
    /// Outline color; the fill is derived from it.
    pub color: Color32,
    pub text_cache: GalleyCache,
    pub mesh_cache: ShapeMeshCache,
}

impl Shape {
    pub fn new(kind: ShapeKind) -> Self {
        Self {
            kind,
            text: String::new(),
            color: kind.default_color(),
            text_cache: GalleyCache::default(),
            mesh_cache: ShapeMeshCache::default(),
        }
    }

    pub fn with_fields(kind: ShapeKind, text: String, color: Color32) -> Self {
        Self { kind, text, color, text_cache: GalleyCache::default(), mesh_cache: ShapeMeshCache::default() }
    }
}

/// Opaque dark fill for a shape outlined in `color` (opaque so overlapping shapes don't mix).
#[inline]
fn fill_for(color: Color32) -> Color32 {
    theme::CANVAS.lerp_to_gamma(color, 0.2)
}

/// Inset of the slanted/cut sides of the data, preparation and manual shapes.
#[inline]
fn slant(kind: ShapeKind, w: f32, h: f32) -> f32 {
    match kind {
        ShapeKind::Data => (h * 0.35).min(w * 0.25),
        ShapeKind::Preparation => (h * 0.35).min(w * 0.2),
        ShapeKind::Manual => (h * 0.4).min(w * 0.15),
        _ => 0.0,
    }
}

/// Vertical radius of the database cylinder's ellipses.
#[inline]
fn cylinder_ry(w: f32, h: f32) -> f32 {
    (h * 0.13).min(w * 0.25)
}

/// Height of the document's wavy bottom edge.
#[inline]
fn wave(h: f32) -> f32 {
    h * 0.08
}

/// Width of the double side bars of the subprocess shape.
#[inline]
fn bar_inset(w: f32, zoom: f32) -> f32 {
    (w * 0.08).min(12.0 * zoom)
}

/// `rect` with the same center, before `turns` clockwise quarter turns: width and height swap
/// back for an odd number of turns.
#[inline]
pub fn upright(rect: Rect, turns: u8) -> Rect {
    if turns & 1 == 1 { Rect::from_center_size(rect.center(), rect.size().yx()) } else { rect }
}

/// `p` turned `turns` quarter turns clockwise around `center`.
#[inline]
fn turn_point(p: Pos2, center: Pos2, turns: u8) -> Pos2 {
    let d = p - center;
    let rotated = match turns & 3 {
        0 => d,
        1 => Vec2::new(-d.y, d.x),
        2 => Vec2::new(-d.x, -d.y),
        _ => Vec2::new(d.y, -d.x),
    };
    center + rotated
}

/// `r` turned `turns` quarter turns clockwise around `center`.
#[inline]
fn turn_rect(r: Rect, center: Pos2, turns: u8) -> Rect {
    let size = if turns & 1 == 1 { r.size().yx() } else { r.size() };
    Rect::from_center_size(turn_point(r.center(), center, turns), size)
}

/// Turn a shape built by `paint` around `center`. Covers the kinds of shape `paint` makes.
fn turn_shape(shape: &mut egui::Shape, center: Pos2, turns: u8) {
    let turn = |p: &mut Pos2| *p = turn_point(*p, center, turns);
    match shape {
        egui::Shape::Vec(shapes) => shapes.iter_mut().for_each(|s| turn_shape(s, center, turns)),
        egui::Shape::Rect(r) => r.rect = turn_rect(r.rect, center, turns),
        egui::Shape::LineSegment { points, .. } => points.iter_mut().for_each(turn),
        egui::Shape::Path(path) => path.points.iter_mut().for_each(turn),
        egui::Shape::Ellipse(e) => {
            turn(&mut e.center);
            if turns & 1 == 1 {
                e.radius = e.radius.yx();
            }
        }
        egui::Shape::Mesh(mesh) => Arc::make_mut(mesh).vertices.iter_mut().for_each(|v| turn(&mut v.pos)),
        _ => {}
    }
}

/// Build the raw `egui::Shape`s for a shape's body into `out`.
fn build_body_shapes(out: &mut Vec<egui::Shape>, kind: ShapeKind, rect: Rect, turns: u8, color: Color32, zoom: f32) {
    if kind == ShapeKind::Text {
        return;
    }
    let turns = turns & 3;
    let r = upright(rect, turns);
    let (rw, rh) = (r.width(), r.height());
    let fill = fill_for(color);
    let stroke = Stroke::new((1.5 * zoom).clamp(1.0, 3.0), color);
    let center = rect.center();
    let start = out.len();

    let polygon = |points: Vec<Pos2>| egui::Shape::convex_polygon(points, fill, stroke);
    let rounded = |radius: f32| egui::Shape::Rect(egui::epaint::RectShape::new(r, radius, fill, stroke, egui::StrokeKind::Middle));

    match kind {
        ShapeKind::Process => out.push(rounded(3.0 * zoom)),
        ShapeKind::Terminal => out.push(rounded(rh.min(rw) * 0.5)),
        ShapeKind::Predefined => {
            out.push(rounded(2.0 * zoom));
            let inset = bar_inset(rw, zoom);
            out.push(egui::Shape::line_segment([Pos2::new(r.left() + inset, r.top()), Pos2::new(r.left() + inset, r.bottom())], stroke));
            out.push(egui::Shape::line_segment([Pos2::new(r.right() - inset, r.top()), Pos2::new(r.right() - inset, r.bottom())], stroke));
        }
        ShapeKind::Decision => out.push(polygon(vec![r.center_top(), r.right_center(), r.center_bottom(), r.left_center()])),
        ShapeKind::Data => {
            let s = slant(kind, rw, rh);
            out.push(polygon(vec![Pos2::new(r.left() + s, r.top()), r.right_top(), Pos2::new(r.right() - s, r.bottom()), r.left_bottom()]));
        }
        ShapeKind::Preparation => {
            let s = slant(kind, rw, rh);
            out.push(polygon(vec![
                Pos2::new(r.left() + s, r.top()),
                Pos2::new(r.right() - s, r.top()),
                r.right_center(),
                Pos2::new(r.right() - s, r.bottom()),
                Pos2::new(r.left() + s, r.bottom()),
                r.left_center(),
            ]));
        }
        ShapeKind::Manual => {
            let s = slant(kind, rw, rh);
            out.push(polygon(vec![r.left_top(), r.right_top(), Pos2::new(r.right() - s, r.bottom()), Pos2::new(r.left() + s, r.bottom())]));
        }
        ShapeKind::Ellipse => {
            out.push(egui::Shape::Ellipse(egui::epaint::EllipseShape { center: r.center(), radius: r.size() * 0.5, angle: 0.0, fill, stroke }));
        }
        ShapeKind::Database => {
            let tables = trig_tables();
            let ry = cylinder_ry(rw, rh);
            let rx = rw * 0.5;
            let (top_c, bottom_c) = (Pos2::new(r.center().x, r.top() + ry), Pos2::new(r.center().x, r.bottom() - ry));
            // Coarsen arc tessellation when zoomed far out; indistinguishable at tiny pixel widths.
            let step = if rw < 36.0 { 4 } else if rw < 72.0 { 2 } else { 1 };
            let pts_per_arc = 24 / step + 1;
            let mut outline = Vec::with_capacity(pts_per_arc * 2);
            for &(ca, sa) in tables.db_back.iter().step_by(step) {
                outline.push(top_c + Vec2::new(rx * ca, ry * sa));
            }
            for &(ca, sa) in tables.db_front.iter().step_by(step) {
                outline.push(bottom_c + Vec2::new(rx * ca, ry * sa));
            }
            out.push(polygon(outline));
            let mut rim = Vec::with_capacity(pts_per_arc);
            for &(ca, sa) in tables.db_front.iter().step_by(step) {
                rim.push(top_c + Vec2::new(rx * ca, ry * sa));
            }
            out.push(egui::Shape::line(rim, stroke));
        }
        ShapeKind::Document => {
            let tables = trig_tables();
            let amp = wave(rh);
            let step = if rw < 36.0 { 4 } else if rw < 72.0 { 2 } else { 1 };
            let count = 2 + (32 / step + 1);
            let mut points = Vec::with_capacity(count);
            points.push(r.left_top());
            points.push(r.right_top());
            for &(u, sin_v) in tables.doc_wave.iter().step_by(step) {
                let y = r.bottom() - amp + amp * sin_v;
                points.push(Pos2::new(r.left() + u * rw, y));
            }
            let mut mesh = Mesh::default();
            mesh.vertices.reserve(points.len() + 1);
            mesh.indices.reserve(points.len() * 3);
            mesh.colored_vertex(r.center(), fill);
            for &p in &points {
                mesh.colored_vertex(p, fill);
            }
            let n = points.len() as u32;
            for i in 0..n {
                mesh.add_triangle(0, 1 + i, 1 + (i + 1) % n);
            }
            out.push(mesh.into());
            out.push(egui::Shape::closed_line(points, stroke));
        }
        ShapeKind::Text => {}
    }
    if turns != 0 {
        for s in &mut out[start..] {
            turn_shape(s, center, turns);
        }
    }
}

/// Paint the shape's body (fill + outline) in `rect`, turned `turns` quarter turns clockwise.
/// Used for toolbar menu icons. Board items use [`paint_cached`].
pub fn paint(painter: &Painter, kind: ShapeKind, rect: Rect, turns: u8, color: Color32, zoom: f32) {
    let mut shapes = Vec::with_capacity(3);
    build_body_shapes(&mut shapes, kind, rect, turns, color, zoom);
    painter.extend(shapes);
}

/// Paint a board shape (body + optional label) using its cached pre-tessellated GPU [`Mesh`].
/// Re-tessellates only when geometry, text, color, zoom, DPI scale, or font atlas size changes;
/// stationary frames emit `Arc::clone` and panning translates vertices in-place.
pub fn paint_cached(
    painter: &Painter,
    ctx: &egui::Context,
    shape: &mut Shape,
    rect: Rect,
    item_size: Vec2,
    turns: u8,
    zoom: f32,
    editing: bool,
    font_atlas_size: [usize; 2],
) {
    let ppp = ctx.pixels_per_point();
    let turns = turns & 3;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(shape.kind as u64);
    mix(item_size.x.to_bits() as u64);
    mix(item_size.y.to_bits() as u64);
    mix(turns as u64);
    mix(u32::from_ne_bytes(shape.color.to_array()) as u64);
    mix(zoom.to_bits() as u64);
    mix(ppp.to_bits() as u64);
    mix(font_atlas_size[0] as u64);
    mix(font_atlas_size[1] as u64);
    mix(u64::from(!editing));
    if !editing {
        mix(shape.text.len() as u64);
        mix(fnv1a(shape.text.as_bytes()));
    }

    let needs_rebuild = shape.mesh_cache.key != h || shape.mesh_cache.pan_steps >= 512;
    if needs_rebuild {
        let mut raw = Vec::with_capacity(4);
        build_body_shapes(&mut raw, shape.kind, rect, turns, shape.color, zoom);
        let mut overflow_shape: Option<egui::Shape> = None;
        if !editing {
            let size = FONT_SIZE * zoom;
            if size >= MIN_FONT_SIZE {
                let text_opt = match (shape.text.is_empty(), shape.kind) {
                    (true, ShapeKind::Text) => Some(("Text", theme::TEXT_DIM, true)),
                    (true, _) => None,
                    _ => Some((shape.text.as_str(), theme::TEXT, false)),
                };
                if let Some((text, color, is_placeholder)) = text_opt {
                    let inner = text_rect(shape.kind, rect, turns, zoom);
                    let wrap_width = stable_text_width(shape.kind, item_size, turns, zoom);
                    let galley = shape.text_cache.get_or_layout(painter, text, size, wrap_width, color, is_placeholder);
                    let at = inner.center() - galley.rect.center().to_vec2();
                    let galley_bounds = galley.rect.translate(at.to_vec2());
                    if rect.contains_rect(galley_bounds) {
                        raw.push(egui::Shape::galley(at, galley, color));
                    } else {
                        overflow_shape = Some(egui::Shape::galley(at, galley, color));
                    }
                }
            }
        }
        let clipped = if raw.is_empty() {
            Vec::new()
        } else {
            ctx.tessellate(vec![egui::epaint::ClippedShape::new(Rect::EVERYTHING, egui::Shape::Vec(raw))], ppp)
        };
        shape.mesh_cache.meshes.clear();
        for p in clipped {
            if let egui::epaint::Primitive::Mesh(m) = p.primitive
                && !m.is_empty()
            {
                shape.mesh_cache.meshes.push(Arc::new(m));
            }
        }
        shape.mesh_cache.overflow_meshes.clear();
        if let Some(text_shape) = overflow_shape {
            let clipped_text = ctx.tessellate(vec![egui::epaint::ClippedShape::new(Rect::EVERYTHING, text_shape)], ppp);
            for p in clipped_text {
                if let egui::epaint::Primitive::Mesh(m) = p.primitive
                    && !m.is_empty()
                {
                    shape.mesh_cache.overflow_meshes.push(Arc::new(m));
                }
            }
        }
        shape.mesh_cache.key = h;
        shape.mesh_cache.origin = rect.min;
        shape.mesh_cache.pan_steps = 0;
    }

    let delta = rect.min - shape.mesh_cache.origin;
    if delta != Vec2::ZERO {
        for mesh in &mut shape.mesh_cache.meshes {
            Arc::make_mut(mesh).translate(delta);
        }
        for mesh in &mut shape.mesh_cache.overflow_meshes {
            Arc::make_mut(mesh).translate(delta);
        }
        shape.mesh_cache.origin = rect.min;
        shape.mesh_cache.pan_steps += 1;
    }
    for mesh in &shape.mesh_cache.meshes {
        painter.add(egui::Shape::Mesh(Arc::clone(mesh)));
    }
    if !shape.mesh_cache.overflow_meshes.is_empty() {
        let clipped_painter = painter.with_clip_rect(rect.intersect(painter.clip_rect()));
        for mesh in &shape.mesh_cache.overflow_meshes {
            clipped_painter.add(egui::Shape::Mesh(Arc::clone(mesh)));
        }
    }
}

/// Exact wrap width of a shape's label computed directly from board-space `item_size` and `zoom`
/// (independent of screen position), so panning never causes 1-ULP floating-point drift that would
/// invalidate cached text galleys.
fn stable_text_width(kind: ShapeKind, item_size: Vec2, turns: u8, zoom: f32) -> f32 {
    let screen_size = item_size * zoom;
    let upright_size = if turns & 1 == 1 { screen_size.yx() } else { screen_size };
    let (uw, uh) = (upright_size.x, upright_size.y);
    let (iw, ih) = match kind {
        ShapeKind::Decision => (uw * 0.5, uh * 0.5),
        ShapeKind::Ellipse => (uw * 0.7, uh * 0.7),
        ShapeKind::Terminal => (uw - uh.min(uw) * 0.6, uh),
        ShapeKind::Data | ShapeKind::Preparation | ShapeKind::Manual => (uw - 2.0 * slant(kind, uw, uh), uh),
        ShapeKind::Predefined => (uw - 2.0 * bar_inset(uw, zoom), uh),
        ShapeKind::Document => (uw, uh - 2.0 * wave(uh)),
        ShapeKind::Database => (uw, uh - 3.0 * cylinder_ry(uw, uh)),
        ShapeKind::Process | ShapeKind::Text => (uw, uh),
    };
    let turned_w = if turns & 1 == 1 { ih } else { iw };
    let padded = turned_w - 2.0 * TEXT_PADDING * zoom;
    if padded > 1.0 { padded } else { 1.0 }
}

/// The area inside the shape where its label wraps. `rect` and `turns` are as in `paint`; the
/// label itself stays upright.
pub fn text_rect(kind: ShapeKind, rect: Rect, turns: u8, zoom: f32) -> Rect {
    let r = upright(rect, turns);
    let (rw, rh) = (r.width(), r.height());
    let inner = match kind {
        ShapeKind::Decision => r.shrink2(r.size() * 0.25),
        ShapeKind::Ellipse => r.shrink2(r.size() * 0.15),
        ShapeKind::Terminal => r.shrink2(Vec2::new(rh.min(rw) * 0.3, 0.0)),
        ShapeKind::Data | ShapeKind::Preparation | ShapeKind::Manual => r.shrink2(Vec2::new(slant(kind, rw, rh), 0.0)),
        ShapeKind::Predefined => r.shrink2(Vec2::new(bar_inset(rw, zoom), 0.0)),
        ShapeKind::Document => Rect::from_min_max(r.min, Pos2::new(r.max.x, r.max.y - 2.0 * wave(rh))),
        ShapeKind::Database => Rect::from_min_max(Pos2::new(r.min.x, r.min.y + 2.0 * cylinder_ry(rw, rh)), Pos2::new(r.max.x, r.max.y - cylinder_ry(rw, rh))),
        ShapeKind::Process | ShapeKind::Text => r,
    };
    let inner = turn_rect(inner, rect.center(), turns).shrink(TEXT_PADDING * zoom);
    // Never let the padding turn the rect inside out on tiny shapes.
    if inner.width() > 1.0 && inner.height() > 1.0 { inner } else { Rect::from_center_size(inner.center(), Vec2::splat(1.0)) }
}

/// Where the line from the center of `rect` toward `toward` leaves the item's outline. `kind`
/// is `None` for media items (plain rectangles).
#[inline]
pub fn boundary_point(kind: Option<ShapeKind>, rect: Rect, toward: Pos2) -> Pos2 {
    let c = rect.center();
    let d = toward - c;
    if d.length_sq() < 1e-6 {
        return c;
    }
    let (a, b) = (rect.width() * 0.5, rect.height() * 0.5);
    // Scale `t` such that `c + d * t` is on the outline.
    let t = match kind {
        Some(ShapeKind::Ellipse) => 1.0 / ((d.x / a).powi(2) + (d.y / b).powi(2)).sqrt(),
        Some(ShapeKind::Decision) => 1.0 / (d.x.abs() / a + d.y.abs() / b),
        _ => {
            let tx = if d.x != 0.0 { a / d.x.abs() } else { f32::INFINITY };
            let ty = if d.y != 0.0 { b / d.y.abs() } else { f32::INFINITY };
            tx.min(ty)
        }
    };
    if t.is_finite() { c + d * t } else { c }
}

/// An arrow from `from` to `to`, with the head at `to`.
pub fn paint_arrow(shapes: &mut Vec<egui::Shape>, from: Pos2, to: Pos2, width: f32, color: Color32, zoom: f32) {
    let d = to - from;
    let len = d.length();
    if len < 1.0 {
        return;
    }
    let dir = d / len;
    let head_len = (11.0 * zoom).clamp(6.0, 24.0).min(len * 0.6);
    let base = to - dir * head_len;
    let side = dir.rot90() * head_len * 0.5;
    shapes.push(egui::Shape::line_segment([from, base + dir * 0.5], Stroke::new(width, color)));
    shapes.push(egui::Shape::convex_polygon(vec![to, base + side, base - side], color, Stroke::NONE));
}

/// A laid-out arrow label: where to paint the galley, the galley, and its padded on-screen rect.
pub type LinkLabel = (Pos2, Arc<Galley>, Rect);

/// An arrow's label laid out centered on `mid`, reusing `cache` across frames whenever text and
/// zoom haven't changed. `None` when there's no text or it would be too small to read.
pub fn layout_link_label(painter: &Painter, cache: &mut GalleyCache, text: &str, mid: Pos2, zoom: f32) -> Option<LinkLabel> {
    let size = LINK_FONT_SIZE * zoom;
    if text.is_empty() || size < MIN_FONT_SIZE {
        return None;
    }
    let galley = cache.get_or_layout(painter, text, size, LINK_LABEL_WIDTH * zoom, theme::TEXT, false);
    // `galley.rect` is in the galley's own coordinates (centered rows can start at negative x).
    let at = mid - galley.rect.center().to_vec2();
    let rect = galley.rect.translate(at.to_vec2()).expand2(Vec2::new(5.0, 2.0) * zoom);
    Some((at, galley, rect))
}

/// Paint a label from `layout_link_label` on a canvas-colored plate, so the line looks broken
/// around the text instead of crossing it.
pub fn paint_link_label(shapes: &mut Vec<egui::Shape>, at: Pos2, galley: Arc<Galley>, rect: Rect, zoom: f32) {
    shapes.push(egui::Shape::rect_filled(rect, 4.0 * zoom, theme::CANVAS));
    shapes.push(egui::Shape::galley(at, galley, theme::TEXT));
}

/// Distance from `p` to the segment `a`–`b`.
#[inline]
pub fn distance_to_segment(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    let t = if len_sq > 0.0 { ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0) } else { 0.0 };
    p.distance(a + ab * t)
}
