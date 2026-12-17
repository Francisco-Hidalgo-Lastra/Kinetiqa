//! Kinetiqa — a minimal moodboard: drop images, GIFs and videos on a board, add flowchart shapes
//! and arrows, move them around, remove them.

mod clip;
mod grid;
mod media;
mod save;
mod proxy;
mod settings;
mod shapes;
mod theme;
mod yuv;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::SystemTime;

use eframe::egui::{self, Align2, Color32, Key, Margin, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2};

use media::{IMAGE_EXTENSIONS, Loaded, Media, VIDEO_EXTENSIONS, VideoPlayer};
use settings::Settings;
use shapes::ShapeKind;
use theme::ITEM_RADIUS;

/// Default on-board width for a newly placed image.
const DEFAULT_WIDTH: f32 = 260.0;
/// How fast the scroll wheel zooms: the zoom is multiplied by `exp(scroll_points * ZOOM_SPEED)`,
/// so one mouse-wheel notch is roughly ±10%.
const ZOOM_SPEED: f32 = 0.002;
/// Factor applied by the toolbar's zoom −/+ buttons.
const ZOOM_STEP: f32 = 1.25;
/// Video controls (play button + timeline) only appear on items at least this big on screen.
const VIDEO_CONTROLS_MIN: Vec2 = Vec2::new(140.0, 70.0);
/// The hidden toolbar slides in when the pointer comes within this distance of the window top.
const TOOLBAR_REVEAL: f32 = 10.0;
/// How close (screen points) the pointer must be to an arrow to hover / click it.
const LINK_GRAB: f32 = 6.0;
/// Diameter of the connect handle shown beside a hovered/selected item.
const CONNECT_HANDLE: f32 = 18.0;
/// Shortest loop section (seconds) the menu's handles can be squeezed to.
const MIN_LOOP: f64 = 0.1;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Kinetiqa")
            .with_inner_size([1200.0, 800.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native("Kinetiqa", options, Box::new(|cc| {
        theme::apply(&cc.egui_ctx);
        if let Some(render_state) = &cc.wgpu_render_state {
            yuv::init(render_state);
            grid::init(render_state);
        }
        proxy::remove_leftovers();
        let board = Board::default();
        proxy::set_ffmpeg(board.settings.compress_ffmpeg.clone());
        Ok(Box::new(board))
    }))
}

struct Item {
    id: u64,
    content: Content,
    /// Top-left corner in board coordinates.
    pos: Pos2,
    /// On-board size, after rotation: a quarter turn swaps width and height.
    size: Vec2,
    /// Clockwise quarter turns of the content, 0 to 3. Labels stay upright.
    turns: u8,
}

/// What a board item shows.
enum Content {
    /// `path` is the file the media was loaded from; what a saved board refers to.
    Media { media: Media, path: PathBuf, shadow_cache: shapes::ShadowCache },
    Shape(shapes::Shape),
}

impl Item {
    fn shape_kind(&self) -> Option<ShapeKind> {
        match &self.content {
            Content::Shape(shape) => Some(shape.kind),
            Content::Media { .. } => None,
        }
    }

    fn video(&self) -> Option<&VideoPlayer> {
        media_video(&self.content)
    }
}

/// The video player in `content`, if it's a video.
fn media_video(content: &Content) -> Option<&VideoPlayer> {
    match content {
        Content::Media { media, .. } => media.video(),
        Content::Shape(_) => None,
    }
}

/// An arrow from one item to another. Has its own id (from the same counter as items) so it
/// can be selected; dangling links (an end that's gone or failed to load) aren't drawn or saved.
struct Link {
    id: u64,
    from: u64,
    to: u64,
    /// Label painted at the arrow's midpoint; empty for none.
    text: String,
    label_cache: shapes::GalleyCache,
}

/// What was picked in the right-click menu; applied after the menu's UI has run.
#[derive(Clone, Copy)]
enum MenuAction {
    EditText,
    Color(Color32),
    Reverse,
    /// Loop a video between two marks (seconds), or over the whole video with `None`.
    Loop(Option<(f64, f64)>),
    /// Show a video's frame at this time while a loop handle is dragged.
    Scrub(f64),
    /// Save the video's loop section as a new video file.
    SaveLoop,
    /// Turn the item a quarter turn: clockwise when true.
    Rotate(bool),
    Remove,
}

/// What a right-click menu is for.
#[derive(Clone, Copy, PartialEq)]
enum Target {
    Item(u64),
    Link(u64),
}

/// Thickness (in points) of the grab zone along an image's edges for resizing.
const EDGE_GRAB: f32 = 6.0;
/// Smallest width/height an image can be resized down to.
const MIN_EDGE: f32 = 40.0;

/// Which edges of an image are being grabbed. All false means "move".
#[derive(Clone, Copy, Default, PartialEq)]
struct Grab {
    left: bool,
    right: bool,
    top: bool,
    bottom: bool,
}

impl Grab {
    /// Work out which edges `pointer` is near on `rect` (the image's on-screen rect).
    fn at(rect: Rect, pointer: Pos2) -> Self {
        let near = |d: f32| d.abs() <= EDGE_GRAB;
        Self {
            left: near(pointer.x - rect.left()),
            right: near(pointer.x - rect.right()),
            top: near(pointer.y - rect.top()),
            bottom: near(pointer.y - rect.bottom()),
        }
    }

    fn is_resize(self) -> bool {
        self.left || self.right || self.top || self.bottom
    }

    fn cursor(self) -> egui::CursorIcon {
        use egui::CursorIcon as C;
        match (self.left, self.right, self.top, self.bottom) {
            (true, _, true, _) | (_, true, _, true) => C::ResizeNwSe,
            (true, _, _, true) | (_, true, true, _) => C::ResizeNeSw,
            (true, _, _, _) | (_, true, _, _) => C::ResizeHorizontal,
            (_, _, true, _) | (_, _, _, true) => C::ResizeVertical,
            _ => C::Default,
        }
    }
}

/// An in-progress drag on an image (move or resize).
#[derive(Clone)]
struct Drag {
    id: u64,
    grab: Grab,
    start_pointer: Pos2,
    start_pos: Pos2,
    start_size: Vec2,
    /// Items moved together (the whole selection) with their positions when the drag started.
    /// Empty for resizes, which only ever affect the one item.
    group: HashMap<u64, Pos2>,
}

/// Decoded media coming back from the loader thread.
struct Decoded {
    path: PathBuf,
    result: Result<Loaded, String>,
    place: Place,
    /// `Board::generation` when the load started; loads from before opening a board are dropped.
    generation: u64,
}

/// Where a loaded item goes on the board.
#[derive(Clone, Copy)]
enum Place {
    /// Newly added: centered here (board coordinates) at the default width, and selected.
    At(Pos2),
    /// Restored from a board file, with an id reserved in saved z-order (loads finish in any
    /// order, so the id is what puts it back at the right depth).
    Exact { id: u64, pos: Pos2, size: Vec2, turns: u8, loop_range: Option<(f64, f64)> },
}

/// Pre-tessellated cache for all arrows and their labels on the board. Rebuilt only when link
/// geometry, text, zoom, hover/selection, DPI scale, or font atlas changes; panning translates
/// vertices and hit rectangles in-place.
#[derive(Default)]
struct LinksMeshCache {
    geom_ver: u64,
    geom_zoom_bits: u32,
    geom_editing: Option<u64>,
    geom_origin: Pos2,
    hits: Vec<(u64, Pos2, Pos2, Option<Rect>)>,
    mesh_key: (u64, u32, u32, [usize; 2], Option<u64>, Option<u64>, Option<u64>),
    mesh_origin: Pos2,
    pan_steps: u16,
    meshes: Vec<Arc<egui::Mesh>>,
}

struct Board {
    items: Vec<Item>,
    next_id: u64,
    /// Selected items (ctrl+click adds/removes). Empty when nothing or only an arrow is selected.
    selected: HashSet<u64>,
    /// Screen-space offset of the board origin from the canvas center (panning). Zero means
    /// (0, 0) is in the middle of the canvas — at startup, after re-centering, and regardless
    /// of the window size (which can still be settling during the first frames).
    pan: Vec2,
    /// Board-to-screen scale factor (1.0 = 100%). Unbounded, but always finite and positive.
    zoom: f32,
    /// Zoom requested by the toolbar's zoom buttons; applied (around the canvas center) in
    /// `board()`, which knows the canvas rect.
    zoom_to: Option<f32>,
    /// The middle button went down, waiting for `board()` to decide whether that starts a pan.
    /// Middle-button events are kept away from egui (see `raw_input_hook`), so no item, handle or
    /// video control ever reacts to them.
    middle_press: bool,
    /// The middle button is held after being pressed on the board: pointer motion pans the view.
    middle_panning: bool,
    /// Board coordinates at the center of the canvas, updated each frame by `board()`.
    view_center: Pos2,
    tx: Sender<Decoded>,
    rx: Receiver<Decoded>,
    pending: usize,
    errors: Vec<String>,
    drag: Option<Drag>,
    /// Arrows between items, drawn below all items.
    links: Vec<Link>,
    /// Selected arrow. Only set when no items are selected.
    selected_link: Option<u64>,
    /// Item whose connect handle is being dragged to make a new arrow.
    connecting: Option<u64>,
    /// Shape or arrow whose label is being typed into (ids are unique across both), and whether
    /// its text field still needs focus.
    editing: Option<(u64, bool)>,
    /// Right-click options window: what it's for and where it opened (screen space).
    menu: Option<(Target, Pos2)>,
    /// The right-click menu's loop handles (start, end seconds, as dragged) and the video item
    /// they're for. Applied to the player when a handle is released.
    loop_input: Option<(u64, (f64, f64))>,
    /// Item whose overlay (video controls or connect handle) had the pointer last frame. The
    /// overlay isn't part of the item, so the item itself isn't "hovered" then — this keeps the
    /// overlay (and the hover ring) from flickering.
    controls_hover: Option<u64>,
    /// Whether the auto-hiding toolbar was showing last frame, and its last measured height.
    toolbar_visible: bool,
    toolbar_height: f32,
    /// Name of the board last saved or opened, which "Save" writes back to. Boards live in
    /// `settings.boards_dir`, so the file is `<boards_dir>/<name>.kinetiqa`.
    name: Option<String>,
    settings: Settings,
    /// Modal dialog on top of everything, if any.
    dialog: Option<Dialog>,
    /// Bumped when a board is opened, so media still loading for the previous one is discarded.
    generation: u64,
    /// Atomic mirror of `generation` so queued loader-pool jobs skip stale boards before decoding.
    load_gen: Arc<AtomicU64>,
    /// Reusable map of item screen rects for links/connecting, avoiding per-frame allocation.
    item_rects: HashMap<u64, (Rect, Option<ShapeKind>)>,
    /// Bumped whenever board-space item/link geometry or link text mutates.
    board_geom_ver: u64,
    /// Pre-tessellated cache for all board arrows and arrow labels.
    links_cache: LinksMeshCache,
    /// Cached bottom-right zoom/coords pill label: `((zoom_pct, cx, cy), text)`.
    coords_cache: ((i32, i32, i32), String),
}

/// The modal dialogs (one at a time).
enum Dialog {
    /// Naming the board on its first save or "save as". `focus` puts the cursor in the name
    /// field on the first frame.
    SaveAs { name: String, focus: bool, checked_name: String, replaces: bool },
    /// Picking one of the boards in the boards folder (listed when the dialog opened).
    Open(Vec<save::Entry>),
    /// `cache_bytes`: size of the compressed video copies, measured when the dialog opened.
    Settings { cache_bytes: u64 },
}

/// What a dialog asked for; run after the dialog's UI so it can borrow `self` freely.
enum DialogAction {
    Save(String),
    Open(PathBuf),
    PickFolder,
    ResetFolder,
    SetAlwaysShowToolbar(bool),
    SetVideoMaxEdge(u32),
    ClearCache,
}

impl Default for Board {
    fn default() -> Self {
        let (tx, rx) = channel();
        Self {
            items: Vec::new(),
            next_id: 0,
            selected: HashSet::new(),
            pan: Vec2::ZERO,
            zoom: 1.0,
            zoom_to: None,
            middle_press: false,
            middle_panning: false,
            view_center: Pos2::ZERO,
            tx,
            rx,
            pending: 0,
            errors: Vec::new(),
            drag: None,
            links: Vec::new(),
            selected_link: None,
            connecting: None,
            editing: None,
            menu: None,
            loop_input: None,
            controls_hover: None,
            toolbar_visible: false,
            toolbar_height: 46.0,
            name: None,
            settings: Settings::load(),
            dialog: None,
            generation: 0,
            load_gen: Arc::new(AtomicU64::new(0)),
            item_rects: HashMap::new(),
            board_geom_ver: 1,
            links_cache: LinksMeshCache::default(),
            coords_cache: ((i32::MIN, i32::MIN, i32::MIN), String::new()),
        }
    }
}

impl Board {
    /// Decode media off the UI thread so large files don't freeze the window.
    fn load(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>, drop_at: Pos2) {
        for (i, path) in paths.into_iter().enumerate() {
            // Cascade multiple images so they don't stack exactly on top of each other.
            self.spawn_load(ctx, path, Place::At(drop_at + Vec2::splat(24.0 * i as f32)));
        }
    }

    fn spawn_load(&mut self, ctx: &egui::Context, path: PathBuf, place: Place) {
        self.pending += 1;
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let generation = self.generation;
        let load_gen = Arc::clone(&self.load_gen);
        let video = media::VideoOptions {
            max_edge: self.settings.video_max_edge,
        };
        media::LoaderPool::global().submit(move || {
            if load_gen.load(Ordering::Acquire) != generation {
                let _ = tx.send(Decoded { path, result: Err(String::new()), place, generation });
                return;
            }
            let result = media::decode(&path, &ctx, video);
            let _ = tx.send(Decoded { path, result, place, generation });
            ctx.request_repaint();
        });
    }

    fn receive(&mut self, ctx: &egui::Context) {
        while let Ok(decoded) = self.rx.try_recv() {
            self.pending -= 1;
            if decoded.generation != self.generation {
                continue;
            }
            let loaded = match decoded.result {
                Ok(loaded) => loaded,
                Err(e) => {
                    self.errors.push(format!("Couldn't load {}: {e}", decoded.path.display()));
                    continue;
                }
            };
            let [w, h] = loaded.size();
            let media = loaded.upload(ctx, &decoded.path.display().to_string());
            let content = Content::Media { media, path: decoded.path, shadow_cache: shapes::ShadowCache::default() };
            self.board_geom_ver = self.board_geom_ver.wrapping_add(1);
            match decoded.place {
                Place::At(center) => {
                    let size = Vec2::new(DEFAULT_WIDTH, DEFAULT_WIDTH * h as f32 / w as f32);
                    let id = self.new_id();
                    self.items.push(Item { id, content, pos: center - size / 2.0, size, turns: 0 });
                    self.select(id);
                }
                Place::Exact { id, pos, size, turns, loop_range } => {
                    if let Some(player) = media_video(&content) {
                        player.set_loop(loop_range);
                    }
                    // Below everything with a higher id: later restored items and anything added
                    // since opening.
                    let idx = self.items.iter().position(|i| i.id > id).unwrap_or(self.items.len());
                    self.items.insert(idx, Item { id, content, pos, size, turns });
                }
            }
        }
    }

    fn new_id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id - 1
    }

    fn select(&mut self, id: u64) {
        self.selected.clear();
        self.selected.insert(id);
        self.selected_link = None;
    }

    /// Remove everything selected: the selected items, or the selected arrow.
    fn remove_selected(&mut self) {
        if !self.selected.is_empty() {
            let removed = std::mem::take(&mut self.selected);
            self.items.retain(|item| !removed.contains(&item.id));
            self.links.retain(|l| !removed.contains(&l.from) && !removed.contains(&l.to));
            self.board_geom_ver = self.board_geom_ver.wrapping_add(1);
            if self.menu.is_some_and(|(target, _)| matches!(target, Target::Item(id) if removed.contains(&id))) {
                self.menu = None;
            }
            if self.editing.is_some_and(|(e, _)| removed.contains(&e)) {
                self.editing = None;
            }
        }
        if let Some(id) = self.selected_link.take() {
            self.remove_link(id);
        }
    }

    /// Add a new shape centered on `center` (board coordinates) and select it. Repeated adds at
    /// the same spot cascade instead of stacking exactly.
    fn add_shape(&mut self, kind: ShapeKind, center: Pos2) {
        let size = kind.default_size();
        let mut pos = center - size / 2.0;
        while self.items.iter().any(|i| (i.pos - pos).length() < 1.0) {
            pos += Vec2::splat(24.0);
        }
        let id = self.new_id();
        self.items.push(Item { id, content: Content::Shape(shapes::Shape::new(kind)), pos, size, turns: 0 });
        self.board_geom_ver = self.board_geom_ver.wrapping_add(1);
        self.select(id);
    }

    /// Add an arrow `from` → `to` unless it already exists (or would point at itself).
    fn connect(&mut self, from: u64, to: u64, text: String) {
        if from == to || self.links.iter().any(|l| l.from == from && l.to == to) {
            return;
        }
        let id = self.new_id();
        self.links.push(Link { id, from, to, text, label_cache: shapes::GalleyCache::default() });
        self.board_geom_ver = self.board_geom_ver.wrapping_add(1);
    }

    fn remove_link(&mut self, id: u64) {
        self.links.retain(|l| l.id != id);
        self.board_geom_ver = self.board_geom_ver.wrapping_add(1);
        if self.selected_link == Some(id) {
            self.selected_link = None;
        }
        if self.menu.is_some_and(|(target, _)| target == Target::Link(id)) {
            self.menu = None;
        }
        if self.editing.is_some_and(|(e, _)| e == id) {
            self.editing = None;
        }
    }

    fn clear(&mut self) {
        self.items.clear();
        self.links.clear();
        self.selected.clear();
        self.board_geom_ver = self.board_geom_ver.wrapping_add(1);
        (self.selected_link, self.drag, self.menu, self.connecting, self.editing, self.controls_hover) = (None, None, None, None, None, None);
    }

    /// Save under the current board's name, or ask for one (always, with `save_as`).
    fn save(&mut self, ctx: &egui::Context, save_as: bool) {
        match &self.name {
            Some(name) if !save_as => self.write(ctx, name.clone()),
            _ => {
                let name = self.name.clone().unwrap_or_else(|| self.unused_name());
                self.dialog = Some(Dialog::SaveAs { name, focus: true, checked_name: String::new(), replaces: false });
            }
        }
    }

    /// "Board N" with the lowest N that isn't taken in the boards folder.
    fn unused_name(&self) -> String {
        let taken: Vec<String> = save::list(&self.settings.boards_dir).into_iter().map(|e| e.name.to_lowercase()).collect();
        (1..).map(|n| format!("Board {n}")).find(|name| !taken.contains(&name.to_lowercase())).unwrap_or_default()
    }

    /// Write the board to `<boards folder>/<name>.kinetiqa`.
    fn write(&mut self, ctx: &egui::Context, name: String) {
        let file = save::path_for(&self.settings.boards_dir, &name);
        let items = self
            .items
            .iter()
            .map(|item| {
                let loop_range = item.video().and_then(VideoPlayer::loop_range).map(|(a, b)| [a, b]);
                let (path, shape) = match &item.content {
                    Content::Media { path, .. } => (Some(path.clone()), None),
                    Content::Shape(s) => {
                        let shape = save::ShapeFile { kind: s.kind, text: s.text.clone(), color: [s.color.r(), s.color.g(), s.color.b()] };
                        (None, Some(shape))
                    }
                };
                let rotation = u32::from(item.turns) * 90;
                save::ItemFile { path, shape, pos: item.pos.into(), size: item.size.into(), rotation, loop_range }
            })
            .collect();
        // Links refer to items by their index in the saved list (ids aren't kept across saves).
        let index: HashMap<u64, usize> = self.items.iter().enumerate().map(|(i, item)| (item.id, i)).collect();
        let links = self
            .links
            .iter()
            .filter_map(|l| Some(save::LinkFile { from: *index.get(&l.from)?, to: *index.get(&l.to)?, text: l.text.clone() }))
            .collect();
        match save::write(&file, save::BoardFile::new(self.pan.into(), self.zoom, items, links)) {
            Ok(()) => self.set_name(ctx, name),
            Err(e) => self.errors.push(format!("Couldn't save {}: {e}", file.display())),
        }
    }

    /// Replace the current board with the one saved in `file`.
    fn open(&mut self, ctx: &egui::Context, file: &Path) {
        let board = match save::read(file) {
            Ok(board) => board,
            Err(e) => {
                self.errors.push(format!("Couldn't open {}: {e}", file.display()));
                return;
            }
        };
        self.generation += 1;
        self.load_gen.store(self.generation, Ordering::Release);
        self.clear();
        self.errors.clear();
        self.zoom_to = None;
        self.pan = board.pan.into();
        self.zoom = if board.zoom.is_finite() && board.zoom > 0.0 { board.zoom } else { 1.0 };
        let mut ids = Vec::with_capacity(board.items.len());
        for item in board.items {
            let id = self.new_id();
            ids.push(id);
            let (pos, size) = (Pos2::from(item.pos), Vec2::from(item.size).max(Vec2::splat(MIN_EDGE)));
            // Rounded to the nearest quarter turn, in case the file was edited by hand.
            let turns = ((item.rotation % 360 + 45) / 90 % 4) as u8;
            if let Some(s) = item.shape {
                // Shapes need no loading. Pushed in saved order, so media finishing later still
                // slots in at the right depth (below any higher id).
                let [r, g, b] = s.color;
                let shape = shapes::Shape::with_fields(s.kind, s.text, Color32::from_rgb(r, g, b));
                self.items.push(Item { id, content: Content::Shape(shape), pos, size, turns });
            } else if let Some(path) = item.path {
                let loop_range = item.loop_range.map(|[a, b]| (a, b));
                self.spawn_load(ctx, path, Place::Exact { id, pos, size, turns, loop_range });
            }
        }
        for link in board.links {
            if let (Some(&from), Some(&to)) = (ids.get(link.from), ids.get(link.to)) {
                self.connect(from, to, link.text);
            }
        }
        self.set_name(ctx, file.file_stem().unwrap_or_default().to_string_lossy().into_owned());
    }

    fn set_name(&mut self, ctx: &egui::Context, name: String) {
        ctx.send_viewport_cmd(egui::ViewportCommand::Title(format!("{name} — Kinetiqa")));
        self.name = Some(name);
    }

    fn set_boards_dir(&mut self, dir: PathBuf) {
        self.settings.boards_dir = dir;
        self.save_settings();
    }

    fn save_settings(&mut self) {
        if let Err(e) = self.settings.save() {
            self.errors.push(format!("Couldn't save settings: {e}"));
        }
    }

    /// Items still loading aren't in `items` yet, so saving then would leave them out.
    fn can_save(&self) -> bool {
        self.pending == 0
    }

    /// Ask where to save item `id`'s loop section, then save it in the background, cut from the
    /// original video.
    fn save_loop(&mut self, id: u64) {
        let Some(item) = self.items.iter().find(|i| i.id == id) else { return };
        let Content::Media { path, .. } = &item.content else { return };
        let Some((start, end)) = item.video().and_then(VideoPlayer::loop_range) else { return };
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        // `:` isn't allowed in Windows file names, so the times use `m.ss` instead of `m:ss`.
        let mark = |t: f64| format_mark(t).replace(':', ".");
        let name = format!("{stem} loop {}-{}.mp4", mark(start), mark(end));
        let mut dialog = rfd::FileDialog::new().set_file_name(name).add_filter("MP4 video", &["mp4"]);
        if let Some(dir) = path.parent().filter(|d| d.is_dir()) {
            dialog = dialog.set_directory(dir);
        }
        let Some(mut dst) = dialog.save_file() else { return };
        if dst.extension().is_none() {
            dst.set_extension("mp4");
        }
        if dst == *path {
            self.errors.push("Couldn't save the loop: that's the original video".into());
            return;
        }
        clip::save(path.clone(), dst, start, end);
    }

    /// Turn item `id` a quarter turn around its center, clockwise or counter-clockwise.
    fn rotate(&mut self, id: u64, clockwise: bool) {
        let Some(item) = self.items.iter_mut().find(|i| i.id == id) else { return };
        item.turns = (item.turns + if clockwise { 1 } else { 3 }) % 4;
        let center = item.pos + item.size / 2.0;
        item.size = item.size.yx();
        item.pos = center - item.size / 2.0;
        self.board_geom_ver = self.board_geom_ver.wrapping_add(1);
    }

    fn remove(&mut self, id: u64) {
        self.items.retain(|item| item.id != id);
        self.links.retain(|l| l.from != id && l.to != id);
        self.selected.remove(&id);
        self.board_geom_ver = self.board_geom_ver.wrapping_add(1);
        if self.menu.is_some_and(|(target, _)| target == Target::Item(id)) {
            self.menu = None;
        }
        if self.editing.is_some_and(|(e, _)| e == id) {
            self.editing = None;
        }
    }

    /// Change the zoom while keeping the board point under `anchor` (screen space) fixed on
    /// screen. `center` is the canvas center. There's no zoom limit; only values that would
    /// break the coordinate math (zero, infinite, NaN) are ignored.
    fn zoom_around(&mut self, center: Pos2, anchor: Pos2, zoom: f32) {
        if !(zoom.is_finite() && zoom > 0.0) {
            return;
        }
        let board_point = (anchor - center - self.pan) / self.zoom;
        self.pan = anchor - center - board_point * zoom;
        self.zoom = zoom;
    }

    /// Open / Save / Save as shortcuts. Handled every frame rather than in `toolbar()`, which
    /// doesn't run while the toolbar is hidden.
    fn shortcuts(&mut self, ctx: &egui::Context) {
        let cmd = egui::Modifiers::COMMAND;
        let open_key = egui::KeyboardShortcut::new(cmd, Key::O);
        let save_key = egui::KeyboardShortcut::new(cmd, Key::S);
        let save_as_key = egui::KeyboardShortcut::new(cmd | egui::Modifiers::SHIFT, Key::S);
        // Check the longer shortcut first: consuming Ctrl+S would also match Ctrl+Shift+S.
        let (save_as_pressed, save_pressed, open_pressed) = ctx.input_mut(|i| {
            (i.consume_shortcut(&save_as_key), i.consume_shortcut(&save_key), i.consume_shortcut(&open_key))
        });
        if open_pressed {
            self.dialog = Some(Dialog::Open(save::list(&self.settings.boards_dir)));
        }
        if self.can_save() && (save_pressed || save_as_pressed) {
            self.save(ctx, save_as_pressed);
        }
    }

    /// The toolbar overlays the top of the board and slides in only when the pointer is near the
    /// top edge (or something needs it visible). It's an overlay rather than a panel so showing
    /// it doesn't resize the canvas — which would shift the whole board, since `pan` is measured
    /// from the canvas center.
    fn toolbar_overlay(&mut self, ui: &egui::Ui) {
        let ctx = ui.ctx();
        let screen = ui.max_rect();
        let pointer_y = ctx.input(|i| i.pointer.hover_pos()).map(|p| p.y - screen.top());
        // Once shown, it stays while the pointer is anywhere over it.
        let reveal = if self.toolbar_visible { self.toolbar_height } else { TOOLBAR_REVEAL };
        let show = self.settings.always_show_toolbar
            || pointer_y.is_some_and(|y| y <= reveal)
            || egui::Popup::is_any_open(ctx)
            || self.dialog.is_some()
            || !self.errors.is_empty()
            || self.pending > 0;
        self.toolbar_visible = show;
        let t = ctx.animate_bool_with_time(egui::Id::unique("toolbar-shown"), show, 0.15);

        if t < 1.0 {
            // A small handle at the top edge hints that the toolbar is up there.
            let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("toolbar-hint")));
            let handle = Rect::from_center_size(Pos2::new(screen.center().x, screen.top() + 5.0), Vec2::new(44.0, 4.0));
            painter.rect_filled(handle, 2.0, theme::TEXT_DIM.gamma_multiply(0.45 * (1.0 - t)));
        }
        if t <= 0.0 {
            return;
        }
        let pos = screen.left_top() - Vec2::new(0.0, (1.0 - t) * self.toolbar_height);
        let area = egui::Area::new(egui::Id::unique("toolbar"))
            .order(egui::Order::Foreground)
            .constrain(false)
            .fixed_pos(pos)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(theme::PANEL)
                    .inner_margin(Margin::symmetric(12, 9))
                    .shadow(egui::Shadow { offset: [0, 4], blur: 16, spread: 0, color: Color32::from_black_alpha((90.0 * t) as u8) })
                    .show(ui, |ui| {
                        ui.set_width(screen.width() - 24.0);
                        self.toolbar(ui);
                    });
            });
        self.toolbar_height = area.response.rect.height();
    }

    /// Toolbar adds go to the center of the visible board.
    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            brand(ui);
            ui.add_space(10.0);

            if primary_button(ui, "+  Add media").on_hover_text("Add images, GIFs or videos at the view center").clicked() {
                let all_media: Vec<&str> = IMAGE_EXTENSIONS.iter().chain(VIDEO_EXTENSIONS).copied().collect();
                if let Some(paths) = rfd::FileDialog::new()
                    .add_filter("Images & videos", &all_media)
                    .add_filter("Images", IMAGE_EXTENSIONS)
                    .add_filter("Videos", VIDEO_EXTENSIONS)
                    .pick_files()
                {
                    self.load(ui.ctx(), paths, self.view_center);
                }
            }
            let mut add = None;
            ui.menu_button("Shapes", |ui| {
                ui.label(RichText::new("FLOWCHART SHAPES").size(10.5).color(theme::TEXT_DIM));
                ui.add_space(2.0);
                egui::Grid::new("shape-palette").num_columns(2).spacing([4.0, 2.0]).show(ui, |ui| {
                    for (i, kind) in ShapeKind::ALL.into_iter().enumerate() {
                        if shape_entry(ui, kind).clicked() {
                            add = Some(kind);
                            ui.close();
                        }
                        if i % 2 == 1 {
                            ui.end_row();
                        }
                    }
                });
                ui.add_space(4.0);
                ui.label(RichText::new("Drag an item's → handle onto another to connect them").size(11.5).color(theme::TEXT_DIM));
            })
            .response
            .on_hover_text("Add flowchart shapes at the view center");
            if let Some(kind) = add {
                self.add_shape(kind, self.view_center);
            }
            let has_selection = !self.selected.is_empty() || self.selected_link.is_some();
            if ui.add_enabled(has_selection, egui::Button::new("🗑  Remove")).on_hover_text("Remove the selected items or arrow (Del)").clicked() {
                self.remove_selected();
            }
            if ui.add_enabled(!self.items.is_empty(), egui::Button::new("Clear")).on_hover_text("Remove everything from the board").clicked() {
                self.clear();
            }

            ui.separator();
            if ui.button("Open…").on_hover_text("Open a saved board (Ctrl+O)").clicked() {
                self.dialog = Some(Dialog::Open(save::list(&self.settings.boards_dir)));
            }
            let save_hint = if self.can_save() { "Save the board (Ctrl+S) · Ctrl+Shift+S to save under a new name" } else { "Wait for media to finish loading" };
            let save = ui.add_enabled(self.can_save(), egui::Button::new("Save")).on_hover_text(save_hint).on_disabled_hover_text(save_hint);
            if self.can_save() && save.clicked() {
                self.save(ui.ctx(), false);
            }

            ui.separator();
            // Zoom control: − / current % (click resets to 100%) / +.
            ui.scope(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                let square = Vec2::new(28.0, 0.0);
                if ui.add(egui::Button::new("−").min_size(square)).on_hover_text("Zoom out").clicked() {
                    self.zoom_to = Some(self.zoom / ZOOM_STEP);
                }
                let label = RichText::new(format!("{:.0}%", self.zoom * 100.0)).monospace();
                if ui.add(egui::Button::new(label).min_size(Vec2::new(58.0, 0.0))).on_hover_text("Scroll to zoom · click to reset to 100%").clicked() {
                    self.zoom_to = Some(1.0);
                }
                if ui.add(egui::Button::new("+").min_size(square)).on_hover_text("Zoom in").clicked() {
                    self.zoom_to = Some(self.zoom * ZOOM_STEP);
                }
            });

            if self.pending > 0 {
                ui.add_space(6.0);
                ui.spinner();
                ui.label(RichText::new(format!("Loading {}…", self.pending)).color(theme::TEXT_DIM));
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button(RichText::new("⚙").size(15.0)).on_hover_text("Settings").clicked() {
                    self.dialog = Some(Dialog::Settings { cache_bytes: proxy::cache_size() });
                }
                ui.separator();
                let count = self.items.len();
                ui.label(RichText::new(format!("{count} item{}", if count == 1 { "" } else { "s" })).color(theme::TEXT_DIM));
                // The hint is the first thing to go when the window is narrow, so it never
                // overlaps the buttons.
                let hint = RichText::new("Drag to move · edges to resize · double-click a shape to type · right-click for options")
                    .size(12.0)
                    .color(theme::TEXT_DIM.gamma_multiply(0.8));
                let hint = egui::WidgetText::from(hint).into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, egui::TextStyle::Body);
                if ui.available_width() > hint.size().x + 40.0 {
                    ui.separator();
                    ui.label(hint);
                }
            });
        });
        if !self.errors.is_empty() {
            ui.add_space(6.0);
            egui::Frame::new()
                .fill(theme::DANGER.gamma_multiply(0.12))
                .stroke(Stroke::new(1.0, theme::DANGER.gamma_multiply(0.4)))
                .corner_radius(7)
                .inner_margin(Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.colored_label(theme::DANGER, format!("⚠  {}", self.errors.join("; ")));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Dismiss").clicked() {
                                self.errors.clear();
                            }
                        });
                    });
                });
        }
    }

    /// The open dialog, if any (Escape or a click outside closes it).
    fn dialogs(&mut self, ctx: &egui::Context) {
        let Some(dialog) = &mut self.dialog else { return };
        let dir = self.settings.boards_dir.clone();
        let current = self.name.clone();
        let mut always_show_toolbar = self.settings.always_show_toolbar;
        let mut video_max_edge = self.settings.video_max_edge;
        let mut action = None;
        let mut close = false;
        let modal = egui::Modal::new(egui::Id::unique("dialog"))
            .frame(egui::Frame::popup(&ctx.global_style()).inner_margin(Margin::same(18)).corner_radius(10))
            .show(ctx, |ui| {
                ui.set_width(400.0);
                let folder_note = |ui: &mut egui::Ui, text: &str| {
                    ui.label(RichText::new(format!("{text} {}", dir.display())).size(12.0).color(theme::TEXT_DIM));
                };
                match dialog {
                    Dialog::SaveAs { name, focus, checked_name, replaces } => {
                        ui.label(RichText::new("Save board").size(17.0).strong().color(theme::TEXT));
                        folder_note(ui, "In");
                        ui.add_space(10.0);
                        let edit = ui.add(egui::TextEdit::singleline(name).hint_text("Board name").desired_width(f32::INFINITY));
                        if std::mem::take(focus) {
                            edit.request_focus();
                        }
                        let checked = save::check_name(name);
                        if *checked_name != *name {
                            checked_name.clone_from(name);
                            *replaces = checked
                                .is_ok_and(|n| current.as_deref() != Some(n) && save::path_for(&dir, n).exists());
                        }
                        let replaces = *replaces;
                        match checked {
                            Err(e) if !name.trim().is_empty() => {
                                ui.label(RichText::new(e).size(12.0).color(theme::DANGER));
                            }
                            Ok(n) if replaces => {
                                ui.label(RichText::new(format!("A board named “{n}” already exists and will be replaced.")).size(12.0).color(theme::DANGER));
                            }
                            _ => {}
                        }
                        ui.add_space(12.0);
                        ui.horizontal(|ui| {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let label = if replaces { "Replace" } else { "Save" };
                                let confirm = ui.add_enabled_ui(checked.is_ok(), |ui| primary_button(ui, label)).inner.clicked();
                                if ui.button("Cancel").clicked() {
                                    close = true;
                                }
                                let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                                if let Ok(n) = checked && (confirm || enter) {
                                    action = Some(DialogAction::Save(n.to_owned()));
                                }
                            });
                        });
                    }
                    Dialog::Open(entries) => {
                        ui.label(RichText::new("Open board").size(17.0).strong().color(theme::TEXT));
                        folder_note(ui, "From");
                        ui.add_space(10.0);
                        if entries.is_empty() {
                            ui.label(RichText::new("No saved boards in this folder yet.").color(theme::TEXT_DIM));
                        } else {
                            egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                                let now = SystemTime::now();
                                for entry in entries.iter() {
                                    let when = entry.modified.map(|t| time_ago(now, t)).unwrap_or_default();
                                    let row = egui::Button::new(RichText::new(&entry.name).color(theme::TEXT))
                                        .right_text(RichText::new(when).size(12.0).color(theme::TEXT_DIM))
                                        .selected(current.as_deref() == Some(entry.name.as_str()))
                                        .frame_when_inactive(false)
                                        .min_size(Vec2::new(ui.available_width(), 30.0));
                                    if ui.add(row).clicked() {
                                        action = Some(DialogAction::Open(entry.path.clone()));
                                    }
                                }
                            });
                        }
                        ui.add_space(12.0);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("Cancel").clicked() {
                                close = true;
                            }
                        });
                    }
                    Dialog::Settings { cache_bytes } => {
                        ui.label(RichText::new("Settings").size(17.0).strong().color(theme::TEXT));
                        ui.add_space(12.0);
                        ui.label(RichText::new("Boards folder").strong().color(theme::TEXT));
                        ui.label(RichText::new("Every board is saved to and opened from this folder.").size(12.0).color(theme::TEXT_DIM));
                        ui.add_space(6.0);
                        egui::Frame::new()
                            .fill(theme::SURFACE)
                            .stroke(Stroke::new(1.0, theme::BORDER))
                            .corner_radius(6)
                            .inner_margin(Margin::symmetric(10, 7))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.add(egui::Label::new(RichText::new(dir.display().to_string()).monospace().color(theme::TEXT)).wrap());
                            });
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            if ui.button("Change…").on_hover_text("Choose another folder for your boards").clicked() {
                                action = Some(DialogAction::PickFolder);
                            }
                            let is_default = dir == settings::default_boards_dir();
                            if ui.add_enabled(!is_default, egui::Button::new("Use default")).on_hover_text(settings::default_boards_dir().display().to_string()).clicked() {
                                action = Some(DialogAction::ResetFolder);
                            }
                        });
                        ui.add_space(14.0);
                        ui.label(RichText::new("Toolbar").strong().color(theme::TEXT));
                        if ui.checkbox(&mut always_show_toolbar, "Always show the top bar")
                            .on_hover_text("Off: the toolbar slides in when the pointer goes to the top edge")
                            .changed()
                        {
                            action = Some(DialogAction::SetAlwaysShowToolbar(always_show_toolbar));
                        }
                        ui.add_space(14.0);
                        ui.label(RichText::new("Videos").strong().color(theme::TEXT));
                        ui.label(
                            RichText::new("Bigger videos are compressed once to this size, then play from the copy. Applies to videos added or opened from now on.")
                                .size(12.0)
                                .color(theme::TEXT_DIM),
                        );
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            ui.label("Max resolution");
                            for &(edge, label) in settings::VIDEO_SIZES {
                                if ui.selectable_value(&mut video_max_edge, edge, label).changed() {
                                    action = Some(DialogAction::SetVideoMaxEdge(edge));
                                }
                            }
                        });
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(format!("Compressed copies: {}", format_bytes(*cache_bytes))).color(theme::TEXT_DIM));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let hint = settings::cache_dir().map(|d| d.display().to_string()).unwrap_or_default();
                                if ui.add_enabled(*cache_bytes > 0, egui::Button::new("Clear cache")).on_hover_text(hint).clicked() {
                                    action = Some(DialogAction::ClearCache);
                                }
                            });
                        });
                        ui.add_space(14.0);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("Close").clicked() {
                                close = true;
                            }
                        });
                    }
                }
            });
        if close || modal.should_close() {
            self.dialog = None;
        }
        match action {
            Some(DialogAction::Save(name)) => {
                self.dialog = None;
                self.write(ctx, name);
            }
            Some(DialogAction::Open(file)) => {
                self.dialog = None;
                self.open(ctx, &file);
            }
            Some(DialogAction::PickFolder) => {
                if let Some(dir) = rfd::FileDialog::new().set_directory(&dir).pick_folder() {
                    self.set_boards_dir(dir);
                }
            }
            Some(DialogAction::ResetFolder) => self.set_boards_dir(settings::default_boards_dir()),
            Some(DialogAction::SetAlwaysShowToolbar(on)) => {
                self.settings.always_show_toolbar = on;
                self.save_settings();
            }
            Some(DialogAction::SetVideoMaxEdge(edge)) => {
                self.settings.video_max_edge = edge;
                self.save_settings();
            }
            Some(DialogAction::ClearCache) => {
                proxy::clear_cache();
                if let Some(Dialog::Settings { cache_bytes }) = &mut self.dialog {
                    *cache_bytes = proxy::cache_size();
                }
            }
            None => {}
        }
    }

    fn board(&mut self, ui: &mut egui::Ui) {
        let (canvas, background) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        let painter = ui.painter_at(canvas);

        // Coalesce frame-wide input queries into one lock acquisition.
        let (now, shift, multi, hover_pos, latest_pos, pointer_delta, zoom_factor, files_hovered, dropped) = ui.input(|i| {
            let factor = i.zoom_delta() * (i.smooth_scroll_delta.y * ZOOM_SPEED).exp();
            let dropped: Vec<PathBuf> = if i.raw.dropped_files.is_empty() {
                Vec::new()
            } else {
                i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect()
            };
            (
                i.time,
                i.modifiers.shift,
                i.modifiers.command,
                i.pointer.hover_pos(),
                i.pointer.latest_pos(),
                i.pointer.delta(),
                factor,
                !i.raw.hovered_files.is_empty(),
                dropped,
            )
        });

        // Background: drag to pan. Clicks (deselect, or pick an arrow) are handled after the
        // item loop, once this frame's arrow positions are known.
        if background.dragged() {
            self.pan += background.drag_delta();
        }
        // Middle button pans from anywhere on the board, items included. A press over the toolbar
        // or a menu (another layer) doesn't start a pan.
        if std::mem::take(&mut self.middle_press) {
            self.middle_panning = ui.rect_contains_pointer(canvas);
        }
        if self.middle_panning {
            self.pan += pointer_delta;
        }

        // Scroll wheel (or pinch / ctrl+scroll) zooms around the cursor. `rect_contains_pointer`
        // is layer-aware, so scrolling over the right-click menu doesn't zoom the board.
        if zoom_factor != 1.0
            && let Some(cursor) = hover_pos
            && ui.rect_contains_pointer(canvas)
        {
            self.zoom_around(canvas.center(), cursor, self.zoom * zoom_factor);
        }
        if let Some(zoom) = self.zoom_to.take() {
            self.zoom_around(canvas.center(), canvas.center(), zoom);
        }

        grid::paint(&painter, canvas, canvas.size() / 2.0 + self.pan, self.zoom);

        let (pan, zoom) = (self.pan, self.zoom);
        self.view_center = (-pan / zoom).to_pos2();
        let to_screen = |p: Pos2| canvas.center() + pan + p.to_vec2() * zoom;
        // Items moved together by a drag go where the pointer is now, before anything is painted.
        // Moving them here (not in the item loop) keeps the whole group in step in one frame.
        if let Some(drag) = &self.drag
            && !drag.group.is_empty()
            && let Some(pointer) = latest_pos
        {
            let delta = (pointer - drag.start_pointer) / zoom;
            let mut moved = false;
            for item in &mut self.items {
                if let Some(&start) = drag.group.get(&item.id) {
                    let new_pos = start + delta;
                    if item.pos != new_pos {
                        item.pos = new_pos;
                        moved = true;
                    }
                }
            }
            if moved {
                self.board_geom_ver = self.board_geom_ver.wrapping_add(1);
            }
        }
        // Arrows go below every item, but where they end depends on where items are after this
        // frame's drag — so reserve their spot in the paint order now and fill it in after the loop.
        let links_slot = (!self.links.is_empty()).then(|| painter.add(egui::Shape::Noop));
        let mut bring_to_front = None;
        let mut menu_opened = false;
        let mut controls_hover = None;
        let mut start_editing = None;
        let mut start_connecting = None;
        let ctx = ui.ctx().clone();
        let pass_nr = ctx.cumulative_pass_nr();
        let font_atlas_size = ui.fonts_mut(|f| f.font_image_size());

        for item in &mut self.items {
            let rect = Rect::from_min_size(to_screen(item.pos), item.size * zoom);
            // Grow the hit area slightly so edges can be grabbed from just outside the image.
            let hit = rect.expand(EDGE_GRAB);
            if !hit.intersects(canvas) {
                if let Some(player) = item.video() {
                    player.set_visible(false);
                }
                continue;
            }
            let response = ui.interact(hit, egui::Id::unique(("item", item.id)), Sense::click_and_drag());

            // Resize cursor while hovering an edge (or while resizing).
            // Edges only resize when this is the sole selection; a group just moves.
            let resizable = self.selected.len() <= 1;
            let active_grab = self.drag.as_ref().filter(|d| d.id == item.id).map(|d| d.grab);
            let hover_grab = response.hover_pos().filter(|_| resizable).map(|p| Grab::at(rect, p)).unwrap_or_default();
            let grab_for_cursor = active_grab.unwrap_or(hover_grab);
            if grab_for_cursor.is_resize() && (response.hovered() || response.dragged()) {
                ui.ctx().set_cursor_icon(grab_for_cursor.cursor());
            }

            let in_selection = self.selected.contains(&item.id);
            if response.clicked() && multi {
                // Ctrl+click toggles this item in the selection.
                self.selected_link = None;
                if in_selection {
                    self.selected.remove(&item.id);
                } else {
                    self.selected.insert(item.id);
                }
                bring_to_front = Some(item.id);
            } else if response.drag_started() || response.clicked() || response.secondary_clicked() {
                // Pressing an item that's already selected keeps the rest of the selection so the
                // group moves together; a plain click selects just this item. Ctrl+drag adds it.
                if multi && response.drag_started() {
                    self.selected.insert(item.id);
                } else if !in_selection || response.clicked() {
                    self.selected.clear();
                    self.selected.insert(item.id);
                }
                self.selected_link = None;
                bring_to_front = Some(item.id);
            }
            if response.double_clicked() && item.shape_kind().is_some() {
                start_editing = Some(item.id);
            }
            if response.drag_started()
                && let Some(pointer) = response.interact_pointer_pos()
            {
                let grab = if resizable { Grab::at(rect, pointer) } else { Grab::default() };
                // Moves are applied next frame from `group` (filled in after this loop).
                self.drag = Some(Drag {
                    id: item.id,
                    grab,
                    start_pointer: pointer,
                    start_pos: item.pos,
                    start_size: item.size,
                    group: HashMap::new(),
                });
                self.menu = None;
            }
            if response.dragged()
                && let (Some(drag), Some(pointer)) = (self.drag.as_ref(), response.interact_pointer_pos())
                && drag.id == item.id
                && drag.grab.is_resize()
            {
                // Pointer moves in screen space; convert to board units.
                let delta = (pointer - drag.start_pointer) / zoom;
                // Media keeps its aspect ratio; shapes stretch freely unless Shift is held.
                let keep_aspect = item.shape_kind().is_none() || shift;
                let (new_pos, new_size) = resized(drag, delta, keep_aspect);
                if item.pos != new_pos || item.size != new_size {
                    item.pos = new_pos;
                    item.size = new_size;
                    self.board_geom_ver = self.board_geom_ver.wrapping_add(1);
                }
            }
            if response.drag_stopped() {
                self.drag = None;
            }

            if response.secondary_clicked() {
                let at = response.interact_pointer_pos().unwrap_or(rect.center());
                self.menu = Some((Target::Item(item.id), at));
                menu_opened = true;
            }

            // Paint at the position updated by this frame's drag, not the stale one, so the
            // image sticks to the cursor instead of trailing a frame behind.
            let rect = Rect::from_min_size(to_screen(item.pos), item.size * zoom);
            let radius = ITEM_RADIUS * zoom;
            let editing = self.editing.is_some_and(|(id, _)| id == item.id);
            match &mut item.content {
                Content::Media { media, shadow_cache, .. } => {
                    if let Some(player) = media.video() {
                        player.set_visible(true);
                    }
                    media.update(now);
                    if rect.width() >= 24.0 && rect.height() >= 24.0 {
                        shadow_cache.paint(&painter, &ctx, rect, item.size, radius, zoom);
                    }
                    if let Some(shape) = media.video_shape(rect, radius, item.turns, pass_nr) {
                        painter.add(shape);
                    } else if let Some((texture, next_change)) = media.current(now) {
                        if let Some(secs) = next_change {
                            ctx.request_repaint_after(std::time::Duration::from_secs_f64(secs));
                        }
                        // Laid out unrotated around the same center, then turned into `rect`.
                        let upright = shapes::upright(rect, item.turns);
                        let full = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
                        let image = egui::epaint::RectShape::filled(upright, radius, Color32::WHITE)
                            .with_texture(texture, full)
                            .with_angle(f32::from(item.turns) * std::f32::consts::FRAC_PI_2);
                        painter.add(image);
                    }
                }
                Content::Shape(shape) => {
                    shapes::paint_cached(&painter, &ctx, shape, rect, item.size, item.turns, zoom, editing, font_atlas_size);
                }
            }

            // Selection ring + corner handles, or a faint ring on hover. Drawn right after the
            // item so items above it still cover it.
            let selected = in_selection;
            let hovered = response.hovered() || response.dragged() || self.controls_hover == Some(item.id);
            if selected {
                painter.rect_stroke(rect, radius, Stroke::new(2.0, theme::ACCENT), StrokeKind::Outside);
                for corner in [rect.left_top(), rect.right_top(), rect.left_bottom(), rect.right_bottom()] {
                    painter.circle(corner, 4.5, theme::TEXT, Stroke::new(1.5, theme::ACCENT));
                }
            } else if hovered {
                painter.rect_stroke(rect, radius, Stroke::new(1.0, Color32::from_white_alpha(70)), StrokeKind::Outside);
            }
            if (selected || hovered)
                && let Content::Media { media, .. } = &item.content
                && let Some(badge) = media.badge()
                && rect.width() > 80.0
                && rect.height() > 40.0
            {
                pill(&painter, rect.left_top() + Vec2::splat(8.0), Align2::LEFT_TOP, badge, 10.0, Color32::from_black_alpha(170), theme::TEXT);
            }
            if let Some(player) = item.video()
                && player.is_failed()
            {
                draw_broken(&painter, rect, radius);
            } else if let Some(player) = item.video()
                && player.is_waiting()
            {
                // Held until its compressed copy is ready; the compression screen covers the board.
            } else if let Some(player) = item.video()
                && rect.width() >= VIDEO_CONTROLS_MIN.x
                && rect.height() >= VIDEO_CONTROLS_MIN.y
            {
                if selected || hovered {
                    if video_controls(ui, &painter, rect, player, item.id) {
                        controls_hover = Some(item.id);
                    }
                } else if player.is_paused() {
                    draw_paused_badge(&painter, rect.center());
                }
            }

            // Label editor, laid over the label area. Registered after the item, so typing and
            // selecting text win over the item's own clicks/drags.
            if editing && let Content::Shape(shape) = &mut item.content {
                let area = shapes::text_rect(shape.kind, rect, item.turns, zoom);
                let edit = egui::TextEdit::multiline(&mut shape.text)
                    .id(egui::Id::unique(("shape-text", item.id)))
                    .frame(egui::Frame::NONE)
                    .margin(Margin::ZERO)
                    .align(Align2::CENTER_CENTER)
                    .font(egui::FontId::proportional(shapes::FONT_SIZE * zoom))
                    .text_color(theme::TEXT)
                    .desired_width(area.width())
                    .min_size(area.size());
                let edit = ui.put(area, edit);
                if let Some((_, focus)) = &mut self.editing
                    && std::mem::take(focus)
                {
                    edit.request_focus();
                } else if !edit.has_focus() {
                    // Clicked elsewhere or pressed Escape.
                    self.editing = None;
                }
            }

            // Connect handle just right of the item: drag it onto another item to add an arrow.
            // It touches the item's grab zone so the pointer can travel to it without the item
            // losing hover (which would hide the handle on the way).
            if (selected || hovered)
                && !editing
                && self.connecting.is_none()
                && self.drag.as_ref().is_none_or(|d| d.id != item.id)
                && rect.width() >= 24.0
                && rect.height() >= 16.0
            {
                let center = Pos2::new(rect.right() + EDGE_GRAB + CONNECT_HANDLE / 2.0 - 1.0, rect.center().y);
                let handle = ui
                    .interact(Rect::from_center_size(center, Vec2::splat(CONNECT_HANDLE)), egui::Id::unique(("connect", item.id)), Sense::drag())
                    .on_hover_cursor(egui::CursorIcon::Crosshair)
                    .on_hover_text("Drag onto another item to draw an arrow");
                if handle.hovered() || handle.dragged() {
                    controls_hover = Some(item.id);
                }
                if handle.drag_started() {
                    start_connecting = Some(item.id);
                }
                draw_connect_handle(&painter, center, handle.hovered());
            }
        }
        self.controls_hover = controls_hover;
        // A group drag records where each selected item started (they haven't moved yet this frame).
        if let Some(drag) = self.drag.as_mut()
            && drag.group.is_empty()
            && !drag.grab.is_resize()
        {
            drag.group = self.items.iter().filter(|i| self.selected.contains(&i.id)).map(|i| (i.id, i.pos)).collect();
        }
        if let Some(id) = start_editing {
            self.editing = Some((id, true));
            self.menu = None;
        }
        if let Some(id) = start_connecting {
            self.connecting = Some(id);
            self.menu = None;
        }

        let editing = self.editing.map(|(id, _)| id);
        let screen_origin = canvas.center() + pan;
        let zoom_bits = zoom.to_bits();
        let geom_stale = self.links_cache.geom_ver != self.board_geom_ver
            || self.links_cache.geom_zoom_bits != zoom_bits
            || self.links_cache.geom_editing != editing
            || self.links_cache.pan_steps >= 512;
        let need_rects = self.connecting.is_some() || (links_slot.is_some() && geom_stale);
        if need_rects {
            self.item_rects.clear();
            self.item_rects.reserve(self.items.len());
            for i in &self.items {
                self.item_rects.insert(i.id, (Rect::from_min_size(to_screen(i.pos), i.size * zoom), i.shape_kind()));
            }
        }
        if let Some(links_slot) = links_slot {
            // 1. Keep hit-test geometry (`hits`) in sync with board-space geometry & current pan.
            if geom_stale {
                let rects = &self.item_rects;
                self.links_cache.hits.clear();
                self.links_cache.hits.reserve(self.links.len());
                for l in &mut self.links {
                    let (Some(&(a, ka)), Some(&(b, kb))) = (rects.get(&l.from), rects.get(&l.to)) else {
                        continue;
                    };
                    let (a, b) = (shapes::boundary_point(ka, a, b.center()), shapes::boundary_point(kb, b, a.center()));
                    let label_rect = if editing == Some(l.id) {
                        None
                    } else {
                        shapes::layout_link_label(&painter, &mut l.label_cache, &l.text, a.lerp(b, 0.5), zoom).map(|(_, _, r)| r)
                    };
                    self.links_cache.hits.push((l.id, a, b, label_rect));
                }
                self.links_cache.geom_ver = self.board_geom_ver;
                self.links_cache.geom_zoom_bits = zoom_bits;
                self.links_cache.geom_editing = editing;
                self.links_cache.geom_origin = screen_origin;
                // An arrow being edited can lose an end (its item removed); stop editing it then.
                if let Some(id) = editing
                    && let Some(link) = self.links.iter().find(|l| l.id == id)
                    && !(rects.contains_key(&link.from) && rects.contains_key(&link.to))
                {
                    self.editing = None;
                }
            } else {
                let delta = screen_origin - self.links_cache.geom_origin;
                if delta != Vec2::ZERO {
                    for (_, a, b, label_rect) in &mut self.links_cache.hits {
                        *a += delta;
                        *b += delta;
                        if let Some(r) = label_rect {
                            *r = r.translate(delta);
                        }
                    }
                    self.links_cache.geom_origin = screen_origin;
                }
            }

            // 2. Hit-test arrows only when pointer interacts with the bare background.
            let link_at = |hits: &[(u64, Pos2, Pos2, Option<Rect>)], p: Pos2| {
                hits.iter().rev().find(|s| s.3.is_some_and(|r| r.contains(p))).map(|s| s.0).or_else(|| {
                    hits.iter()
                        .map(|&(id, a, b, _)| (id, shapes::distance_to_segment(p, a, b)))
                        .filter(|&(_, d)| d <= LINK_GRAB)
                        .min_by(|x, y| x.1.total_cmp(&y.1))
                        .map(|(id, _)| id)
                })
            };
            let hovered_link = if background.dragged() {
                None
            } else {
                background.hover_pos().and_then(|p| link_at(&self.links_cache.hits, p))
            };
            if hovered_link.is_some() {
                ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
            }
            if background.clicked() {
                self.selected.clear();
                self.selected_link = background.interact_pointer_pos().and_then(|p| link_at(&self.links_cache.hits, p));
            }
            if background.secondary_clicked()
                && let Some(at) = background.interact_pointer_pos()
                && let Some(id) = link_at(&self.links_cache.hits, at)
            {
                self.selected.clear();
                self.selected_link = Some(id);
                self.menu = Some((Target::Link(id), at));
                menu_opened = true;
            }
            // Double-clicking an arrow (or its label) edits its label.
            if background.double_clicked()
                && let Some(at) = background.interact_pointer_pos()
                && let Some(id) = link_at(&self.links_cache.hits, at)
            {
                self.selected.clear();
                self.selected_link = Some(id);
                self.editing = Some((id, true));
                self.menu = None;
            }

            // 3. Emit cached pre-tessellated mesh for all arrows + labels, rebuilding only when
            //    geometry, selection/hover, zoom, DPI scale, or font atlas changes.
            let ppp = ctx.pixels_per_point();
            let mesh_key = (self.board_geom_ver, zoom_bits, ppp.to_bits(), font_atlas_size, self.selected_link, hovered_link, editing);
            let mut extra_plate: Option<egui::Shape> = None;
            if self.links_cache.mesh_key != mesh_key || self.links_cache.pan_steps >= 512 {
                let mut arrows = Vec::with_capacity(self.links_cache.hits.len() * 4);
                for (i, &(id, a, b, _)) in self.links_cache.hits.iter().enumerate() {
                    let (color, width) = if self.selected_link == Some(id) {
                        (theme::ACCENT, 2.5)
                    } else if hovered_link == Some(id) {
                        (theme::TEXT, 2.0)
                    } else {
                        (theme::TEXT_DIM, 1.75)
                    };
                    shapes::paint_arrow(&mut arrows, a, b, (width * zoom).clamp(1.0, width * 2.0), color, zoom);
                    if editing != Some(id) {
                        let idx = if self.links.get(i).is_some_and(|l| l.id == id) {
                            Some(i)
                        } else {
                            self.links.iter().position(|l| l.id == id)
                        };
                        if let Some(idx) = idx {
                            let link = &mut self.links[idx];
                            if let Some((at, galley, rect)) = shapes::layout_link_label(&painter, &mut link.label_cache, &link.text, a.lerp(b, 0.5), zoom) {
                                shapes::paint_link_label(&mut arrows, at, galley, rect, zoom);
                            }
                        }
                    }
                }
                let clipped = if arrows.is_empty() {
                    Vec::new()
                } else {
                    ctx.tessellate(vec![egui::epaint::ClippedShape::new(Rect::EVERYTHING, egui::Shape::Vec(arrows))], ppp)
                };
                self.links_cache.meshes.clear();
                for p in clipped {
                    if let egui::epaint::Primitive::Mesh(m) = p.primitive
                        && !m.is_empty()
                    {
                        self.links_cache.meshes.push(Arc::new(m));
                    }
                }
                self.links_cache.mesh_key = mesh_key;
                self.links_cache.mesh_origin = screen_origin;
                self.links_cache.pan_steps = 0;
            } else {
                let delta = screen_origin - self.links_cache.mesh_origin;
                if delta != Vec2::ZERO {
                    for mesh in &mut self.links_cache.meshes {
                        Arc::make_mut(mesh).translate(delta);
                    }
                    self.links_cache.mesh_origin = screen_origin;
                    self.links_cache.pan_steps += 1;
                }
            }

            // Label editor at the midpoint, on a plate that hides the line under the text.
            if let Some(id) = editing
                && let Some(&(_, a, b, _)) = self.links_cache.hits.iter().find(|h| h.0 == id)
                && let Some(link) = self.links.iter_mut().find(|l| l.id == id)
            {
                let font = egui::FontId::proportional(shapes::LINK_FONT_SIZE * zoom);
                let lines = link.text.lines().count().max(1) as f32;
                let size = Vec2::new(shapes::LINK_LABEL_WIDTH * zoom, ui.fonts_mut(|f| f.row_height(&font)) * lines);
                let area = Rect::from_center_size(a.lerp(b, 0.5), size);
                extra_plate = Some(egui::Shape::rect_filled(area.expand2(Vec2::new(5.0, 2.0) * zoom), 4.0 * zoom, theme::CANVAS));
                let edit = egui::TextEdit::multiline(&mut link.text)
                    .id(egui::Id::unique(("link-text", id)))
                    .frame(egui::Frame::NONE)
                    .margin(Margin::ZERO)
                    .align(Align2::CENTER_CENTER)
                    .font(font)
                    .text_color(theme::TEXT)
                    .desired_width(area.width())
                    .min_size(area.size());
                let edit = ui.put(area, edit);
                if edit.changed() {
                    self.board_geom_ver = self.board_geom_ver.wrapping_add(1);
                }
                if let Some((_, focus)) = &mut self.editing
                    && std::mem::take(focus)
                {
                    edit.request_focus();
                } else if !edit.has_focus() {
                    // Clicked elsewhere or pressed Escape.
                    self.editing = None;
                }
            }

            if self.links_cache.meshes.len() == 1 && extra_plate.is_none() {
                painter.set(links_slot, egui::Shape::Mesh(Arc::clone(&self.links_cache.meshes[0])));
            } else {
                let mut out = Vec::with_capacity(self.links_cache.meshes.len() + usize::from(extra_plate.is_some()));
                for mesh in &self.links_cache.meshes {
                    out.push(egui::Shape::Mesh(Arc::clone(mesh)));
                }
                if let Some(plate) = extra_plate {
                    out.push(plate);
                }
                painter.set(links_slot, egui::Shape::Vec(out));
            }
        } else if background.clicked() {
            self.selected.clear();
            self.selected_link = None;
        }

        // New arrow being dragged out of a connect handle: preview it (snapped to the item under
        // the pointer, if any) and create it on release.
        if let Some(from) = self.connecting {
            let rects = &self.item_rects;
            let pointer = latest_pos;
            let target = pointer.and_then(|p| self.items.iter().rev().find(|i| i.id != from && rects[&i.id].0.contains(p)).map(|i| i.id));
            if let (Some(p), Some(&(a, ka))) = (pointer, rects.get(&from)) {
                let (end, toward) = match target.and_then(|t| rects.get(&t)) {
                    Some(&(b, kb)) => {
                        painter.rect_stroke(b, ITEM_RADIUS * zoom, Stroke::new(2.0, theme::ACCENT), StrokeKind::Outside);
                        (shapes::boundary_point(kb, b, a.center()), b.center())
                    }
                    None => (p, p),
                };
                let mut preview = Vec::new();
                shapes::paint_arrow(&mut preview, shapes::boundary_point(ka, a, toward), end, 2.0, theme::ACCENT, zoom);
                painter.extend(preview);
            }
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            let (released, down) = ui.input(|i| (i.pointer.primary_released(), i.pointer.primary_down()));
            if released || !down {
                if released && let Some(to) = target {
                    self.connect(from, to, String::new());
                }
                self.connecting = None;
            }
        }

        if let Some(id) = bring_to_front
            && let Some(idx) = self.items.iter().position(|i| i.id == id) {
                let item = self.items.remove(idx);
                self.items.push(item);
            }
        if let Some((target, at)) = self.menu {
            // A shape's current color, read up front so the menu UI doesn't borrow `self`.
            let shape_color = match target {
                Target::Item(id) => self.items.iter().find(|i| i.id == id).and_then(|i| match &i.content {
                    Content::Shape(s) => Some(s.color),
                    Content::Media { .. } => None,
                }),
                Target::Link(_) => None,
            };
            // A video's loop range and length, likewise; `Some` only for video items.
            let video = match target {
                Target::Item(id) => self.items.iter().find(|i| i.id == id).and_then(Item::video).map(|p| (p.loop_range(), p.duration())),
                Target::Link(_) => None,
            };
            if let (Target::Item(id), Some((range, _))) = (target, video)
                && self.loop_input.as_ref().is_none_or(|(for_id, ..)| *for_id != id)
            {
                let total = video.and_then(|(_, d)| d).unwrap_or(0.0);
                self.loop_input = Some((id, range.unwrap_or((0.0, total))));
            }
            let loop_input = &mut self.loop_input;
            let mut action = None;
            let area = egui::Area::new(egui::Id::unique("image-options"))
                .order(egui::Order::Foreground)
                .fixed_pos(at)
                .show(ui.ctx(), |ui| {
                    egui::Frame::menu(ui.style()).show(ui, |ui| {
                        ui.set_min_width(170.0);
                        let heading = match (target, shape_color) {
                            (Target::Link(_), _) => "ARROW",
                            (_, Some(_)) => "SHAPE",
                            _ if video.is_some() => "VIDEO",
                            _ => "ITEM",
                        };
                        ui.label(RichText::new(heading).size(10.5).color(theme::TEXT_DIM));
                        ui.add_space(2.0);
                        if let Some(current) = shape_color {
                            if menu_item(ui, RichText::new("Edit text").color(theme::TEXT)).on_hover_text("Or double-click the shape · Enter").clicked() {
                                action = Some(MenuAction::EditText);
                            }
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 3.0;
                                for (name, color) in shapes::PALETTE {
                                    if color_swatch(ui, color, color == current).on_hover_text(name).clicked() {
                                        action = Some(MenuAction::Color(color));
                                    }
                                }
                            });
                            ui.separator();
                        }
                        if let Some((range, duration)) = video
                            && let Some((_, marks)) = loop_input.as_mut()
                        {
                            let (picked, scrub) = loop_section(ui, marks, range, duration);
                            if let Some(a) = picked {
                                action = Some(MenuAction::Loop(a));
                            } else if let Some(t) = scrub {
                                action = Some(MenuAction::Scrub(t));
                            }
                            if range.is_some()
                                && menu_item(ui, RichText::new("Save loop as video…").color(theme::TEXT))
                                    .on_hover_text("Cut from the original video, at full size")
                                    .clicked()
                            {
                                action = Some(MenuAction::SaveLoop);
                            }
                            ui.separator();
                        }
                        if matches!(target, Target::Item(_)) {
                            if menu_item(ui, RichText::new("Rotate right").color(theme::TEXT)).on_hover_text("90° clockwise · R").clicked() {
                                action = Some(MenuAction::Rotate(true));
                            }
                            if menu_item(ui, RichText::new("Rotate left").color(theme::TEXT)).on_hover_text("90° counter-clockwise · Shift+R").clicked() {
                                action = Some(MenuAction::Rotate(false));
                            }
                        }
                        if matches!(target, Target::Link(_)) {
                            if menu_item(ui, RichText::new("Edit label").color(theme::TEXT)).on_hover_text("Or double-click the arrow · Enter").clicked() {
                                action = Some(MenuAction::EditText);
                            }
                            if menu_item(ui, RichText::new("Reverse direction").color(theme::TEXT)).clicked() {
                                action = Some(MenuAction::Reverse);
                            }
                        }
                        if menu_item(ui, RichText::new("🗑  Remove").color(theme::DANGER)).clicked() {
                            action = Some(MenuAction::Remove);
                        }
                    });
                });
            // Picking a color or rotating keeps the menu open, so either can be repeated.
            let close = area.response.clicked_elsewhere()
                || ui.input(|i| i.key_pressed(Key::Escape))
                || matches!(action, Some(MenuAction::EditText | MenuAction::Reverse | MenuAction::Remove | MenuAction::SaveLoop));
            // Don't close on the same right-click that opened it.
            if close && !menu_opened {
                self.menu = None;
            }
            // Applied after the menu has run, since its buttons are what pick the action.
            match (action, target) {
                (Some(MenuAction::Remove), Target::Item(id)) => self.remove(id),
                (Some(MenuAction::Remove), Target::Link(id)) => self.remove_link(id),
                (Some(MenuAction::EditText), Target::Item(id)) => {
                    self.select(id);
                    self.editing = Some((id, true));
                }
                (Some(MenuAction::EditText), Target::Link(id)) => {
                    self.selected.clear();
                    self.selected_link = Some(id);
                    self.editing = Some((id, true));
                }
                (Some(MenuAction::Color(color)), Target::Item(id)) => {
                    if let Some(Item { content: Content::Shape(shape), .. }) = self.items.iter_mut().find(|i| i.id == id) {
                        shape.color = color;
                    }
                }
                (Some(MenuAction::Loop(range)), Target::Item(id)) => {
                    if let Some(player) = self.items.iter().find(|i| i.id == id).and_then(Item::video) {
                        player.set_loop(range);
                    }
                    // Re-fill the handles from the applied range next frame.
                    self.loop_input = None;
                }
                (Some(MenuAction::Scrub(t)), Target::Item(id)) => {
                    if let Some(player) = self.items.iter().find(|i| i.id == id).and_then(Item::video) {
                        // Drop the old section while scrubbing, or playback would bounce back into
                        // it; the new one is set when the handle is released.
                        player.set_loop(None);
                        player.seek(t);
                    }
                }
                (Some(MenuAction::SaveLoop), Target::Item(id)) => self.save_loop(id),
                (Some(MenuAction::Rotate(clockwise)), Target::Item(id)) => self.rotate(id, clockwise),
                (Some(MenuAction::Reverse), Target::Link(id)) => {
                    if let Some(link) = self.links.iter_mut().find(|l| l.id == id) {
                        std::mem::swap(&mut link.from, &mut link.to);
                        self.board_geom_ver = self.board_geom_ver.wrapping_add(1);
                    }
                }
                _ => {}
            }
        } else {
            // Reopening the menu starts from the applied range, not text left over from before.
            self.loop_input = None;
        }

        if self.items.is_empty() && self.pending == 0 && !files_hovered {
            draw_empty_state(&painter, canvas.center());
        }

        // Highlight while files are hovered over the window.
        if files_hovered {
            let area = canvas.shrink(10.0);
            painter.rect_filled(area, 14.0, theme::ACCENT.gamma_multiply(0.06));
            painter.rect_stroke(area, 14.0, Stroke::new(2.0, theme::ACCENT.gamma_multiply(0.8)), StrokeKind::Inside);
            pill(&painter, canvas.center(), Align2::CENTER_CENTER, "Drop to add to the board", 15.0, theme::ACCENT, theme::ON_ACCENT);
        }

        // Files dropped onto the window land where the cursor is (or the center).
        if !dropped.is_empty() {
            let at = hover_pos.unwrap_or(canvas.center());
            let board_pos = ((at - canvas.center() - self.pan) / self.zoom).to_pos2();
            self.load(ui.ctx(), dropped, board_pos);
        }

        // Zoom level + board coordinates of the view center, bottom-right; click to re-center on the origin.
        // Placed after the items so it's on top of them, both for painting and for clicks.
        let center = self.view_center;
        // `+ 0.0` turns -0.0 into 0.0, so it never reads "-0".
        let coords_key = ((self.zoom * 100.0).round() as i32, center.x.round() as i32, center.y.round() as i32);
        if self.coords_cache.0 != coords_key {
            self.coords_cache.0 = coords_key;
            self.coords_cache.1 = format!("{:.0}%   x {:.0}   y {:.0}", self.zoom * 100.0, center.x.round() + 0.0, center.y.round() + 0.0);
        }
        let margin = 14.0;
        let size = Vec2::new(200.0, 26.0);
        let coords_rect = Rect::from_min_size(canvas.max - size - Vec2::splat(margin), size);
        let pill_radius = size.y / 2.0;
        painter.add(egui::Shadow { offset: [0, 3], blur: 12, spread: 0, color: Color32::from_black_alpha(110) }.as_shape(coords_rect, pill_radius));
        let coords_button = egui::Button::new(RichText::new(self.coords_cache.1.as_str()).monospace().size(12.0).color(theme::TEXT_DIM))
            .fill(theme::SURFACE)
            .stroke(Stroke::new(1.0, theme::BORDER))
            .corner_radius(pill_radius);
        let coords = ui
            .put(coords_rect, coords_button)
            .on_hover_text("Zoom · view center (board coordinates) · click to go back to 0, 0");
        if coords.clicked() {
            self.pan = Vec2::ZERO;
        }

        // Board keys are ignored while a text field (e.g. a shape label) has focus.
        // Keys belong to the dialog while one is open, even when it has no text field.
        let wants_keyboard = ui.ctx().egui_wants_keyboard_input() || self.dialog.is_some();
        if !wants_keyboard {
            let (space, edit_key, rotate_key, delete_key) = ui.input(|i| {
                (
                    i.key_pressed(Key::Space),
                    i.key_pressed(Key::Enter) || i.key_pressed(Key::F2),
                    i.key_pressed(Key::R) && !i.modifiers.command && !i.modifiers.alt,
                    i.key_pressed(Key::Delete) || i.key_pressed(Key::Backspace),
                )
            });
            let sole_selected = (self.selected.len() == 1).then(|| *self.selected.iter().next().unwrap());
            // Space plays / pauses the selected video (only when exactly one item is selected).
            if space
                && let Some(id) = sole_selected
                && let Some(player) = self.items.iter().find(|i| i.id == id).and_then(Item::video)
            {
                player.set_paused(!player.is_paused());
            }
            // Enter / F2 starts typing into the selected shape or arrow label.
            if edit_key {
                if let Some(id) = sole_selected
                    && let Some(item) = self.items.iter().find(|i| i.id == id)
                    && item.shape_kind().is_some()
                {
                    self.editing = Some((item.id, true));
                } else if self.selected.is_empty()
                    && let Some(id) = self.selected_link
                {
                    self.editing = Some((id, true));
                }
            }
            // R turns the selected items clockwise, Shift+R counter-clockwise, each around its center.
            if rotate_key && !self.selected.is_empty() {
                let clockwise = !shift;
                let step = if clockwise { 1 } else { 3 };
                for item in &mut self.items {
                    if self.selected.contains(&item.id) {
                        item.turns = (item.turns + step) % 4;
                        let center = item.pos + item.size * 0.5;
                        item.size = item.size.yx();
                        item.pos = center - item.size * 0.5;
                    }
                }
                self.board_geom_ver = self.board_geom_ver.wrapping_add(1);
            }
            // Delete / Backspace removes the selected items or arrow.
            if delete_key {
                self.remove_selected();
            }
        }
    }
}

impl eframe::App for Board {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.receive(ui.ctx());

        self.shortcuts(ui.ctx());
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| self.board(ui));
        if self.middle_panning {
            // Set after the board so it wins over the items' resize cursors.
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
        }
        self.toolbar_overlay(ui);
        self.dialogs(ui.ctx());
        self.errors.extend(clip::take_errors());
        clip_status(ui.ctx());
        compression_screen(ui.ctx());
    }

    /// Takes middle-button presses out of egui's input, so the board pans instead of a widget
    /// under the pointer grabbing the drag.
    fn raw_input_hook(&mut self, _ctx: &egui::Context, raw_input: &mut egui::RawInput) {
        raw_input.events.retain(|event| match *event {
            egui::Event::PointerButton { button: egui::PointerButton::Middle, pressed, .. } => {
                self.middle_press = pressed;
                if !pressed {
                    self.middle_panning = false;
                }
                false
            }
            _ => true,
        });
    }

    fn on_exit(&mut self) {
        proxy::shutdown();
        clip::shutdown();
    }
}

/// A pill at the bottom of the window for each loop being saved, with its progress, and for a few
/// seconds after it's saved.
fn clip_status(ctx: &egui::Context) {
    let exports = clip::exports();
    if exports.is_empty() {
        return;
    }
    // Nothing signals progress, so poll it.
    ctx.request_repaint_after(std::time::Duration::from_millis(100));
    egui::Area::new(egui::Id::unique("clip-status"))
        .order(egui::Order::Foreground)
        .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -16.0))
        .interactable(false)
        .show(ctx, |ui| {
            for export in exports {
                egui::Frame::popup(ui.style()).inner_margin(Margin::symmetric(12, 8)).corner_radius(8).show(ui, |ui| {
                    ui.set_width(280.0);
                    let title = match export.finished {
                        Some(_) => "Saved".to_owned(),
                        None => format!("Saving loop · {:.0}%", export.fraction * 100.0),
                    };
                    ui.label(RichText::new(title).strong().color(theme::TEXT));
                    ui.add(egui::Label::new(RichText::new(&export.name).size(12.0).color(theme::TEXT_DIM)).truncate());
                    if export.finished.is_none() {
                        ui.add(egui::ProgressBar::new(export.fraction).desired_height(6.0));
                    }
                });
                ui.add_space(6.0);
            }
        });
}

/// While compressed copies are being made, a screen over the whole window with the progress.
/// Every video is paused meanwhile, and the board can't be used. It can't be dismissed: it goes
/// away when the queue is done.
fn compression_screen(ctx: &egui::Context) {
    let Some(progress) = proxy::progress() else { return };
    // Nothing signals progress, so poll it.
    ctx.request_repaint_after(std::time::Duration::from_millis(100));
    egui::Modal::new(egui::Id::unique("compression_screen"))
        .backdrop_color(Color32::from_black_alpha(190))
        .frame(egui::Frame::popup(&ctx.global_style()).inner_margin(Margin::same(18)).corner_radius(10))
        .show(ctx, |ui| {
            ui.set_width(400.0);
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(RichText::new("Compressing videos").size(17.0).strong().color(theme::TEXT));
            });
            ui.add_space(8.0);
            let step = (progress.done + 1).min(progress.total);
            ui.label(RichText::new(format!("Video {step} of {}", progress.total)).color(theme::TEXT));
            let name = progress.current.as_deref().unwrap_or("Waiting for the next video");
            ui.add(egui::Label::new(RichText::new(name).size(12.0).color(theme::TEXT_DIM)).truncate());
            ui.add_space(8.0);
            let bar = match progress.fraction {
                Some(f) => egui::ProgressBar::new(f).show_percentage(),
                None => egui::ProgressBar::new(0.0).animate(true),
            };
            ui.add(bar);
            ui.add_space(8.0);
            ui.label(RichText::new("Videos are paused until every copy is made.").size(12.0).color(theme::TEXT_DIM));
        });
}

/// New (pos, size) for an item being resized by `delta` from where the drag started. The edge/
/// corner opposite the grabbed one stays put. With `keep_aspect` (media, or Shift on shapes) the
/// aspect ratio is kept; otherwise each grabbed edge follows the pointer on its own.
fn resized(drag: &Drag, delta: Vec2, keep_aspect: bool) -> (Pos2, Vec2) {
    let Drag { grab, start_pos, start_size, .. } = *drag;
    if !keep_aspect {
        let (mut min, mut max) = (start_pos, start_pos + start_size);
        if grab.left {
            min.x = (min.x + delta.x).min(max.x - MIN_EDGE);
        }
        if grab.right {
            max.x = (max.x + delta.x).max(min.x + MIN_EDGE);
        }
        if grab.top {
            min.y = (min.y + delta.y).min(max.y - MIN_EDGE);
        }
        if grab.bottom {
            max.y = (max.y + delta.y).max(min.y + MIN_EDGE);
        }
        return (min, max - min);
    }
    let dx = if grab.right { delta.x } else if grab.left { -delta.x } else { 0.0 };
    let dy = if grab.bottom { delta.y } else if grab.top { -delta.y } else { 0.0 };
    let sx = (start_size.x + dx) / start_size.x;
    let sy = (start_size.y + dy) / start_size.y;
    // On a corner, follow whichever axis moved more; on an edge, follow that edge's axis.
    let horizontal = grab.left || grab.right;
    let vertical = grab.top || grab.bottom;
    let mut scale = match (horizontal, vertical) {
        (true, true) => if (sx - 1.0).abs() > (sy - 1.0).abs() { sx } else { sy },
        (true, false) => sx,
        _ => sy,
    };
    scale = scale.max(MIN_EDGE / start_size.min_elem());
    let size = start_size * scale;

    // Anchor: grabbed side moves, opposite side stays; untouched axis stays centered.
    let x = if grab.left {
        start_pos.x + start_size.x - size.x
    } else if grab.right {
        start_pos.x
    } else {
        start_pos.x + (start_size.x - size.x) / 2.0
    };
    let y = if grab.top {
        start_pos.y + start_size.y - size.y
    } else if grab.bottom {
        start_pos.y
    } else {
        start_pos.y + (start_size.y - size.y) / 2.0
    };
    (Pos2::new(x, y), size)
}


/// "just now", "5 min ago", "3 h ago", "2 days ago".
fn time_ago(now: SystemTime, then: SystemTime) -> String {
    let secs = now.duration_since(then).map(|d| d.as_secs()).unwrap_or(0);
    match secs {
        0..60 => "just now".into(),
        60..3600 => format!("{} min ago", secs / 60),
        3600..86400 => format!("{} h ago", secs / 3600),
        86400..172800 => "yesterday".into(),
        _ => format!("{} days ago", secs / 86400),
    }
}

/// App mark (two overlapping cards on an accent tile) followed by the name.
fn brand(ui: &mut egui::Ui) {
    let (tile, _) = ui.allocate_exact_size(Vec2::splat(22.0), Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(tile, 6.0, theme::ACCENT);
    let at = |x: f32, y: f32| tile.min + Vec2::new(x, y);
    painter.rect_filled(Rect::from_min_max(at(5.0, 5.0), at(13.0, 14.0)), 1.5, theme::ON_ACCENT.gamma_multiply(0.55));
    painter.rect(Rect::from_min_max(at(9.0, 9.0), at(17.0, 17.0)), 1.5, theme::ON_ACCENT, Stroke::new(1.5, theme::ACCENT), StrokeKind::Outside);
    ui.label(RichText::new("Kinetiqa").size(16.0).strong().color(theme::TEXT));
}

/// Accent-filled call-to-action button (hover/press brighten it like a normal button).
fn primary_button(ui: &mut egui::Ui, text: &str) -> egui::Response {
    ui.scope(|ui| {
        let w = &mut ui.visuals_mut().widgets;
        for (wv, fill) in [(&mut w.inactive, theme::ACCENT), (&mut w.hovered, theme::ACCENT_HOVER), (&mut w.active, theme::ACCENT_HOVER)] {
            wv.bg_fill = fill;
            wv.weak_bg_fill = fill;
            wv.bg_stroke = Stroke::NONE;
            wv.fg_stroke = Stroke::new(1.0, theme::ON_ACCENT);
        }
        ui.button(RichText::new(text).strong())
    })
    .inner
}

/// A row of the toolbar's Shapes menu: the shape's icon and name.
fn shape_entry(ui: &mut egui::Ui, kind: ShapeKind) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(168.0, 30.0), Sense::click());
    let response = response.on_hover_text(kind.hint());
    let painter = ui.painter();
    if response.hovered() {
        painter.rect_filled(rect, 6.0, theme::SURFACE_HOVER);
    }
    let icon = Rect::from_center_size(rect.left_center() + Vec2::new(22.0, 0.0), Vec2::new(30.0, 18.0));
    if kind == ShapeKind::Text {
        painter.text(icon.center(), Align2::CENTER_CENTER, "Aa", egui::FontId::proportional(14.0), theme::TEXT);
    } else {
        shapes::paint(painter, kind, icon, 0, kind.default_color(), 0.6);
    }
    painter.text(Pos2::new(icon.right() + 12.0, rect.center().y), Align2::LEFT_CENTER, kind.label(), egui::FontId::proportional(13.5), theme::TEXT);
    response
}

/// A full-width, frameless button for the right-click menu.
fn menu_item(ui: &mut egui::Ui, text: RichText) -> egui::Response {
    ui.add(egui::Button::new(text).frame_when_inactive(false).min_size(Vec2::new(ui.available_width(), 0.0)))
}

/// A round color button; `selected` gets a ring.
fn color_swatch(ui: &mut egui::Ui, color: Color32, selected: bool) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(18.0), Sense::click());
    let painter = ui.painter();
    painter.circle_filled(rect.center(), 6.5, color);
    if selected {
        painter.circle_stroke(rect.center(), 8.5, Stroke::new(1.5, theme::TEXT));
    } else if response.hovered() {
        painter.circle_stroke(rect.center(), 8.5, Stroke::new(1.0, Color32::from_white_alpha(90)));
    }
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// The round "→" handle beside an item that's dragged out to make an arrow.
fn draw_connect_handle(painter: &egui::Painter, center: Pos2, hovered: bool) {
    let fill = if hovered { theme::ACCENT } else { theme::SURFACE };
    let ink = if hovered { theme::ON_ACCENT } else { theme::ACCENT };
    painter.circle(center, CONNECT_HANDLE / 2.0 - 1.0, fill, Stroke::new(1.5, theme::ACCENT));
    let stroke = Stroke::new(1.6, ink);
    let (l, r) = (center - Vec2::new(4.0, 0.0), center + Vec2::new(4.0, 0.0));
    painter.line_segment([l, r], stroke);
    painter.line_segment([r, r + Vec2::new(-3.0, -3.0)], stroke);
    painter.line_segment([r, r + Vec2::new(-3.0, 3.0)], stroke);
}

/// Play/pause button and timeline in a pill along the bottom of a video item (`rect`, screen
/// space). Kept at a fixed on-screen size regardless of zoom so it stays usable. Returns whether
/// the pointer is on the controls (or they're being used).
fn video_controls(ui: &egui::Ui, painter: &egui::Painter, rect: Rect, player: &VideoPlayer, id: u64) -> bool {
    const HEIGHT: f32 = 30.0;
    const MARGIN: f32 = 8.0;
    let bar = Rect::from_min_max(
        Pos2::new(rect.left() + MARGIN, rect.bottom() - MARGIN - HEIGHT),
        rect.right_bottom() - Vec2::splat(MARGIN),
    );
    // Swallows presses/drags on the gaps between controls, so they don't move the item.
    let background = ui.interact(bar, egui::Id::unique(("video-bar", id)), Sense::click_and_drag());
    painter.rect_filled(bar, HEIGHT / 2.0, Color32::from_black_alpha(175));

    // Play / pause.
    let paused = player.is_paused();
    let button = Rect::from_center_size(Pos2::new(bar.left() + HEIGHT / 2.0 + 1.0, bar.center().y), Vec2::splat(HEIGHT - 6.0));
    let play = ui.interact(button, egui::Id::unique(("video-play", id)), Sense::click());
    let play = play.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(if paused { "Play (Space)" } else { "Pause (Space)" });
    if play.clicked() {
        player.set_paused(!paused);
    }
    if play.hovered() {
        painter.circle_filled(button.center(), button.width() / 2.0, Color32::from_white_alpha(28));
    }
    let icon_color = if play.hovered() { theme::TEXT } else { theme::TEXT.gamma_multiply(0.85) };
    draw_play_pause(painter, button.center(), 5.5, paused, icon_color);

    // Elapsed / total time, when there's room for it.
    let position = player.position();
    let duration = player.duration();
    let mut track_right = bar.right() - 14.0;
    if let Some(total) = duration
        && bar.width() > 220.0
    {
        let text = format!("{} / {}", format_time(position.min(total)), format_time(total));
        let galley = painter.layout_no_wrap(text, egui::FontId::monospace(10.5), theme::TEXT_DIM);
        let at = Pos2::new(bar.right() - 12.0 - galley.size().x, bar.center().y - galley.size().y / 2.0);
        track_right = at.x - 10.0;
        painter.galley(at, galley, theme::TEXT_DIM);
    }

    // Timeline: click or drag to seek. Without a known duration it can't map x to time.
    let mut active = background.hovered() || background.dragged() || play.hovered();
    if let Some(total) = duration {
        let track = Rect::from_min_max(Pos2::new(button.right() + 8.0, bar.center().y - 2.0), Pos2::new(track_right, bar.center().y + 2.0));
        if track.width() > 10.0 {
            let hit = track.expand2(Vec2::new(6.0, 8.0));
            let seek = ui.interact(hit, egui::Id::unique(("video-seek", id)), Sense::click_and_drag());
            let seek = seek.on_hover_cursor(egui::CursorIcon::PointingHand);
            let pressed = seek.is_pointer_button_down_on() && ui.input(|i| i.pointer.any_pressed() || i.pointer.delta().x != 0.0);
            if (pressed || seek.clicked())
                && let Some(pointer) = seek.interact_pointer_pos()
            {
                let t = ((pointer.x - track.left()) / track.width()).clamp(0.0, 1.0);
                player.seek(t as f64 * total);
            }
            let using = seek.hovered() || seek.dragged();
            active |= using;

            let fraction = (player.position() / total).clamp(0.0, 1.0) as f32;
            let head = Pos2::new(track.left() + track.width() * fraction, track.center().y);
            let track = if using { track.expand2(Vec2::new(0.0, 1.0)) } else { track };
            painter.rect_filled(track, track.height() / 2.0, Color32::from_white_alpha(55));
            // The loop section, if any: a brighter band with tick marks at its ends.
            if let Some((a, b)) = player.loop_range() {
                let x = |t: f64| track.left() + track.width() * (t / total).clamp(0.0, 1.0) as f32;
                let band = Rect::from_min_max(Pos2::new(x(a), track.min.y), Pos2::new(x(b), track.max.y));
                painter.rect_filled(band, 0.0, Color32::from_white_alpha(70));
                for edge in [band.left(), band.right()] {
                    painter.line_segment([Pos2::new(edge, track.min.y - 4.0), Pos2::new(edge, track.max.y + 4.0)], Stroke::new(1.5, theme::TEXT));
                }
            }
            painter.rect_filled(Rect::from_min_max(track.min, Pos2::new(head.x, track.max.y)), track.height() / 2.0, theme::ACCENT);
            if using {
                painter.circle(head, 6.0, theme::TEXT, Stroke::new(1.5, theme::ACCENT));
            }
        }
    }
    active
}

/// A video whose compressed copy couldn't be made: the last frame dimmed, with a crossed-out circle.
fn draw_broken(painter: &egui::Painter, rect: Rect, radius: f32) {
    painter.rect_filled(rect, radius, Color32::from_black_alpha(110));
    let center = rect.center();
    painter.circle_filled(center, 20.0, Color32::from_black_alpha(150));
    let stroke = Stroke::new(2.5, theme::TEXT);
    painter.circle_stroke(center, 10.0, stroke);
    let d = 10.0 * std::f32::consts::FRAC_1_SQRT_2;
    painter.line_segment([center + Vec2::new(-d, -d), center + Vec2::new(d, d)], stroke);
}

/// Round "paused" marker in the middle of a video item that isn't showing its controls.
fn draw_paused_badge(painter: &egui::Painter, center: Pos2) {
    painter.circle_filled(center, 20.0, Color32::from_black_alpha(150));
    draw_play_pause(painter, center, 8.0, true, theme::TEXT);
}

/// A play triangle (`play`) or pause bars centered on `center`, roughly `2 * size` tall.
fn draw_play_pause(painter: &egui::Painter, center: Pos2, size: f32, play: bool, color: Color32) {
    if play {
        // Nudged right so the triangle looks optically centered.
        let c = center + Vec2::new(size * 0.15, 0.0);
        let points = vec![c + Vec2::new(-size * 0.75, -size), c + Vec2::new(size, 0.0), c + Vec2::new(-size * 0.75, size)];
        painter.add(egui::Shape::convex_polygon(points, color, Stroke::NONE));
    } else {
        let bar = Vec2::new(size * 0.55, size * 2.0);
        for dx in [-size * 0.5, size * 0.5] {
            painter.rect_filled(Rect::from_center_size(center + Vec2::new(dx, 0.0), bar), 1.0, color);
        }
    }
}

/// The video menu's loop section: a line over the video's length with draggable start and end
/// handles (pressing the line moves the nearest one there). `marks` holds the handles while they're
/// dragged. Returns the range to apply on release (`Some(None)` = whole video) and, while
/// dragging, the time to preview.
fn loop_section(ui: &mut egui::Ui, marks: &mut (f64, f64), current: Option<(f64, f64)>, duration: Option<f64>) -> (Option<Option<(f64, f64)>>, Option<f64>) {
    const RADIUS: f32 = 6.0;
    ui.label(RichText::new("LOOP SECTION").size(10.5).color(theme::TEXT_DIM));
    let Some(total) = duration.filter(|d| d.is_finite() && *d > MIN_LOOP) else {
        ui.label(RichText::new("Unknown video length").size(11.0).color(theme::TEXT_DIM));
        return (None, None);
    };
    let (mut picked, mut scrub) = (None, None);
    let (rect, response) = ui.allocate_exact_size(Vec2::new(ui.available_width().max(200.0), 24.0), Sense::click_and_drag());
    let track = Rect::from_min_max(Pos2::new(rect.left() + RADIUS, rect.center().y - 2.0), Pos2::new(rect.right() - RADIUS, rect.center().y + 2.0));
    let x_of = |t: f64| track.left() + track.width() * (t / total).clamp(0.0, 1.0) as f32;
    let t_of = |x: f32| ((x - track.left()) / track.width()).clamp(0.0, 1.0) as f64 * total;
    let response = response.on_hover_cursor(egui::CursorIcon::ResizeHorizontal);

    // Which handle the current press is moving (true = end), picked when the press starts.
    let grab_id = response.id.with("grab");
    let mut grabbed = None;
    if response.is_pointer_button_down_on()
        && let Some(pointer) = response.interact_pointer_pos()
    {
        let end = ui.data(|d| d.get_temp::<bool>(grab_id)).unwrap_or_else(|| {
            let (da, db) = ((pointer.x - x_of(marks.0)).abs(), (pointer.x - x_of(marks.1)).abs());
            // Overlapping handles: go by which side of them the pointer is on.
            if (da - db).abs() < 0.5 { pointer.x > x_of(marks.1) } else { db < da }
        });
        ui.data_mut(|d| d.insert_temp(grab_id, end));
        grabbed = Some(end);
        let t = t_of(pointer.x);
        let (old, new) = if end {
            (marks.1, t.max(marks.0 + MIN_LOOP).min(total))
        } else {
            (marks.0, t.min(marks.1 - MIN_LOOP).max(0.0))
        };
        if new != old {
            if end { marks.1 = new } else { marks.0 = new }
            scrub = Some(new);
        }
    } else {
        ui.data_mut(|d| d.remove::<bool>(grab_id));
    }
    if response.drag_stopped() || response.clicked() {
        let whole = marks.0 <= 0.0 && marks.1 >= total;
        picked = Some(if whole { None } else { Some(*marks) });
    }

    let painter = ui.painter();
    let (xa, xb) = (x_of(marks.0), x_of(marks.1));
    painter.rect_filled(track, 2.0, Color32::from_white_alpha(40));
    painter.rect_filled(Rect::from_min_max(Pos2::new(xa, track.min.y), Pos2::new(xb, track.max.y)), 2.0, theme::ACCENT);
    let pointer = response.hover_pos();
    for (x, end) in [(xa, false), (xb, true)] {
        let near = grabbed == Some(end) || (grabbed.is_none() && pointer.is_some_and(|p| (p.x - x).abs() <= RADIUS + 2.0));
        let r = if near { RADIUS + 1.5 } else { RADIUS };
        painter.circle(Pos2::new(x, track.center().y), r, theme::TEXT, Stroke::new(1.5, theme::ACCENT));
    }

    ui.horizontal(|ui| {
        let mono = |t: f64| RichText::new(format_mark(t)).monospace().size(11.5).color(theme::TEXT);
        ui.label(mono(marks.0));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(mono(marks.1));
        });
    });
    if ui.add_enabled(current.is_some(), egui::Button::new("Clear")).on_hover_text("Loop the whole video").clicked() {
        picked = Some(None);
    }
    (picked, scrub)
}

/// A loop handle's time: like `format_time`, keeping tenths when there are any.
/// `412 MB`-style size.
fn format_bytes(bytes: u64) -> String {
    let mb = bytes as f64 / (1 << 20) as f64;
    if mb >= 1024.0 { format!("{:.1} GB", mb / 1024.0) } else { format!("{mb:.0} MB") }
}

fn format_mark(secs: f64) -> String {
    let tenths = (secs * 10.0).round() as u64 % 10;
    if tenths == 0 { format_time(secs.round()) } else { format!("{}.{tenths}", format_time(secs.floor())) }
}

/// `m:ss`, or `h:mm:ss` from an hour up.
fn format_time(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    let (h, m, s) = (s / 3600, s / 60 % 60, s % 60);
    if h > 0 { format!("{h}:{m:02}:{s:02}") } else { format!("{m}:{s:02}") }
}

/// Rounded label with a solid background, positioned by `align` relative to `anchor`.
fn pill(painter: &egui::Painter, anchor: Pos2, align: Align2, text: &str, font_size: f32, fill: Color32, color: Color32) -> Rect {
    let galley = painter.layout_no_wrap(text.to_owned(), egui::FontId::proportional(font_size), color);
    let padding = Vec2::new(font_size * 0.8, font_size * 0.4);
    let rect = align.anchor_size(anchor, galley.size() + padding * 2.0);
    painter.rect_filled(rect, rect.height() / 2.0, fill);
    painter.galley(rect.min + padding, galley, color);
    rect
}

/// Empty-board hint: an accent "+" badge with a title and a short how-to.
fn draw_empty_state(painter: &egui::Painter, center: Pos2) {
    let icon = center - Vec2::new(0.0, 46.0);
    painter.circle_filled(icon, 32.0, theme::ACCENT.gamma_multiply(0.12));
    painter.circle_stroke(icon, 32.0, Stroke::new(1.5, theme::ACCENT.gamma_multiply(0.55)));
    let plus = Stroke::new(2.5, theme::ACCENT);
    painter.line_segment([icon - Vec2::new(11.0, 0.0), icon + Vec2::new(11.0, 0.0)], plus);
    painter.line_segment([icon - Vec2::new(0.0, 11.0), icon + Vec2::new(0.0, 11.0)], plus);
    painter.text(center + Vec2::new(0.0, 8.0), Align2::CENTER_CENTER, "Start your board", egui::FontId::proportional(22.0), theme::TEXT);
    painter.text(
        center + Vec2::new(0.0, 36.0),
        Align2::CENTER_CENTER,
        "Drop images, GIFs or videos anywhere, or use “Add media” and “Shapes”",
        egui::FontId::proportional(14.0),
        theme::TEXT_DIM,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn make_populated_board(ctx: &egui::Context, n_shapes: usize, n_links: usize, n_stills: usize) -> Board {
        let mut board = Board::default();
        board.settings.always_show_toolbar = true;
        let tex = ctx.load_texture("bench-still", egui::ColorImage::filled([64, 64], Color32::GRAY), egui::TextureOptions::LINEAR);
        for i in 0..n_shapes {
            let kind = ShapeKind::ALL[i % ShapeKind::ALL.len()];
            let id = board.new_id();
            let col = (i % 10) as f32;
            let row = (i / 10) as f32;
            let mut shape = shapes::Shape::new(kind);
            shape.text = format!("Step #{i}: Process data & validate output");
            board.items.push(Item {
                id,
                content: Content::Shape(shape),
                pos: Pos2::new(-800.0 + col * 190.0, -450.0 + row * 130.0),
                size: kind.default_size(),
                turns: (i % 4) as u8,
            });
        }
        for i in 0..n_stills {
            let id = board.new_id();
            let col = (i % 10) as f32;
            let row = (i / 10) as f32;
            board.items.push(Item {
                id,
                content: Content::Media { media: Media::Still(tex.clone()), path: PathBuf::from("test.png"), shadow_cache: shapes::ShadowCache::default() },
                pos: Pos2::new(-800.0 + col * 190.0, 350.0 + row * 150.0),
                size: Vec2::new(160.0, 110.0),
                turns: 0,
            });
        }
        for i in 0..n_links.min(n_shapes.saturating_sub(1)) {
            let from = board.items[i].id;
            let to = board.items[i + 1].id;
            board.connect(from, to, format!("edge {i}"));
        }
        board
    }

    fn run_frames(ctx: &egui::Context, board: &mut Board, frames: usize, pan_step: Vec2) -> (f64, f64, usize, usize) {
        let mut raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1920.0, 1080.0))),
            ..Default::default()
        };
        for f in 0..2 {
            raw.time = Some(f as f64 / 60.0);
            let mut out = ctx.run_ui(raw.clone(), |ui| {
                egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| board.board(ui));
                board.toolbar_overlay(ui);
            });
            out.textures_delta.clear();
            let _ = ctx.tessellate(out.shapes, out.pixels_per_point);
        }
        let mut total_verts = 0usize;
        let mut total_tris = 0usize;
        let mut ui_ns = 0u128;
        let mut tess_ns = 0u128;
        for f in 0..frames {
            board.pan += pan_step;
            raw.time = Some((f + 2) as f64 / 60.0);
            let t0 = Instant::now();
            let mut out = ctx.run_ui(raw.clone(), |ui| {
                egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| board.board(ui));
                board.toolbar_overlay(ui);
            });
            out.textures_delta.clear();
            let t1 = Instant::now();
            let clipped = ctx.tessellate(out.shapes, out.pixels_per_point);
            let t2 = Instant::now();
            ui_ns += (t1 - t0).as_nanos();
            tess_ns += (t2 - t1).as_nanos();
            if f == 0 {
                for p in &clipped {
                    if let egui::epaint::Primitive::Mesh(m) = &p.primitive {
                        total_verts += m.vertices.len();
                        total_tris += m.indices.len() / 3;
                    }
                }
            }
        }
        (ui_ns as f64 / 1e3 / frames as f64, tess_ns as f64 / 1e3 / frames as f64, total_verts, total_tris)
    }

    #[test]
    fn test_frame_pool_recycling() {
        let pool = yuv::FramePool::new([64, 64]);
        let expected_bytes = yuv::Frame::bytes([64, 64]);
        assert_eq!(expected_bytes, 64 * 64 * 3 / 2);

        let buf1 = pool.acquire();
        let ptr1 = buf1.as_ptr();
        assert_eq!(buf1.len(), expected_bytes);
        let frame1 = pool.wrap([64, 64], buf1, yuv::PixelFormat::Nv12, yuv::Color::default());
        drop(frame1);

        // Next acquire must reuse the exact same allocation.
        let buf2 = pool.acquire();
        assert_eq!(buf2.as_ptr(), ptr1);
        assert_eq!(buf2.len(), expected_bytes);
    }

    #[test]
    fn test_image_conversion_and_downscale() {
        // 1. Small RGB8 (unscaled)
        let img = media::test_rgb8_to_color_image(vec![10, 20, 30, 40, 50, 60], 2, 1);
        assert_eq!(img.size, [2, 1]);
        assert_eq!(img.pixels[0], Color32::from_rgb(10, 20, 30));
        assert_eq!(img.pixels[1], Color32::from_rgb(40, 50, 60));

        // 2. Large RGB8 bilinear downscale (3840x2160 solid color -> 2048x1152)
        let mut solid = Vec::with_capacity(3840 * 2160 * 3);
        for _ in 0..(3840 * 2160) {
            solid.extend_from_slice(&[120, 180, 240]);
        }
        let down = media::test_rgb8_to_color_image(solid, 3840, 2160);
        assert_eq!(down.size, [2048, 1152]);
        assert_eq!(down.pixels[0], Color32::from_rgb(120, 180, 240));
        assert_eq!(*down.pixels.last().unwrap(), Color32::from_rgb(120, 180, 240));

        // 3. Very large RGBA8 box-area downscale (4200x400 -> 2048x195) with alpha
        let mut rgba = Vec::with_capacity(4200 * 400 * 4);
        for _ in 0..(4200 * 400) {
            rgba.extend_from_slice(&[200, 100, 50, 255]);
        }
        let down_rgba = media::test_rgba8_to_color_image(rgba, 4200, 400);
        assert_eq!(down_rgba.size[0], 2048);
        assert_eq!(down_rgba.pixels[0], Color32::from_rgba_premultiplied(200, 100, 50, 255));

        // 4. Unscaled RGBA8 transparent + opaque
        let img_a = media::test_rgba8_to_color_image(vec![255, 0, 0, 255, 10, 20, 30, 0], 2, 1);
        assert_eq!(img_a.pixels[0], Color32::from_rgb(255, 0, 0));
        assert_eq!(img_a.pixels[1], Color32::TRANSPARENT);
    }

    #[test]
    fn test_board_selection_rotation_and_removal() {
        let mut board = Board::default();
        board.add_shape(ShapeKind::Process, Pos2::new(0.0, 0.0));
        board.add_shape(ShapeKind::Decision, Pos2::new(200.0, 0.0));
        board.add_shape(ShapeKind::Database, Pos2::new(400.0, 0.0));
        let ids: Vec<u64> = board.items.iter().map(|i| i.id).collect();
        board.connect(ids[0], ids[1], "a".into());
        board.connect(ids[1], ids[2], "b".into());
        assert_eq!(board.links.len(), 2);

        let orig_size = board.items[0].size;
        board.rotate(ids[0], true);
        assert_eq!(board.items[0].turns, 1);
        assert_eq!(board.items[0].size, orig_size.yx());

        // Multi-select removal removes items and all attached links in one pass.
        board.selected.clear();
        board.selected.insert(ids[0]);
        board.selected.insert(ids[2]);
        board.remove_selected();
        assert_eq!(board.items.len(), 1);
        assert_eq!(board.items[0].id, ids[1]);
        assert!(board.links.is_empty());
    }

    #[test]
    fn test_grid_wrapped_origin_matches_direct() {
        for zoom in [0.1f32, 0.26, 1.0, 3.5] {
            let mut board_spacing = 28.0f32;
            while board_spacing * zoom < 7.0 {
                board_spacing *= 4.0;
            }
            let spacing = board_spacing * zoom;
            let period = spacing * 4.0;
            for origin_x in [-123_456.7f32, -13.2, 0.0, 57.8, 98_765.4] {
                let wrapped = origin_x.rem_euclid(period);
                // Distance between origin_x and wrapped must be an integer multiple of 4 * spacing.
                let k = (origin_x - wrapped) / period;
                assert!((k - k.round()).abs() < 1e-3, "zoom={zoom}, origin_x={origin_x}, k={k}");
            }
        }
    }

    #[test]
    fn bench_performance() {
        let ctx = egui::Context::default();
        theme::apply(&ctx);
        grid::set_gpu_ready_for_test(true);

        let mut board = make_populated_board(&ctx, 60, 60, 20);
        let (ui_us, tess_us, verts, tris) = run_frames(&ctx, &mut board, 60, Vec2::new(1.5, 0.5));
        println!("[BENCH] board_pan_zoom_1.0: total={:.1} us (ui={ui_us:.1}, tess={tess_us:.1}) | {verts} verts, {tris} tris", ui_us + tess_us);

        let mut board = make_populated_board(&ctx, 60, 60, 20);
        let (ui_us, tess_us, verts, tris) = run_frames(&ctx, &mut board, 60, Vec2::ZERO);
        println!("[BENCH] board_idle_video_repaint_zoom_1.0: total={:.1} us (ui={ui_us:.1}, tess={tess_us:.1}) | {verts} verts, {tris} tris", ui_us + tess_us);

        let mut board = make_populated_board(&ctx, 60, 60, 20);
        board.zoom = 0.26;
        let (ui_us, tess_us, verts, tris) = run_frames(&ctx, &mut board, 20, Vec2::new(1.0, 0.0));
        println!("[BENCH] board_zoom_0.26: total={:.1} us (ui={ui_us:.1}, tess={tess_us:.1}) | {verts} verts, {tris} tris", ui_us + tess_us);

        let mut board = Board::default();
        let (ui1, tess1, v1, t1) = run_frames(&ctx, &mut board, 60, Vec2::new(1.0, 0.0));
        println!("[BENCH] empty_board_zoom_1.0 (gpu grid): total={:.1} us (ui={ui1:.1}, tess={tess1:.1}) | {v1} verts, {t1} tris", ui1 + tess1);
        board.zoom = 0.26;
        let (ui2, tess2, v2, t2) = run_frames(&ctx, &mut board, 20, Vec2::new(1.0, 0.0));
        println!("[BENCH] empty_board_zoom_0.26 (gpu grid): total={:.1} us (ui={ui2:.1}, tess={tess2:.1}) | {v2} verts, {t2} tris", ui2 + tess2);

        // Pooled video frame acquire+wrap (300 frames @ 1080p = 3.11 MB)
        let pool = yuv::FramePool::new([1920, 1080]);
        let t0 = Instant::now();
        for _ in 0..300 {
            let buf = pool.acquire();
            let f = pool.wrap([1920, 1080], buf, yuv::PixelFormat::Nv12, yuv::Color::default());
            std::hint::black_box(&f);
        }
        let alloc_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("[BENCH] video_frame_pooled (300 x 1080p): {alloc_ms:.2} ms ({:.4} ms/frame)", alloc_ms / 300.0);

        // Synthetic 4K RGB8 bilinear downscale benchmark
        let raw4k = vec![128u8; 3840 * 2160 * 3];
        let t0 = Instant::now();
        let img = media::test_rgb8_to_color_image(raw4k, 3840, 2160);
        let downscale_ms = t0.elapsed().as_secs_f64() * 1e3;
        std::hint::black_box(&img);
        println!("[BENCH] rgb8_downscale_4k_to_2k: {downscale_ms:.2} ms");
    }
}
