//! Loading and playing board media: still images, animated GIFs and (via ffmpeg) videos.

use std::collections::VecDeque;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, ColorImage, TextureHandle, TextureId, TextureOptions};
use image::{AnimationDecoder, DynamicImage};

use crate::{proxy, yuv};

/// Largest edge (in pixels) a texture is kept at; bigger images are downscaled on load.
const MAX_TEXTURE_EDGE: u32 = 2048;
/// GIF frame delays at or below this (seconds) are replaced by `DEFAULT_GIF_DELAY`, like
/// browsers do — many GIFs declare 0–10 ms and expect to play at ~10 fps.
const MIN_GIF_DELAY: f64 = 0.011;
const DEFAULT_GIF_DELAY: f64 = 0.1;
/// Highest frame rate videos are decoded at. Videos play at their own rate up to this; faster
/// sources are thinned by ffmpeg's `fps` filter. Never forced *up* to it: duplicating frames of a
/// 30 fps source doubles the decoding, piping and uploading for no visible gain, and on a busy
/// machine ffmpeg then can't keep up with real time.
const MAX_VIDEO_FPS: f64 = 60.0;
/// Used when ffprobe reports no usable frame rate.
const FALLBACK_VIDEO_FPS: f64 = 30.0;
/// If playback falls further behind than this (seconds), e.g. after a slow seek or a system stall,
/// the clock is re-anchored. Smaller lags are caught up by skipping frames, so a decoder that is
/// briefly too slow drops frames instead of playing in slow motion.
const MAX_VIDEO_LAG: f64 = 1.0;
/// Frames each video decodes ahead of playback. Smooths out ffmpeg's uneven per-frame cost
/// (keyframes, B-frames) at ~3.1 MB per 1920×1080 frame.
const VIDEO_QUEUE: usize = 4;
/// Within this many seconds of the end of the video (or loop range), the ffmpeg for the next
/// loop is started ahead of time, so its startup and seek are done by the time it's needed.
const PRESPAWN_SECS: f64 = 2.0;
/// Loop ranges whose frames fit in this many bytes are decoded once and then replayed from
/// memory, so looping a short section costs no decoding at all (~85 frames at 1920×1080).
const LOOP_CACHE_BYTES: usize = 256 << 20;

/// How videos are opened, from the settings.
#[derive(Clone, Copy)]
pub struct VideoOptions {
    /// Largest edge (in pixels) videos are decoded at; bigger ones get a compressed copy.
    pub max_edge: u32,
}

/// Extensions decoded with the `image` crate (each needs its feature enabled in Cargo.toml).
pub const IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "gif", "webp", "bmp"];
/// Extensions handed to ffmpeg.
pub const VIDEO_EXTENSIONS: &[&str] = &[
    "mp4", "m4v", "mov", "webm", "mkv", "avi", // common containers
    "mpg", "mpeg", "mpe", "m1v", "m2v", "mpv", "vob", "ts", "m2ts", "mts", // MPEG-1/2 program/elementary/transport streams
];

/// Media decoded on a loader thread, turned into a [`Media`] (GPU textures) on the UI thread.
pub enum Loaded {
    Still(ColorImage),
    /// Frames with their display duration in seconds.
    Animated(Vec<(Arc<ColorImage>, f64)>),
    Video { first: Arc<yuv::Frame>, player: VideoPlayer },
}

impl Loaded {
    pub fn size(&self) -> [usize; 2] {
        match self {
            Self::Still(image) => image.size,
            Self::Video { first, .. } => first.size,
            Self::Animated(frames) => frames[0].0.size,
        }
    }

    pub fn upload(self, ctx: &egui::Context, name: &str) -> Media {
        match self {
            Self::Still(image) => Media::Still(ctx.load_texture(format!("{name}#0"), image, TextureOptions::LINEAR)),
            Self::Animated(raw_frames) => {
                // Upload only frame 0 into a single streaming texture instead of allocating N GPU
                // textures up front; subsequent frames swap into the same texture on advance.
                let mut frames = Vec::with_capacity(raw_frames.len());
                let mut ends = Vec::with_capacity(raw_frames.len());
                let mut total = 0.0;
                for (image, delay) in raw_frames {
                    total += delay;
                    frames.push(image);
                    ends.push(total);
                }
                let texture = ctx.load_texture(format!("{name}#gif"), Arc::clone(&frames[0]), TextureOptions::LINEAR);
                Media::Animated { texture, frames, ends, total, shown: 0 }
            }
            Self::Video { first, player } => Media::Video { id: NEXT_VIDEO_ID.fetch_add(1, Ordering::Relaxed), frame: first, player },
        }
    }
}

pub enum Media {
    Still(TextureHandle),
    /// Streaming animated GIF: one GPU texture updated in-place as frames advance, with prefix-sum
    /// end times for O(log N) lookup.
    Animated { texture: TextureHandle, frames: Vec<Arc<ColorImage>>, ends: Vec<f64>, total: f64, shown: usize },
    /// The frame on screen, drawn by [`yuv`] under `id`.
    Video { id: u64, frame: Arc<yuv::Frame>, player: VideoPlayer },
}

impl Media {
    /// Short label for the board's media-type badge; stills don't get one.
    pub fn badge(&self) -> Option<&'static str> {
        match self {
            Self::Still(_) => None,
            Self::Animated { .. } => Some("GIF"),
            Self::Video { player, .. } if player.is_failed() => Some("▶ VIDEO · couldn't compress"),
            Self::Video { player, .. } if player.is_optimizing() || player.is_waiting() => Some("▶ VIDEO · optimizing"),
            Self::Video { .. } => Some("▶ VIDEO"),
        }
    }

    pub fn video(&self) -> Option<&VideoPlayer> {
        match self {
            Self::Video { player, .. } => Some(player),
            _ => None,
        }
    }

    /// Take the newest video frame or advance the animated GIF texture for time `now`. Only called
    /// for visible items, so off-screen media costs no texture uploads.
    pub fn update(&mut self, now: f64) {
        match self {
            Self::Still(_) => {}
            Self::Video { frame, player, .. } => {
                if let Some(latest) = player.take_latest() {
                    *frame = latest;
                }
            }
            Self::Animated { texture, frames, ends, total, shown } => {
                if *total > 0.0 && !frames.is_empty() {
                    let t = now.rem_euclid(*total);
                    let idx = ends.partition_point(|&e| e <= t).min(frames.len() - 1);
                    if idx != *shown {
                        texture.set(Arc::clone(&frames[idx]), TextureOptions::LINEAR);
                        *shown = idx;
                    }
                }
            }
        }
    }

    /// For a video, the shape drawing its current frame in `rect`, turned `turns` quarter turns
    /// clockwise. `pass` is egui's `cumulative_pass_nr`.
    pub fn video_shape(&self, rect: egui::Rect, radius: f32, turns: u8, pass: u64) -> Option<egui::Shape> {
        match self {
            Self::Video { id, frame, .. } => Some(yuv::shape(*id, Arc::clone(frame), rect, radius, turns, pass)),
            _ => None,
        }
    }

    /// Texture to draw at time `now` (seconds), and how long until it changes, so the caller
    /// can schedule a repaint. `None` for videos, which draw with [`Self::video_shape`].
    pub fn current(&self, now: f64) -> Option<(TextureId, Option<f64>)> {
        Some(match self {
            Self::Video { .. } => return None,
            Self::Still(texture) => (texture.id(), None),
            Self::Animated { texture, ends, total, .. } => {
                if *total <= 0.0 || ends.is_empty() {
                    return Some((texture.id(), None));
                }
                let t = now.rem_euclid(*total);
                let idx = ends.partition_point(|&e| e <= t).min(ends.len() - 1);
                (texture.id(), Some((ends[idx] - t).max(0.0)))
            }
        })
    }
}

static NEXT_VIDEO_ID: AtomicU64 = AtomicU64::new(0);

/// Bounded worker pool for background media decoding so opening a large board doesn't spawn dozens
/// of competing threads or exceed GPU NVDEC session limits.
pub struct LoaderPool {
    queue: Arc<(Mutex<VecDeque<Box<dyn FnOnce() + Send>>>, Condvar)>,
}

impl LoaderPool {
    pub fn global() -> &'static Self {
        static POOL: OnceLock<LoaderPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let queue: Arc<(Mutex<VecDeque<Box<dyn FnOnce() + Send>>>, Condvar)> =
                Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
            let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(2, 6);
            for _ in 0..workers {
                let q = Arc::clone(&queue);
                std::thread::spawn(move || {
                    let (lock, wake) = &*q;
                    loop {
                        let job = {
                            let mut pending = lock.lock().unwrap();
                            while pending.is_empty() {
                                pending = wake.wait(pending).unwrap();
                            }
                            pending.pop_front()
                        };
                        if let Some(job) = job {
                            job();
                        }
                    }
                });
            }
            LoaderPool { queue }
        })
    }

    pub fn submit(&self, job: impl FnOnce() + Send + 'static) {
        let (lock, wake) = &*self.queue;
        lock.lock().unwrap().push_back(Box::new(job));
        wake.notify_one();
    }
}

/// Lock-free snapshots of frequently read player state so the UI thread never blocks on the
/// player's mutex while painting status badges, controls, or checking for new frames.
struct PlayerAtomics {
    position_bits: AtomicU64,
    paused: AtomicBool,
    optimizing: AtomicBool,
    waiting: AtomicBool,
    failed: AtomicBool,
    has_latest: AtomicBool,
    visible: AtomicBool,
}

impl PlayerAtomics {
    fn new(optimizing: bool, waiting: bool) -> Self {
        Self {
            position_bits: AtomicU64::new(0.0f64.to_bits()),
            paused: AtomicBool::new(false),
            optimizing: AtomicBool::new(optimizing),
            waiting: AtomicBool::new(waiting),
            failed: AtomicBool::new(false),
            has_latest: AtomicBool::new(false),
            visible: AtomicBool::new(true),
        }
    }

    fn set_position(&self, secs: f64) {
        self.position_bits.store(secs.to_bits(), Ordering::Relaxed);
    }

    fn position(&self) -> f64 {
        f64::from_bits(self.position_bits.load(Ordering::Relaxed))
    }
}

type SharedPlayer = (Mutex<PlayerState>, Condvar, PlayerAtomics);

/// A looping, muted video that can be paused and seeked. Two threads per video: a reader keeps
/// up to `VIDEO_QUEUE` frames decoded ahead (so ffmpeg's uneven per-frame cost doesn't show as
/// stutter) and a pacer publishes them at the video's frame rate. Off-screen videos suspend decoding
/// automatically via backpressure and resume instantaneously when visible again. Seeking restarts
/// ffmpeg at the new position; looping switches to an ffmpeg started ahead of time. Dropping the
/// player kills ffmpeg and ends both threads.
pub struct VideoPlayer {
    shared: Arc<SharedPlayer>,
    /// Length in seconds, if ffprobe knows it.
    duration: Option<f64>,
}

/// How a queued frame relates to the one before it.
#[derive(Clone, Copy, PartialEq)]
enum Cue {
    /// The next frame in time.
    Next,
    /// First frame after looping back: timed as if it followed the previous frame.
    Jump,
    /// First frame after a seek: shown right away, even when paused.
    Seek,
}

struct Frame {
    image: Arc<yuv::Frame>,
    /// Video time in seconds.
    time: f64,
    cue: Cue,
}

struct PlayerState {
    /// Newest frame not yet uploaded to the texture.
    latest: Option<Arc<yuv::Frame>>,
    /// Video time (seconds) of the newest frame, or of a requested seek.
    position: f64,
    paused: bool,
    /// Bumped by every seek. The reader restarts ffmpeg at `seek_to` when it notices; frames
    /// decoded for an older generation are dropped. Only the newest seek matters, so dragging
    /// along the timeline doesn't queue up ffmpeg restarts.
    generation: u64,
    seek_to: f64,
    /// Decoded frames waiting for their time, at most `VIDEO_QUEUE`.
    queue: VecDeque<Frame>,
    /// `(start, end)` seconds to loop between instead of the whole video.
    range: Option<(f64, f64)>,
    stop: bool,
    /// The ffmpeg process being read, and one started ahead at the loop start. Kept here (not
    /// in the reader thread) so `Drop` can kill them even while the reader is blocked reading.
    child: Option<Child>,
    spare: Option<Child>,
    /// A compressed copy is being made; playback switches to it when done.
    optimizing: bool,
    /// Playback hasn't started: it starts on the compressed copy once that's made.
    waiting: bool,
    /// Making the compressed copy failed. Playback stopped for good, and the video shows as broken.
    failed: bool,
}

impl VideoPlayer {
    fn state(&self) -> std::sync::MutexGuard<'_, PlayerState> {
        self.shared.0.lock().unwrap()
    }

    pub fn duration(&self) -> Option<f64> {
        self.duration
    }

    pub fn position(&self) -> f64 {
        self.shared.2.position()
    }

    pub fn is_paused(&self) -> bool {
        self.shared.2.paused.load(Ordering::Relaxed)
    }

    pub fn is_optimizing(&self) -> bool {
        self.shared.2.optimizing.load(Ordering::Relaxed)
    }

    /// Playback is held until the compressed copy is ready.
    pub fn is_waiting(&self) -> bool {
        self.shared.2.waiting.load(Ordering::Relaxed)
    }

    /// The compressed copy couldn't be made, so the video doesn't play.
    pub fn is_failed(&self) -> bool {
        self.shared.2.failed.load(Ordering::Relaxed)
    }

    /// Mark whether this video is currently visible in the viewport. Off-screen videos suspend
    /// pacing (letting ffmpeg sleep via pipe backpressure) and resume immediately when visible.
    pub fn set_visible(&self, visible: bool) {
        let was = self.shared.2.visible.swap(visible, Ordering::AcqRel);
        if !was && visible {
            // Lock briefly so the pacer can't miss the wakeup between checking `visible` and
            // sleeping on the condvar.
            let _guard = self.shared.0.lock().unwrap();
            self.shared.1.notify_all();
        }
    }

    fn take_latest(&self) -> Option<Arc<yuv::Frame>> {
        if !self.shared.2.has_latest.load(Ordering::Acquire) {
            return None;
        }
        let mut state = self.state();
        self.shared.2.has_latest.store(false, Ordering::Release);
        state.latest.take()
    }

    pub fn set_paused(&self, paused: bool) {
        self.shared.2.paused.store(paused, Ordering::Release);
        self.state().paused = paused;
        self.shared.1.notify_all();
    }

    /// Jump to `secs` (clamped to the video). Works while paused too: the frame there is shown.
    pub fn seek(&self, secs: f64) {
        seek(&self.shared, secs.clamp(0.0, self.duration.unwrap_or(f64::INFINITY)));
    }

    /// The `(start, end)` section being looped, if any.
    pub fn loop_range(&self) -> Option<(f64, f64)> {
        self.state().range
    }

    /// Loop between `start` and `end` seconds instead of over the whole video (`None` clears it).
    /// Jumps to `start` if playback is outside the new section.
    pub fn set_loop(&self, range: Option<(f64, f64)>) {
        let range = range.filter(|&(a, b)| a.is_finite() && b.is_finite() && a >= 0.0 && b > a);
        let position = {
            let mut state = self.state();
            state.range = range;
            state.position
        };
        self.shared.1.notify_all();
        if let Some((a, b)) = range
            && !(a..b).contains(&position)
        {
            self.seek(a);
        }
    }
}

/// Make the reader restart ffmpeg at `secs`, dropping frames decoded for the old position.
fn seek(shared: &SharedPlayer, secs: f64) {
    let mut state = shared.0.lock().unwrap();
    state.generation += 1;
    state.seek_to = secs;
    state.position = secs;
    shared.2.set_position(secs);
    state.queue.clear();
    drop(state);
    shared.1.notify_all();
}

impl Drop for VideoPlayer {
    fn drop(&mut self) {
        halt(&self.shared);
    }
}

/// End the reader and pacer threads and kill their ffmpegs. The last frame shown stays.
fn halt(shared: &SharedPlayer) {
    let mut state = shared.0.lock().unwrap();
    state.stop = true;
    for mut child in [state.child.take(), state.spare.take()].into_iter().flatten() {
        let _ = child.kill();
        let _ = child.wait();
    }
    drop(state);
    shared.1.notify_all();
}

/// Decode `path` (blocking — call from a loader thread). `ctx` is used by video players to
/// request repaints as frames arrive.
pub fn decode(path: &Path, ctx: &egui::Context, video: VideoOptions) -> Result<Loaded, String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
    if VIDEO_EXTENSIONS.contains(&ext.as_str()) {
        open_video(path, ctx, video)
    } else if ext == "gif" {
        decode_gif(path)
    } else {
        decode_still(path)
    }
}

fn decode_still(path: &Path) -> Result<Loaded, String> {
    // Reading the whole file in one go avoids many small BufReader syscalls.
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let img = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .decode()
        .map_err(|e| e.to_string())?;
    Ok(Loaded::Still(to_color_image(img)))
}

fn decode_gif(path: &Path) -> Result<Loaded, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let decoder = image::codecs::gif::GifDecoder::new(Cursor::new(bytes)).map_err(|e| e.to_string())?;
    let mut frames: Vec<(Arc<ColorImage>, f64)> = decoder
        .into_frames()
        .map(|frame| {
            let frame = frame.map_err(|e| e.to_string())?;
            let (num, den) = frame.delay().numer_denom_ms();
            let delay = num as f64 / den.max(1) as f64 / 1000.0;
            let delay = if delay <= MIN_GIF_DELAY { DEFAULT_GIF_DELAY } else { delay };
            let buf = frame.into_buffer();
            let (w, h) = (buf.width(), buf.height());
            let image = rgba8_to_color_image(buf.into_raw(), w, h);
            Ok((Arc::new(image), delay))
        })
        .collect::<Result<_, String>>()?;
    match frames.len() {
        0 => Err("GIF has no frames".into()),
        1 => {
            let first = frames.pop().unwrap().0;
            let image = Arc::try_unwrap(first).unwrap_or_else(|arc| (*arc).clone());
            Ok(Loaded::Still(image))
        }
        _ => Ok(Loaded::Animated(frames)),
    }
}

/// Convert a decoded [`DynamicImage`] to an egui [`ColorImage`], downscaling to at most
/// `MAX_TEXTURE_EDGE` in a single pass without redundant RGB→RGBA clones or unnecessary alpha
/// premultiplication on opaque images.
fn to_color_image(img: DynamicImage) -> ColorImage {
    match img {
        DynamicImage::ImageRgb8(rgb) => {
            let (w, h) = (rgb.width(), rgb.height());
            rgb8_to_color_image(rgb.into_raw(), w, h)
        }
        DynamicImage::ImageRgba8(rgba) => {
            let (w, h) = (rgba.width(), rgba.height());
            rgba8_to_color_image(rgba.into_raw(), w, h)
        }
        other if !other.color().has_alpha() => {
            let rgb = other.into_rgb8();
            let (w, h) = (rgb.width(), rgb.height());
            rgb8_to_color_image(rgb.into_raw(), w, h)
        }
        other => {
            let rgba = other.into_rgba8();
            let (w, h) = (rgba.width(), rgba.height());
            rgba8_to_color_image(rgba.into_raw(), w, h)
        }
    }
}

fn target_dims(w: u32, h: u32) -> (usize, usize) {
    let ratio = MAX_TEXTURE_EDGE as f64 / w.max(h) as f64;
    let nw = ((w as f64 * ratio).round() as usize).max(1);
    let nh = ((h as f64 * ratio).round() as usize).max(1);
    (nw, nh)
}

/// Precomputed horizontal bilinear tap: `(byte_offset_0, byte_offset_1, weight_1_in_0_to_256)`.
fn build_x_lut(src_w: usize, dst_w: usize, channels: usize) -> Vec<(usize, usize, u32)> {
    let mut lut = Vec::with_capacity(dst_w);
    let max_x = src_w - 1;
    let scale = src_w as f64 / dst_w as f64;
    for dx in 0..dst_w {
        let sx = ((dx as f64 + 0.5) * scale - 0.5).clamp(0.0, max_x as f64);
        let x0 = sx.floor() as usize;
        let x1 = (x0 + 1).min(max_x);
        let wx = ((sx - x0 as f64) * 256.0 + 0.5) as u32;
        lut.push((x0 * channels, x1 * channels, wx));
    }
    lut
}

#[cfg(test)]
pub fn test_rgb8_to_color_image(raw: Vec<u8>, w: u32, h: u32) -> ColorImage {
    rgb8_to_color_image(raw, w, h)
}

#[cfg(test)]
pub fn test_rgba8_to_color_image(raw: Vec<u8>, w: u32, h: u32) -> ColorImage {
    rgba8_to_color_image(raw, w, h)
}

fn rgb8_to_color_image(raw: Vec<u8>, w: u32, h: u32) -> ColorImage {
    let (sw, sh) = (w as usize, h as usize);
    if w <= MAX_TEXTURE_EDGE && h <= MAX_TEXTURE_EDGE {
        return ColorImage::from_rgb([sw, sh], &raw);
    }
    let (dw, dh) = target_dims(w, h);
    let mut pixels = vec![Color32::BLACK; dw * dh];
    let stride = sw * 3;
    if dw * 2 >= sw && dh * 2 >= sh {
        // Fast fixed-point bilinear downscale directly from RGB8 -> Color32 (single pass).
        let x_lut = build_x_lut(sw, dw, 3);
        let max_y = sh - 1;
        let y_scale = sh as f64 / dh as f64;
        for (dy, out_row) in pixels.chunks_exact_mut(dw).enumerate() {
            let sy = ((dy as f64 + 0.5) * y_scale - 0.5).clamp(0.0, max_y as f64);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(max_y);
            let wy = ((sy - y0 as f64) * 256.0 + 0.5) as u32;
            let wy0 = 256 - wy;
            let row0 = &raw[y0 * stride..(y0 + 1) * stride];
            let row1 = &raw[y1 * stride..(y1 + 1) * stride];
            for (dst, &(o0, o1, wx)) in out_row.iter_mut().zip(&x_lut) {
                let wx0 = 256 - wx;
                let w00 = wx0 * wy0;
                let w10 = wx * wy0;
                let w01 = wx0 * wy;
                let w11 = wx * wy;
                let p00 = &row0[o0..o0 + 3];
                let p10 = &row0[o1..o1 + 3];
                let p01 = &row1[o0..o0 + 3];
                let p11 = &row1[o1..o1 + 3];
                let r = (p00[0] as u32 * w00 + p10[0] as u32 * w10 + p01[0] as u32 * w01 + p11[0] as u32 * w11 + 32768) >> 16;
                let g = (p00[1] as u32 * w00 + p10[1] as u32 * w10 + p01[1] as u32 * w01 + p11[1] as u32 * w11 + 32768) >> 16;
                let b = (p00[2] as u32 * w00 + p10[2] as u32 * w10 + p01[2] as u32 * w01 + p11[2] as u32 * w11 + 32768) >> 16;
                *dst = Color32::from_rgb(r as u8, g as u8, b as u8);
            }
        }
    } else {
        // Box-area average for >2× downscales to avoid aliasing.
        let x_spans: Vec<(usize, usize)> = (0..dw)
            .map(|dx| {
                let x0 = dx * sw / dw;
                let x1 = ((dx + 1) * sw / dw).max(x0 + 1).min(sw);
                (x0, x1)
            })
            .collect();
        for (dy, out_row) in pixels.chunks_exact_mut(dw).enumerate() {
            let y0 = dy * sh / dh;
            let y1 = ((dy + 1) * sh / dh).max(y0 + 1).min(sh);
            for (dst, &(x0, x1)) in out_row.iter_mut().zip(&x_spans) {
                let (mut r, mut g, mut b) = (0u32, 0u32, 0u32);
                for y in y0..y1 {
                    let row = &raw[y * stride + x0 * 3..y * stride + x1 * 3];
                    for px in row.chunks_exact(3) {
                        r += px[0] as u32;
                        g += px[1] as u32;
                        b += px[2] as u32;
                    }
                }
                let n = ((y1 - y0) * (x1 - x0)) as u32;
                let half = n / 2;
                *dst = Color32::from_rgb(((r + half) / n) as u8, ((g + half) / n) as u8, ((b + half) / n) as u8);
            }
        }
    }
    ColorImage { size: [dw, dh], source_size: egui::Vec2::new(dw as f32, dh as f32), pixels }
}

#[inline]
fn premultiply_pixel(r: u8, g: u8, b: u8, a: u8) -> Color32 {
    if a == 255 {
        Color32::from_rgba_premultiplied(r, g, b, 255)
    } else if a == 0 {
        Color32::TRANSPARENT
    } else {
        Color32::from_rgba_unmultiplied(r, g, b, a)
    }
}

fn rgba8_to_color_image(raw: Vec<u8>, w: u32, h: u32) -> ColorImage {
    let (sw, sh) = (w as usize, h as usize);
    if w <= MAX_TEXTURE_EDGE && h <= MAX_TEXTURE_EDGE {
        let pixels = raw.chunks_exact(4).map(|p| premultiply_pixel(p[0], p[1], p[2], p[3])).collect();
        return ColorImage { size: [sw, sh], source_size: egui::Vec2::new(sw as f32, sh as f32), pixels };
    }
    let (dw, dh) = target_dims(w, h);
    let mut pixels = vec![Color32::TRANSPARENT; dw * dh];
    let stride = sw * 4;
    if dw * 2 >= sw && dh * 2 >= sh {
        let x_lut = build_x_lut(sw, dw, 4);
        let max_y = sh - 1;
        let y_scale = sh as f64 / dh as f64;
        for (dy, out_row) in pixels.chunks_exact_mut(dw).enumerate() {
            let sy = ((dy as f64 + 0.5) * y_scale - 0.5).clamp(0.0, max_y as f64);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(max_y);
            let wy = ((sy - y0 as f64) * 256.0 + 0.5) as u32;
            let wy0 = 256 - wy;
            let row0 = &raw[y0 * stride..(y0 + 1) * stride];
            let row1 = &raw[y1 * stride..(y1 + 1) * stride];
            for (dst, &(o0, o1, wx)) in out_row.iter_mut().zip(&x_lut) {
                let wx0 = 256 - wx;
                let w00 = wx0 * wy0;
                let w10 = wx * wy0;
                let w01 = wx0 * wy;
                let w11 = wx * wy;
                let p00 = &row0[o0..o0 + 4];
                let p10 = &row0[o1..o1 + 4];
                let p01 = &row1[o0..o0 + 4];
                let p11 = &row1[o1..o1 + 4];
                let r = (p00[0] as u32 * w00 + p10[0] as u32 * w10 + p01[0] as u32 * w01 + p11[0] as u32 * w11 + 32768) >> 16;
                let g = (p00[1] as u32 * w00 + p10[1] as u32 * w10 + p01[1] as u32 * w01 + p11[1] as u32 * w11 + 32768) >> 16;
                let b = (p00[2] as u32 * w00 + p10[2] as u32 * w10 + p01[2] as u32 * w01 + p11[2] as u32 * w11 + 32768) >> 16;
                let a = (p00[3] as u32 * w00 + p10[3] as u32 * w10 + p01[3] as u32 * w01 + p11[3] as u32 * w11 + 32768) >> 16;
                *dst = premultiply_pixel(r as u8, g as u8, b as u8, a as u8);
            }
        }
    } else {
        let x_spans: Vec<(usize, usize)> = (0..dw)
            .map(|dx| {
                let x0 = dx * sw / dw;
                let x1 = ((dx + 1) * sw / dw).max(x0 + 1).min(sw);
                (x0, x1)
            })
            .collect();
        for (dy, out_row) in pixels.chunks_exact_mut(dw).enumerate() {
            let y0 = dy * sh / dh;
            let y1 = ((dy + 1) * sh / dh).max(y0 + 1).min(sh);
            for (dst, &(x0, x1)) in out_row.iter_mut().zip(&x_spans) {
                let (mut r, mut g, mut b, mut a) = (0u32, 0u32, 0u32, 0u32);
                for y in y0..y1 {
                    let row = &raw[y * stride + x0 * 4..y * stride + x1 * 4];
                    for px in row.chunks_exact(4) {
                        r += px[0] as u32;
                        g += px[1] as u32;
                        b += px[2] as u32;
                        a += px[3] as u32;
                    }
                }
                let n = ((y1 - y0) * (x1 - x0)) as u32;
                let half = n / 2;
                *dst = premultiply_pixel(
                    ((r + half) / n) as u8,
                    ((g + half) / n) as u8,
                    ((b + half) / n) as u8,
                    ((a + half) / n) as u8,
                );
            }
        }
    }
    ColorImage { size: [dw, dh], source_size: egui::Vec2::new(dw as f32, dh as f32), pixels }
}

fn ffmpeg_error(tool: &str, e: std::io::Error) -> String {
    if e.kind() == std::io::ErrorKind::NotFound {
        format!("{tool} not found — install ffmpeg to open videos")
    } else {
        format!("{tool}: {e}")
    }
}

/// Enlarge the stdout pipe buffer on Linux (from default 64 KB up to 1 MB) to cut `read`/`write`
/// syscalls and context switches between ffmpeg and Kinetiqa by up to 16× per frame.
#[cfg(target_os = "linux")]
fn enlarge_pipe(stdout: &ChildStdout) {
    use std::os::fd::AsRawFd;
    const F_SETPIPE_SZ: i32 = 1031;
    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    unsafe {
        let _ = fcntl(stdout.as_raw_fd(), F_SETPIPE_SZ, 1024 * 1024i32);
    }
}

#[cfg(not(target_os = "linux"))]
fn enlarge_pipe(_stdout: &ChildStdout) {}

/// What `probe` learns about a video.
struct VideoInfo {
    /// Display size, with SAR and rotation metadata applied.
    width: u32,
    height: u32,
    /// Raw coded stream dimensions before SAR/rotation.
    coded_width: u32,
    coded_height: u32,
    /// True when the coded stream is 8-bit 4:2:0 (NVDEC outputs NV12 directly without `scale_cuda`).
    is_8bit_420: bool,
    duration: Option<f64>,
    /// Frames per second to decode at: the source's rate, capped at `MAX_VIDEO_FPS`.
    fps: f64,
    /// Has rotation metadata. ffmpeg rotates with a CPU filter, which can't take GPU frames.
    rotated: bool,
    /// YUV-to-RGB conversion the decoded frames need.
    color: yuv::Color,
}

/// Size, duration and colour of the first video stream.
fn probe(path: &Path) -> Result<VideoInfo, String> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries"])
        .arg("stream=width,height,sample_aspect_ratio,avg_frame_rate,r_frame_rate,pix_fmt,color_range,color_space:stream_side_data=rotation:format=duration")
        .args(["-of", "default=nw=1", "-i"])
        .arg(path)
        .output()
        .map_err(|e| ffmpeg_error("ffprobe", e))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let raw = |key: &str| text.lines().find_map(|line| Some(line.strip_prefix(key)?.strip_prefix('=')?.trim()));
    let field = |key: &str| raw(key)?.parse::<f64>().ok();
    let (Some(w), Some(h)) = (field("width"), field("height")) else {
        return Err("no video stream found".into());
    };
    let (coded_width, coded_height) = (w as u32, h as u32);
    // MPEG-2 (DVD, broadcast) often stores non-square pixels, e.g. 720x480 at 32:27 for 16:9.
    // Stretch the width so the board shows the intended display aspect ratio.
    let sar = raw("sample_aspect_ratio")
        .and_then(|r| r.split_once(':'))
        .and_then(|(n, d)| Some(n.parse::<f64>().ok()? / d.parse::<f64>().ok()?))
        .filter(|r| r.is_finite() && *r > 0.0)
        .unwrap_or(1.0);
    let w = (w * sar).round();
    // Phones store portrait video as landscape plus a rotation tag; ffmpeg applies the
    // rotation when decoding, so the output frames have the swapped size.
    let rotation = field("rotation").filter(|r| r.round() as i64 % 360 != 0);
    let quarter_turn = rotation.is_some_and(|r| (r.abs().round() as i64 / 90) % 2 == 1);
    let (width, height) = if quarter_turn { (h as u32, w as u32) } else { (w as u32, h as u32) };
    let duration = field("duration").filter(|d| d.is_finite() && *d > 0.0);
    // Rates are fractions like "30000/1001"; unknown ones are "0/0".
    let rate = |key: &str| {
        let (n, d) = raw(key)?.split_once('/')?;
        Some(n.parse::<f64>().ok()? / d.parse::<f64>().ok()?).filter(|r| r.is_finite() && *r > 0.0)
    };
    let fps = rate("avg_frame_rate").or_else(|| rate("r_frame_rate")).unwrap_or(FALLBACK_VIDEO_FPS).min(MAX_VIDEO_FPS);
    // Untagged video is BT.601 at standard definition and BT.709 above it, as players assume.
    let bt601 = match raw("color_space") {
        Some("smpte170m" | "bt470bg") => true,
        Some("bt709") => false,
        _ => h < 720.0,
    };
    let pix_fmt = raw("pix_fmt");
    let is_8bit_420 = matches!(pix_fmt, Some("yuv420p" | "yuvj420p" | "nv12"));
    let full_range = raw("color_range") == Some("pc") || pix_fmt.is_some_and(|f| f.starts_with("yuvj"));
    let color = yuv::Color { bt601, full_range };
    Ok(VideoInfo { width, height, coded_width, coded_height, is_8bit_420, duration, fps, rotated: rotation.is_some(), color })
}

/// How a spawned ffmpeg decodes: which file, whether on the GPU, pixel layout, and frame colour.
#[derive(Clone, Copy)]
struct Run {
    proxy: bool,
    gpu: bool,
    format: yuv::PixelFormat,
    color: yuv::Color,
}

/// How to (re)start ffmpeg for one video.
struct Decoder {
    path: PathBuf,
    /// The compressed copy to read instead of `path`, once it exists. Shared with the thread
    /// making it. Ignored if the file has gone (cache cleared), so playback falls back to `path`.
    proxy: Arc<Mutex<Option<PathBuf>>>,
    size: [usize; 2],
    /// Coded dimensions of `path`; when equal to `size` (or playing a proxy), scaling is skipped.
    coded_size: [usize; 2],
    is_8bit_420: bool,
    rotated: bool,
    fps: f64,
    duration: Option<f64>,
    /// Whether to try decoding the original (0) and the copy (1) on the GPU. Cleared when a GPU
    /// run fails, so later runs of that file decode on the CPU.
    gpu: [AtomicBool; 2],
    /// Colour of the original's frames, and of the copy's (probed when first played).
    color: yuv::Color,
    proxy_color: OnceLock<yuv::Color>,
    pool: yuv::FramePool,
}

impl Decoder {
    /// Spawn ffmpeg streaming raw 4:2:0 frames from `start` seconds to the end.
    ///
    /// GPU decoding streams NV12 natively (skipping `scale_cuda` when the coded stream or proxy is
    /// already at target dimensions and 8-bit 4:2:0). CPU decoding streams YUV420p natively and
    /// skips `scale` completely when dimensions already match, letting the GPU shader handle color
    /// matrix and range conversion for free.
    fn spawn(&self, start: f64, one_frame: bool) -> Result<(Child, ChildStdout, Run), String> {
        let [w, h] = self.size;
        let proxy = self.proxy.lock().unwrap().clone().filter(|p| p.is_file());
        let input = proxy.as_ref().unwrap_or(&self.path);
        let is_proxy = proxy.is_some();
        let gpu = self.gpu[usize::from(is_proxy)].load(Ordering::Relaxed);
        let color = if is_proxy {
            *self.proxy_color.get_or_init(|| probe(input).map_or(self.color, |info| info.color))
        } else {
            self.color
        };
        let fps = self.fps;
        let same_size = is_proxy || (self.coded_size == self.size && !self.rotated);
        let (format, pix_fmt, filters) = if gpu {
            let needs_gpu_scale = !same_size || (!is_proxy && !self.is_8bit_420);
            let vf = if needs_gpu_scale {
                format!("scale_cuda={w}:{h}:format=nv12:interp_algo=bilinear,hwdownload,format=nv12,fps={fps}")
            } else {
                format!("hwdownload,format=nv12,fps={fps}")
            };
            (yuv::PixelFormat::Nv12, "nv12", vf)
        } else {
            let vf = if same_size {
                format!("fps={fps}")
            } else {
                format!("scale={w}:{h}:flags=fast_bilinear,fps={fps}")
            };
            (yuv::PixelFormat::Yuv420p, "yuv420p", vf)
        };
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
        if gpu {
            cmd.args(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]);
        }
        if start > 0.0 {
            cmd.args(["-ss", &format!("{start:.3}")]);
        }
        cmd.arg("-i").arg(input).args(["-an", "-sn", "-dn", "-vf", &filters]);
        if one_frame {
            cmd.args(["-frames:v", "1"]);
        }
        let mut child = cmd
            .args(["-pix_fmt", pix_fmt, "-f", "rawvideo", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            // Not piped: an unread stderr pipe could fill up and stall ffmpeg.
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| ffmpeg_error("ffmpeg", e))?;
        let stdout = child.stdout.take().expect("stdout is piped");
        enlarge_pipe(&stdout);
        Ok((child, stdout, Run { proxy: is_proxy, gpu, format, color }))
    }

    /// A GPU `run` produced no frames: decode that file on the CPU from now on. E.g. a codec
    /// NVDEC can't decode, or no NVIDIA GPU. Returns whether to retry.
    fn gpu_failed(&self, run: Run) -> bool {
        if run.gpu && self.gpu[usize::from(run.proxy)].swap(false, Ordering::Relaxed) {
            eprintln!("The GPU couldn't decode {}, decoding it on the CPU", self.path.display());
        }
        run.gpu
    }

    fn wrap_frame(&self, data: Vec<u8>, run: Run) -> yuv::Frame {
        self.pool.wrap(self.size, data, run.format, run.color)
    }
}

/// Videos are decoded at most `options.max_edge` pixels wide or tall; bigger ones get a
/// compressed copy at that size (see [`proxy`]).
fn open_video(path: &Path, ctx: &egui::Context, options: VideoOptions) -> Result<Loaded, String> {
    let max_edge = options.max_edge;
    let info = probe(path)?;
    let scale = (max_edge as f32 / info.width.max(info.height) as f32).min(1.0);
    // Even dimensions keep ffmpeg's scaler happy with chroma-subsampled sources.
    let even = |v: u32| ((v as f32 * scale) as u32 / 2 * 2).max(2) as usize;
    let cached = proxy::cached(path, max_edge);
    // Videos within the size play directly; bigger ones get a copy made unless one exists.
    let make_copy = if cached.is_none() && scale < 1.0 { proxy::target(path, max_edge) } else { None };
    let size = [even(info.width), even(info.height)];
    let pool = yuv::FramePool::new(size);
    let decoder = Decoder {
        path: path.to_path_buf(),
        proxy: Arc::new(Mutex::new(cached)),
        size,
        coded_size: [info.coded_width as usize, info.coded_height as usize],
        is_8bit_420: info.is_8bit_420,
        rotated: info.rotated,
        fps: info.fps,
        duration: info.duration,
        gpu: [AtomicBool::new(!info.rotated), AtomicBool::new(true)],
        color: info.color,
        proxy_color: OnceLock::new(),
        pool,
    };

    // Waiting for the copy: the first frame is all the original is decoded for.
    let wait = make_copy.is_some();
    // Read the first frame here so a broken file fails the load instead of showing nothing.
    let mut buf = decoder.pool.acquire();
    let (mut child, stdout, run) = loop {
        let (mut child, mut stdout, run) = decoder.spawn(0.0, wait)?;
        if stdout.read_exact(&mut buf).is_ok() {
            break (child, stdout, run);
        }
        let _ = child.kill();
        let _ = child.wait();
        if !decoder.gpu_failed(run) {
            return Err("ffmpeg couldn't decode the video".into());
        }
    };
    let first = Arc::new(decoder.wrap_frame(buf, run));
    let child = if wait {
        let _ = child.kill();
        let _ = child.wait();
        None
    } else {
        Some(child)
    };

    let state = PlayerState {
        latest: None,
        position: 0.0,
        paused: false,
        generation: 0,
        seek_to: 0.0,
        queue: VecDeque::with_capacity(VIDEO_QUEUE),
        range: None,
        stop: false,
        child,
        spare: None,
        optimizing: make_copy.is_some(),
        waiting: wait,
        failed: false,
    };
    let atomics = PlayerAtomics::new(make_copy.is_some(), wait);
    let shared = Arc::new((Mutex::new(state), Condvar::new(), atomics));
    let fps = decoder.fps;
    if let Some(dst) = make_copy {
        let (src, size, duration, rotated, proxy) =
            (decoder.path.clone(), decoder.size, decoder.duration, decoder.rotated, Arc::clone(&decoder.proxy));
        let player = Arc::downgrade(&shared);
        std::thread::spawn(move || make_proxy(&src, &dst, size, fps, duration, rotated, &proxy, &player));
    }
    let reader_shared = Arc::clone(&shared);
    let segment = (!wait).then_some(Segment { stdout, start: 0.0, read: 1, run });
    std::thread::spawn(move || read_frames(&reader_shared, &decoder, segment));
    let pacer_shared = Arc::clone(&shared);
    let ctx = ctx.clone();
    std::thread::spawn(move || pace(&pacer_shared, fps, &ctx));
    Ok(Loaded::Video { first, player: VideoPlayer { shared, duration: info.duration } })
}

/// Thread making a compressed copy for a playing video. When it's done, playback restarts on the
/// copy at the current position. If making it fails, playback stops and the video shows as broken;
/// the original never plays in its place. If the video was removed before its turn came, no copy
/// is made.
fn make_proxy(
    src: &Path,
    dst: &Path,
    size: [usize; 2],
    fps: f64,
    duration: Option<f64>,
    rotated: bool,
    proxy: &Mutex<Option<PathBuf>>,
    player: &Weak<SharedPlayer>,
) {
    let made = proxy::make(src, dst, size, fps, duration, rotated, || player.strong_count() > 0);
    if let Err(e) = &made {
        eprintln!("Couldn't compress {}: {e}", src.display());
    }
    let Some(shared) = player.upgrade() else { return };
    if made.is_err() {
        {
            let mut state = shared.0.lock().unwrap();
            state.optimizing = false;
            state.failed = true;
            shared.2.optimizing.store(false, Ordering::Release);
            shared.2.failed.store(true, Ordering::Release);
        }
        halt(&shared);
        return;
    }
    if made == Ok(true) {
        *proxy.lock().unwrap() = Some(dst.to_path_buf());
    }
    let (position, was_waiting) = {
        let mut state = shared.0.lock().unwrap();
        state.optimizing = false;
        shared.2.optimizing.store(false, Ordering::Release);
        shared.2.waiting.store(false, Ordering::Release);
        (state.position, std::mem::take(&mut state.waiting))
    };
    if was_waiting {
        // The reader starts now: on the copy, or on the original if the app is closing.
        shared.1.notify_all();
    } else if made == Ok(true) {
        seek(&shared, position);
    }
}

/// One ffmpeg run being read: it started at video time `start` and `read` frames came out so far.
struct Segment {
    stdout: ChildStdout,
    start: f64,
    read: u64,
    run: Run,
}

/// Decoded frames of a loop range, kept so later passes replay them instead of decoding again.
#[derive(Default)]
struct LoopCache {
    range: Option<(f64, f64)>,
    frames: Vec<Arc<yuv::Frame>>,
    /// Holds the whole range: frames are replayed from here, and ffmpeg isn't running.
    replaying: bool,
}

/// Reader thread: decodes frames directly into pooled buffers (zero copy) and pushes them into the
/// queue, handling seeks and loops. Near the end of the video or loop range it starts the next
/// ffmpeg (at the loop start) ahead of time, so looping doesn't stall on ffmpeg's startup and seek.
/// A loop range that fits in `LOOP_CACHE_BYTES` is recorded during one full pass and replayed from
/// memory afterwards. Without a `segment`, playback is waiting for the compressed copy and starts
/// once `PlayerState::waiting` clears.
fn read_frames(shared: &SharedPlayer, decoder: &Decoder, segment: Option<Segment>) {
    let (lock, wake, _) = shared;
    let frame_secs = 1.0 / decoder.fps;
    let frame_bytes = yuv::Frame::bytes(decoder.size);
    let mut segment = segment;
    let mut generation = 0;
    // Output of the ffmpeg in `PlayerState::spare`, the time it starts at, and how it decodes.
    let mut spare: Option<(ChildStdout, f64, Run)> = None;
    let mut cache = LoopCache::default();
    // Index of the next frame to replay from `cache`.
    let mut replay = 0;
    let mut cue = Cue::Next;
    // Keeps a buffer alive across EOF/retry so we don't discard and reallocate it.
    let mut scratch_buf: Option<Vec<u8>> = None;

    let kill = |child: Option<Child>| {
        if let Some(mut child) = child {
            let _ = child.kill();
            let _ = child.wait();
        }
    };
    // Make `child` the process being read (`None`: no process). `None` when stopping.
    let install = |child: Option<Child>| -> Option<()> {
        let mut state = lock.lock().unwrap();
        if state.stop {
            kill(child);
            return None;
        }
        kill(std::mem::replace(&mut state.child, child));
        Some(())
    };
    let start = |at: f64| -> Option<Segment> {
        let (child, stdout, run) = decoder.spawn(at, false).ok()?;
        install(Some(child))?;
        Some(Segment { stdout, start: at, read: 0, run })
    };
    // The ffmpeg being read ended with an error, as opposed to finishing (seeked past the last
    // frame) or being killed by `Drop`, which takes it first.
    let errored = || {
        let child = lock.lock().unwrap().child.take();
        child.is_some_and(|mut c| c.wait().is_ok_and(|status| !status.success()))
    };

    if segment.is_none() {
        let at = {
            let mut state = lock.lock().unwrap();
            while state.waiting && !state.stop {
                state = wake.wait(state).unwrap();
            }
            if state.stop {
                return;
            }
            // Seeks made while waiting only moved `position`; start there.
            generation = state.generation;
            state.position
        };
        let Some(new) = start(at) else { return };
        segment = Some(new);
        cue = Cue::Seek;
    }

    loop {
        let (range, seek) = {
            let state = lock.lock().unwrap();
            if state.stop {
                return;
            }
            let seek = (state.generation != generation).then_some(state.seek_to);
            generation = state.generation;
            (state.range, seek)
        };
        if cache.range != range {
            let fits = range.is_some_and(|(a, b)| (b - a) / frame_secs * frame_bytes as f64 <= LOOP_CACHE_BYTES as f64);
            // Replaying means no ffmpeg is running: restart one where the replay was.
            let resume = cache.range.filter(|_| cache.replaying).map(|(a, _)| a + replay as f64 * frame_secs);
            cache = LoopCache { range: range.filter(|_| fits), ..LoopCache::default() };
            if let Some(at) = resume
                && seek.is_none()
            {
                let Some(new) = start(at) else { return };
                segment = Some(new);
            }
        }
        if let Some(at) = seek {
            cache.replaying = false;
            let Some(new) = start(at) else { return };
            segment = Some(new);
            cue = Cue::Seek;
            continue;
        }
        let loop_start = range.map_or(0.0, |(a, _)| a);
        // Drop a spare started for a loop range that has since changed, or no longer needed.
        if spare.as_ref().is_some_and(|&(_, at, _)| at != loop_start || cache.replaying) {
            spare = None;
            kill(lock.lock().unwrap().spare.take());
        }

        let (image, time) = if cache.replaying {
            let (a, _) = cache.range.expect("replaying a range");
            if replay >= cache.frames.len() {
                replay = 0;
                if cue != Cue::Seek {
                    cue = Cue::Jump;
                }
            }
            replay += 1;
            (Arc::clone(&cache.frames[replay - 1]), a + (replay - 1) as f64 * frame_secs)
        } else {
            let Some(seg) = segment.as_mut() else { return };
            let time = seg.start + seg.read as f64 * frame_secs;
            let at_end = range.is_some_and(|(_, b)| time >= b);
            let mut buf = scratch_buf.take().unwrap_or_else(|| decoder.pool.acquire());
            if !at_end && seg.stdout.read_exact(&mut buf).is_ok() {
                seg.read += 1;
                let frame = Arc::new(decoder.wrap_frame(buf, seg.run));
                // Recording the range: this run started at its start and nothing was missed.
                if let Some((a, _)) = cache.range
                    && seg.start == a
                    && cache.frames.len() as u64 + 1 == seg.read
                {
                    cache.frames.push(Arc::clone(&frame));
                }
                (frame, time)
            } else {
                scratch_buf = Some(buf);
                if !at_end && seg.read == 0 {
                    // A fresh ffmpeg produced nothing. If it was decoding on the GPU and failed,
                    // retry on the CPU.
                    let at = seg.start;
                    if seg.run.gpu && errored() && decoder.gpu_failed(seg.run) {
                        let Some(new) = start(at) else { return };
                        segment = Some(new);
                        continue;
                    }
                    // Otherwise it seeked (or the loop starts) past the last frame. Start over, or
                    // give up rather than respawn it in a tight loop.
                    if seg.start == 0.0 {
                        return;
                    }
                    let Some(new) = start(0.0) else { return };
                    segment = Some(new);
                    continue;
                } else {
                    // End of the loop range or the video (or ffmpeg killed by `Drop`, which `install`
                    // notices). If the whole range was recorded, replay it; otherwise continue
                    // from the loop start, with the spare if it's ready.
                    if cue != Cue::Seek {
                        cue = Cue::Jump;
                    }
                    let recorded = cache.range.is_some_and(|(a, _)| seg.start == a && cache.frames.len() as u64 == seg.read);
                    if recorded && !cache.frames.is_empty() {
                        cache.replaying = true;
                        replay = 0;
                        segment = None;
                        if install(None).is_none() {
                            return;
                        }
                        continue;
                    }
                    cache.frames.clear();
                    let next = match spare.take() {
                        Some((stdout, at, run)) => {
                            let child = lock.lock().unwrap().spare.take();
                            install(child).map(|()| Segment { stdout, start: at, read: 0, run })
                        }
                        None => start(loop_start),
                    };
                    let Some(next) = next else { return };
                    segment = Some(next);
                    continue;
                }
            }
        };
        let end = range.map(|(_, b)| b).or(decoder.duration);
        if !cache.replaying
            && spare.is_none()
            && end.is_some_and(|end| end - time < PRESPAWN_SECS)
            && let Ok((child, stdout, run)) = decoder.spawn(loop_start, false)
        {
            let mut state = lock.lock().unwrap();
            kill(state.spare.replace(child));
            spare = Some((stdout, loop_start, run));
        }

        let mut state = lock.lock().unwrap();
        loop {
            if state.stop {
                return;
            }
            if state.generation != generation {
                break; // seeked meanwhile: this frame is stale
            }
            if state.queue.len() < VIDEO_QUEUE {
                state.queue.push_back(Frame { image, time, cue });
                cue = Cue::Next;
                wake.notify_all();
                break;
            }
            state = wake.wait(state).unwrap();
        }
    }
}

/// Pacer thread: publishes queued frames when they're due, against a wall-clock anchor. Holds
/// while the video is paused, off-screen, or [`proxy::busy`].
fn pace(shared: &SharedPlayer, fps: f64, ctx: &egui::Context) {
    let (lock, wake, atomics) = shared;
    let frame_secs = 1.0 / fps;
    // Wall-clock instant at which video time `anchor.1` was (or is due to be) on screen. Frame 0
    // has already been shown by `open_video`.
    let mut anchor = (Instant::now(), 0.0);
    let mut last_time = 0.0;
    // When a frame was last published; catching up never skips frames for longer than
    // `MAX_SKIP_SECS`, so a decoder slower than real time still shows a moving picture.
    let mut published = Instant::now();
    const MAX_SKIP_SECS: f64 = 0.1;
    let mut was_paused = false;
    let due = |anchor: (Instant, f64), time: f64| anchor.0 + Duration::from_secs_f64((time - anchor.1).max(0.0));

    let mut state = lock.lock().unwrap();
    loop {
        if state.stop {
            return;
        }
        let Some(&Frame { time, cue, .. }) = state.queue.front() else {
            state = wake.wait(state).unwrap();
            continue;
        };
        let now = Instant::now();
        if cue == Cue::Seek {
            anchor = (now, time);
        } else if state.paused || !atomics.visible.load(Ordering::Acquire) {
            was_paused = true;
            state = wake.wait(state).unwrap();
            continue;
        } else if proxy::busy() {
            // Every video holds while copies are being made. Nothing signals the end of the
            // queue, so check again shortly.
            was_paused = true;
            state = wake.wait_timeout(state, Duration::from_millis(100)).unwrap().0;
            continue;
        } else if cue == Cue::Jump {
            // Looped back: due one frame after the previous one.
            anchor = (due(anchor, last_time + frame_secs), time);
            state.queue[0].cue = Cue::Next;
        } else if was_paused {
            anchor = (now, time);
            was_paused = false;
        }
        let deadline = due(anchor, time);
        if now < deadline {
            state = wake.wait_timeout(state, deadline - now).unwrap().0;
            continue;
        }
        if (now - deadline).as_secs_f64() > MAX_VIDEO_LAG {
            anchor = (now, time);
        }
        // Behind schedule: skip this frame if the next one is due already. Skipped frames save
        // the texture upload.
        let skip = state.queue.get(1).is_some_and(|next| next.cue == Cue::Next && due(anchor, next.time) <= now)
            && (now - published).as_secs_f64() < MAX_SKIP_SECS;
        let frame = state.queue.pop_front().expect("front exists");
        wake.notify_all(); // room for the reader
        last_time = frame.time;
        if skip {
            continue;
        }
        state.latest = Some(frame.image);
        state.position = frame.time;
        atomics.set_position(frame.time);
        atomics.has_latest.store(true, Ordering::Release);
        published = now;
        drop(state);
        ctx.request_repaint();
        state = lock.lock().unwrap();
    }
}
