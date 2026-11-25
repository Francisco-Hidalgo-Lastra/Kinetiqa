//! Loading and playing board media: still images, animated GIFs and (via ffmpeg) videos.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use eframe::egui::{self, ColorImage, TextureHandle, TextureId, TextureOptions};
use image::{AnimationDecoder, DynamicImage};

/// Largest edge (in pixels) a texture is kept at; bigger images are downscaled on load.
const MAX_TEXTURE_EDGE: u32 = 2048;
/// Largest edge videos are decoded at. Lower than images since every frame is re-uploaded.
const MAX_VIDEO_EDGE: u32 = 1280;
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
/// (keyframes, B-frames) at ~3.7 MB per 1280×720 frame.
const VIDEO_QUEUE: usize = 4;
/// Within this many seconds of the end of the video (or loop range), the ffmpeg for the next
/// loop is started ahead of time, so its startup and seek are done by the time it's needed.
const PRESPAWN_SECS: f64 = 2.0;
/// Loop ranges whose frames fit in this many bytes are decoded once and then replayed from
/// memory, so looping a short section costs no decoding at all (~70 frames at 1280×720).
const LOOP_CACHE_BYTES: usize = 256 << 20;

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
    Animated(Vec<(ColorImage, f64)>),
    Video { first: ColorImage, player: VideoPlayer },
}

impl Loaded {
    pub fn size(&self) -> [usize; 2] {
        match self {
            Self::Still(image) | Self::Video { first: image, .. } => image.size,
            Self::Animated(frames) => frames[0].0.size,
        }
    }

    pub fn upload(self, ctx: &egui::Context, name: &str) -> Media {
        let load = |i: usize, image: ColorImage| ctx.load_texture(format!("{name}#{i}"), image, TextureOptions::LINEAR);
        match self {
            Self::Still(image) => Media::Still(load(0, image)),
            Self::Animated(frames) => {
                let total = frames.iter().map(|(_, delay)| delay).sum();
                let frames = frames.into_iter().enumerate().map(|(i, (image, delay))| (load(i, image), delay)).collect();
                Media::Animated { frames, total }
            }
            Self::Video { first, player } => Media::Video { texture: load(0, first), player },
        }
    }
}

pub enum Media {
    Still(TextureHandle),
    /// Frames with their display duration in seconds; `total` is the loop length.
    Animated { frames: Vec<(TextureHandle, f64)>, total: f64 },
    /// One texture overwritten with each new frame from the player.
    Video { texture: TextureHandle, player: VideoPlayer },
}

impl Media {
    /// Short label for the board's media-type badge; stills don't get one.
    pub fn badge(&self) -> Option<&'static str> {
        match self {
            Self::Still(_) => None,
            Self::Animated { .. } => Some("GIF"),
            Self::Video { .. } => Some("▶ VIDEO"),
        }
    }

    pub fn video(&self) -> Option<&VideoPlayer> {
        match self {
            Self::Video { player, .. } => Some(player),
            _ => None,
        }
    }

    /// Upload the newest video frame, if one arrived. Only called for visible items, so
    /// off-screen videos don't cost texture uploads. A partial update at (0, 0) writes into the
    /// existing texture; a full `set` would make the renderer allocate a new GPU texture (and bind
    /// group) for every frame.
    pub fn update(&mut self) {
        if let Self::Video { texture, player } = self
            && let Some(frame) = player.state().latest.take()
        {
            texture.set_partial([0, 0], frame, TextureOptions::LINEAR);
        }
    }

    /// Texture to draw at time `now` (seconds), and how long until it changes, so the caller
    /// can schedule a repaint. Videos return `None`: their player thread requests repaints.
    pub fn current(&self, now: f64) -> (TextureId, Option<f64>) {
        match self {
            Self::Still(texture) | Self::Video { texture, .. } => (texture.id(), None),
            Self::Animated { frames, total } => {
                let mut t = now.rem_euclid(*total);
                for (texture, delay) in frames {
                    if t < *delay {
                        return (texture.id(), Some(delay - t));
                    }
                    t -= delay;
                }
                (frames[frames.len() - 1].0.id(), Some(0.0))
            }
        }
    }
}

/// A looping, muted video that can be paused and seeked. Two threads per video: a reader keeps
/// up to `VIDEO_QUEUE` frames decoded ahead (so ffmpeg's uneven per-frame cost doesn't show as
/// stutter) and a pacer publishes them at the video's frame rate. Seeking restarts ffmpeg at the
/// new position; looping switches to an ffmpeg started ahead of time. Dropping the player kills
/// ffmpeg and ends both threads.
pub struct VideoPlayer {
    shared: Arc<(Mutex<PlayerState>, Condvar)>,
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
    image: Arc<ColorImage>,
    /// Video time in seconds.
    time: f64,
    cue: Cue,
}

struct PlayerState {
    /// Newest frame not yet uploaded to the texture.
    latest: Option<Arc<ColorImage>>,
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
}

impl VideoPlayer {
    fn state(&self) -> std::sync::MutexGuard<'_, PlayerState> {
        self.shared.0.lock().unwrap()
    }

    pub fn duration(&self) -> Option<f64> {
        self.duration
    }

    pub fn position(&self) -> f64 {
        self.state().position
    }

    pub fn is_paused(&self) -> bool {
        self.state().paused
    }

    pub fn set_paused(&self, paused: bool) {
        self.state().paused = paused;
        self.shared.1.notify_all();
    }

    /// Jump to `secs` (clamped to the video). Works while paused too: the frame there is shown.
    pub fn seek(&self, secs: f64) {
        let secs = secs.clamp(0.0, self.duration.unwrap_or(f64::INFINITY));
        let mut state = self.state();
        state.generation += 1;
        state.seek_to = secs;
        state.position = secs;
        state.queue.clear();
        drop(state);
        self.shared.1.notify_all();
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

impl Drop for VideoPlayer {
    fn drop(&mut self) {
        let mut state = self.state();
        state.stop = true;
        for mut child in [state.child.take(), state.spare.take()].into_iter().flatten() {
            let _ = child.kill();
            let _ = child.wait();
        }
        drop(state);
        self.shared.1.notify_all();
    }
}

/// Decode `path` (blocking — call from a loader thread). `ctx` is used by video players to
/// request repaints as frames arrive.
pub fn decode(path: &Path, ctx: &egui::Context) -> Result<Loaded, String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
    if VIDEO_EXTENSIONS.contains(&ext.as_str()) {
        open_video(path, ctx)
    } else if ext == "gif" {
        decode_gif(path)
    } else {
        decode_still(path)
    }
}

fn decode_still(path: &Path) -> Result<Loaded, String> {
    let img = image::ImageReader::open(path)
        .map_err(|e| e.to_string())?
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .decode()
        .map_err(|e| e.to_string())?;
    Ok(Loaded::Still(to_color_image(img)))
}

fn decode_gif(path: &Path) -> Result<Loaded, String> {
    let file = BufReader::new(File::open(path).map_err(|e| e.to_string())?);
    let decoder = image::codecs::gif::GifDecoder::new(file).map_err(|e| e.to_string())?;
    let mut frames: Vec<(ColorImage, f64)> = decoder
        .into_frames()
        .map(|frame| {
            let frame = frame.map_err(|e| e.to_string())?;
            let (num, den) = frame.delay().numer_denom_ms();
            let delay = num as f64 / den.max(1) as f64 / 1000.0;
            let delay = if delay <= MIN_GIF_DELAY { DEFAULT_GIF_DELAY } else { delay };
            Ok((to_color_image(DynamicImage::ImageRgba8(frame.into_buffer())), delay))
        })
        .collect::<Result<_, String>>()?;
    match frames.len() {
        0 => Err("GIF has no frames".into()),
        1 => Ok(Loaded::Still(frames.pop().unwrap().0)),
        _ => Ok(Loaded::Animated(frames)),
    }
}

fn to_color_image(img: DynamicImage) -> ColorImage {
    let img = if img.width() > MAX_TEXTURE_EDGE || img.height() > MAX_TEXTURE_EDGE {
        img.thumbnail(MAX_TEXTURE_EDGE, MAX_TEXTURE_EDGE)
    } else {
        img
    };
    let rgba = img.to_rgba8();
    let size = [rgba.width() as usize, rgba.height() as usize];
    ColorImage::from_rgba_unmultiplied(size, rgba.as_flat_samples().as_slice())
}

fn ffmpeg_error(tool: &str, e: std::io::Error) -> String {
    if e.kind() == std::io::ErrorKind::NotFound {
        format!("{tool} not found — install ffmpeg to open videos")
    } else {
        format!("{tool}: {e}")
    }
}

/// What `probe` learns about a video.
struct VideoInfo {
    /// Display size, with rotation metadata applied.
    width: u32,
    height: u32,
    duration: Option<f64>,
    /// Frames per second to decode at: the source's rate, capped at `MAX_VIDEO_FPS`.
    fps: f64,
}

/// Size and duration of the first video stream.
fn probe(path: &Path) -> Result<VideoInfo, String> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries"])
        .arg("stream=width,height,sample_aspect_ratio,avg_frame_rate,r_frame_rate:stream_side_data=rotation:format=duration")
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
    let quarter_turn = field("rotation").is_some_and(|r| (r.abs().round() as i64 / 90) % 2 == 1);
    let (width, height) = if quarter_turn { (h as u32, w as u32) } else { (w as u32, h as u32) };
    let duration = field("duration").filter(|d| d.is_finite() && *d > 0.0);
    // Rates are fractions like "30000/1001"; unknown ones are "0/0".
    let rate = |key: &str| {
        let (n, d) = raw(key)?.split_once('/')?;
        Some(n.parse::<f64>().ok()? / d.parse::<f64>().ok()?).filter(|r| r.is_finite() && *r > 0.0)
    };
    let fps = rate("avg_frame_rate").or_else(|| rate("r_frame_rate")).unwrap_or(FALLBACK_VIDEO_FPS).min(MAX_VIDEO_FPS);
    Ok(VideoInfo { width, height, duration, fps })
}

/// How to (re)start ffmpeg for one video.
struct Decoder {
    path: std::path::PathBuf,
    size: [usize; 2],
    fps: f64,
    duration: Option<f64>,
}

impl Decoder {
    /// Spawn ffmpeg streaming raw RGBA frames from `start` seconds to the end. No `-re`: the
    /// player thread does the pacing, which is what lets it pause (ffmpeg just blocks on the
    /// full pipe). The `fps` filter makes the output constant-rate, so frame N is at N / fps. It runs
    /// after `scale` so frames it duplicates (variable-rate sources) aren't scaled twice.
    fn spawn(&self, start: f64) -> Result<(Child, ChildStdout), String> {
        let [w, h] = self.size;
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
        if start > 0.0 {
            cmd.args(["-ss", &format!("{start:.3}")]);
        }
        let mut child = cmd
            .arg("-i")
            .arg(&self.path)
            .args(["-an", "-sn", "-dn", "-vf", &format!("scale={w}:{h},fps={}", self.fps)])
            .args(["-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            // Not piped: an unread stderr pipe could fill up and stall ffmpeg.
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| ffmpeg_error("ffmpeg", e))?;
        let stdout = child.stdout.take().expect("stdout is piped");
        Ok((child, stdout))
    }

    fn frame(&self, buf: &[u8]) -> ColorImage {
        ColorImage::from_rgba_unmultiplied(self.size, buf)
    }
}

fn open_video(path: &Path, ctx: &egui::Context) -> Result<Loaded, String> {
    let info = probe(path)?;
    let scale = (MAX_VIDEO_EDGE as f32 / info.width.max(info.height) as f32).min(1.0);
    // Even dimensions keep ffmpeg's scaler happy with chroma-subsampled sources.
    let even = |v: u32| ((v as f32 * scale) as u32 / 2 * 2).max(2) as usize;
    let decoder = Decoder {
        path: path.to_path_buf(),
        size: [even(info.width), even(info.height)],
        fps: info.fps,
        duration: info.duration,
    };

    // Read the first frame here so a broken file fails the load instead of showing nothing.
    let (mut child, mut stdout) = decoder.spawn(0.0)?;
    let mut buf = vec![0u8; decoder.size[0] * decoder.size[1] * 4];
    if stdout.read_exact(&mut buf).is_err() {
        let _ = child.kill();
        let _ = child.wait();
        return Err("ffmpeg couldn't decode the video".into());
    }
    let first = decoder.frame(&buf);

    let state = PlayerState {
        latest: None,
        position: 0.0,
        paused: false,
        generation: 0,
        seek_to: 0.0,
        queue: VecDeque::with_capacity(VIDEO_QUEUE),
        range: None,
        stop: false,
        child: Some(child),
        spare: None,
    };
    let shared = Arc::new((Mutex::new(state), Condvar::new()));
    let fps = decoder.fps;
    let reader_shared = Arc::clone(&shared);
    let segment = Segment { stdout, start: 0.0, read: 1 };
    std::thread::spawn(move || read_frames(&reader_shared, &decoder, segment, buf));
    let pacer_shared = Arc::clone(&shared);
    let ctx = ctx.clone();
    std::thread::spawn(move || pace(&pacer_shared, fps, &ctx));
    Ok(Loaded::Video { first, player: VideoPlayer { shared, duration: info.duration } })
}

/// One ffmpeg run being read: it started at video time `start` and `read` frames came out so far.
struct Segment {
    stdout: ChildStdout,
    start: f64,
    read: u64,
}

/// Decoded frames of a loop range, kept so later passes replay them instead of decoding again.
#[derive(Default)]
struct LoopCache {
    range: Option<(f64, f64)>,
    frames: Vec<Arc<ColorImage>>,
    /// Holds the whole range: frames are replayed from here, and ffmpeg isn't running.
    replaying: bool,
}

/// Reader thread: decodes frames into the queue, handling seeks and loops. Near the end of the
/// video or loop range it starts the next ffmpeg (at the loop start) ahead of time, so looping
/// doesn't stall on ffmpeg's startup and seek. A loop range that fits in `LOOP_CACHE_BYTES` is
/// recorded during one full pass and replayed from memory afterwards.
fn read_frames(shared: &(Mutex<PlayerState>, Condvar), decoder: &Decoder, segment: Segment, mut buf: Vec<u8>) {
    let (lock, wake) = shared;
    let frame_secs = 1.0 / decoder.fps;
    let frame_bytes = decoder.size[0] * decoder.size[1] * 4;
    let mut segment = Some(segment);
    let mut generation = 0;
    // Output of the ffmpeg in `PlayerState::spare`, and the time it starts at.
    let mut spare: Option<(ChildStdout, f64)> = None;
    let mut cache = LoopCache::default();
    // Index of the next frame to replay from `cache`.
    let mut replay = 0;
    let mut cue = Cue::Next;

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
        let (child, stdout) = decoder.spawn(at).ok()?;
        install(Some(child))?;
        Some(Segment { stdout, start: at, read: 0 })
    };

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
        if spare.as_ref().is_some_and(|&(_, at)| at != loop_start || cache.replaying) {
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
            if !at_end && seg.stdout.read_exact(&mut buf).is_ok() {
                seg.read += 1;
                // Recording the range: this run started at its start and nothing was missed.
                if let Some((a, _)) = cache.range
                    && seg.start == a
                    && cache.frames.len() as u64 + 1 == seg.read
                {
                    cache.frames.push(Arc::new(decoder.frame(&buf)));
                    (Arc::clone(cache.frames.last().unwrap()), time)
                } else {
                    (Arc::new(decoder.frame(&buf)), time)
                }
            } else if !at_end && seg.read == 0 {
                // A fresh ffmpeg produced nothing: seeked (or the loop starts) past the last
                // frame. Start over, or give up rather than respawn it in a tight loop.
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
                    Some((stdout, at)) => {
                        let child = lock.lock().unwrap().spare.take();
                        install(child).map(|()| Segment { stdout, start: at, read: 0 })
                    }
                    None => start(loop_start),
                };
                let Some(next) = next else { return };
                segment = Some(next);
                continue;
            }
        };
        let end = range.map(|(_, b)| b).or(decoder.duration);
        if !cache.replaying
            && spare.is_none()
            && end.is_some_and(|end| end - time < PRESPAWN_SECS)
            && let Ok((child, stdout)) = decoder.spawn(loop_start)
        {
            let mut state = lock.lock().unwrap();
            kill(state.spare.replace(child));
            spare = Some((stdout, loop_start));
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

/// Pacer thread: publishes queued frames when they're due, against a wall-clock anchor.
fn pace(shared: &(Mutex<PlayerState>, Condvar), fps: f64, ctx: &egui::Context) {
    let (lock, wake) = shared;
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
        } else if state.paused {
            was_paused = true;
            state = wake.wait(state).unwrap();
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
        published = now;
        drop(state);
        ctx.request_repaint();
        state = lock.lock().unwrap();
    }
}
