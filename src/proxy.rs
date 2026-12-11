//! Compressed copies of large videos. Decoding a 4K video in real time is expensive even when
//! it's shown at 720p, so each video bigger than the chosen size is transcoded once, in the
//! background, to a small H.264 file in the cache folder. Playback then decodes that file.
//! The encode runs on an NVIDIA GPU with NVENC. Without a working NVENC no copies are made and
//! those videos show as broken instead of playing. The source is decoded and scaled on the GPU
//! too when it can be (NVDEC and `scale_cuda`); otherwise ffmpeg decodes it on the CPU.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::settings;

/// Held for a whole transcode, so only one encoder runs at a time.
static TURN: Mutex<()> = Mutex::new(());
/// The ffmpeg doing the current transcode, kept here so `shutdown` can kill it.
static RUNNING: Mutex<Option<Child>> = Mutex::new(None);
static SHUTDOWN: AtomicBool = AtomicBool::new(false);
/// Fast lock-free check for whether any transcode is queued or running.
static BUSY: AtomicBool = AtomicBool::new(false);
/// The ffmpeg that makes the copies, from the settings. Unset means the one on PATH.
static FFMPEG: OnceLock<PathBuf> = OnceLock::new();
/// Whether that ffmpeg can encode with NVENC, tested on the first transcode.
static NVENC: OnceLock<bool> = OnceLock::new();

/// Transcodes queued or running, for the loading screen. Reset once the queue empties.
static PROGRESS: Mutex<Progress> = Mutex::new(Progress { total: 0, done: 0, current: None, fraction: None });

/// The state of the compression queue, as the loading screen shows it.
#[derive(Clone)]
pub struct Progress {
    /// Transcodes asked for since the queue was last empty, and how many of them finished.
    pub total: usize,
    pub done: usize,
    /// File name of the source being transcoded.
    pub current: Option<String>,
    /// How far the current transcode is, 0 to 1, if the source's length is known.
    pub fraction: Option<f32>,
}

/// The compression queue, if anything is queued or running.
pub fn progress() -> Option<Progress> {
    if !BUSY.load(Ordering::Acquire) {
        return None;
    }
    let progress = PROGRESS.lock().unwrap();
    (progress.done < progress.total).then(|| progress.clone())
}

/// Whether a transcode is queued or running. Videos hold playback meanwhile.
pub fn busy() -> bool {
    BUSY.load(Ordering::Relaxed)
}

/// Counts one transcode in `PROGRESS` while alive.
struct Job;

impl Job {
    fn new() -> Self {
        let mut progress = PROGRESS.lock().unwrap();
        if progress.done >= progress.total {
            *progress = Progress { total: 0, done: 0, current: None, fraction: None };
        }
        progress.total += 1;
        BUSY.store(true, Ordering::Release);
        Job
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        let mut progress = PROGRESS.lock().unwrap();
        progress.done += 1;
        progress.current = None;
        progress.fraction = None;
        if progress.done >= progress.total {
            BUSY.store(false, Ordering::Release);
        }
    }
}

/// Suffix of a copy still being written. Renamed to `.mp4` once ffmpeg finishes.
const PART: &str = ".part.mp4";

/// Use `path` to make the copies instead of the ffmpeg on PATH. Call once, before any transcode.
/// A path that isn't a file is ignored.
pub fn set_ffmpeg(path: Option<PathBuf>) {
    match path {
        Some(path) if path.is_file() => {
            let _ = FFMPEG.set(path);
        }
        Some(path) => eprintln!("compress_ffmpeg {} isn't a file, using the ffmpeg on PATH", path.display()),
        None => {}
    }
}

pub fn ffmpeg() -> &'static Path {
    FFMPEG.get().map_or(Path::new("ffmpeg"), PathBuf::as_path)
}

/// NVENC codec options. `p1` is NVENC's fastest preset; with constant-quality VBR (`-cq 23`),
/// visual quality for board playback proxies stays crisp while transcoding ~1.7× faster than `p4`.
const NVENC_ARGS: &[&str] = &["-c:v", "h264_nvenc", "-preset", "p1", "-rc", "vbr", "-cq", "23", "-b:v", "0"];

/// Encode a few frames of a blank test video with NVENC. ffmpeg builds often include NVENC
/// even when the machine has no NVIDIA GPU, or a driver too old for that build, so this is the
/// only reliable check. It fails in well under a second on machines without NVENC.
pub fn nvenc_works() -> bool {
    *NVENC.get_or_init(|| {
        let ok = Command::new(ffmpeg())
            .args(["-hide_banner", "-loglevel", "error", "-nostdin"])
            .args(["-f", "lavfi", "-i", "color=black:s=256x256:d=0.1", "-vf", "format=yuv420p"])
            .args(NVENC_ARGS)
            .args(["-f", "null", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            // Inherited, so ffmpeg's reason for failing shows in the console.
            .stderr(Stdio::inherit())
            .status()
            .is_ok_and(|s| s.success());
        if ok {
            eprintln!("Encoding videos with NVENC ({})", ffmpeg().display());
        } else {
            eprintln!("NVENC doesn't work with {}, videos won't be compressed and loops can't be saved", ffmpeg().display());
        }
        ok
    })
}

/// Where the copy of `path` at `max_edge` lives. The name hashes the source's path, length and
/// modification time with the size, so an edited source or a new size gets a new copy. Rust may
/// change `DefaultHasher` between releases; that only means copies get made again.
pub fn target(path: &Path, max_edge: u32) -> Option<PathBuf> {
    let meta = std::fs::metadata(path).ok()?;
    let mut hasher = DefaultHasher::new();
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()).hash(&mut hasher);
    meta.len().hash(&mut hasher);
    meta.modified().ok().hash(&mut hasher);
    max_edge.hash(&mut hasher);
    Some(settings::cache_dir()?.join(format!("{:016x}.mp4", hasher.finish())))
}

/// The finished copy of `path` at `max_edge`, if there is one.
pub fn cached(path: &Path, max_edge: u32) -> Option<PathBuf> {
    target(path, max_edge).filter(|p| p.is_file())
}

/// Transcode `src` (`duration` seconds long, if known) to `dst` at `size` (even dimensions) and
/// `fps`. Waits for any other transcode to finish first; if `wanted` then says the copy is no
/// longer needed, or the app is closing, nothing is made and this returns `Ok(false)`. Counts in
/// [`progress`] from the call until it returns. Blocking: call from a background thread.
pub fn make(src: &Path, dst: &Path, size: [usize; 2], fps: f64, duration: Option<f64>, rotated: bool, wanted: impl Fn() -> bool) -> Result<bool, String> {
    let _job = Job::new();
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    if dst.is_file() {
        return Ok(true); // made meanwhile, for another item showing the same file
    }
    if SHUTDOWN.load(Ordering::Relaxed) || !wanted() {
        return Ok(false);
    }
    if let Some(dir) = dst.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    if !nvenc_works() {
        return Err("NVENC isn't available".into());
    }
    let part = dst.with_extension(&PART[1..]);
    PROGRESS.lock().unwrap().current = Some(src.file_name().unwrap_or(src.as_os_str()).to_string_lossy().into_owned());
    // Rotated videos require ffmpeg's CPU rotation filter, so skip the doomed GPU-decode attempt.
    let attempts: &[bool] = if rotated { &[false] } else { &[true, false] };
    for &gpu_decode in attempts {
        if SHUTDOWN.load(Ordering::Relaxed) || !wanted() {
            return Ok(false);
        }
        if transcode(src, &part, size, fps, duration, gpu_decode)? && std::fs::rename(&part, dst).is_ok() {
            return Ok(true);
        }
        let _ = std::fs::remove_file(&part);
        if gpu_decode && !SHUTDOWN.load(Ordering::Relaxed) {
            // E.g. a codec NVDEC can't decode, such as AV1 on older GPUs, or a rotated video,
            // whose rotation ffmpeg applies with a CPU-only filter.
            eprintln!("The GPU couldn't decode {}, retrying with CPU decoding", src.display());
        }
    }
    if SHUTDOWN.load(Ordering::Relaxed) {
        Ok(false)
    } else {
        Err("ffmpeg couldn't compress the video with NVENC".into())
    }
}

/// Run one ffmpeg writing `src` to `part` with NVENC. With `gpu_decode`, decoding and scaling run
/// on the GPU as well, and frames never pass through system memory. Returns whether it succeeded.
fn transcode(src: &Path, part: &Path, size: [usize; 2], fps: f64, duration: Option<f64>, gpu_decode: bool) -> Result<bool, String> {
    let [w, h] = size;
    // A keyframe every second keeps seeking and loop restarts cheap.
    let gop = (fps.round() as u32).max(1).to_string();
    // Rotation and non-square pixels are applied here, so the copy plays as-is.
    let (hwaccel, filters): (&[&str], String) = if gpu_decode {
        (&["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"], format!("scale_cuda={w}:{h}:format=nv12:interp_algo=bilinear,setsar=1,fps={fps}"))
    } else {
        (&[], format!("scale={w}:{h}:flags=fast_bilinear,setsar=1,fps={fps},format=yuv420p"))
    };
    let mut child = Command::new(ffmpeg())
        // `-progress` writes `key=value` lines to stdout, among them the output time so far.
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-nostats", "-progress", "pipe:1", "-y"])
        .args(hwaccel)
        .arg("-i")
        .arg(src)
        .args(["-an", "-sn", "-dn", "-vf", &filters])
        .args(NVENC_ARGS)
        .args(["-g", &gop, "-movflags", "+faststart", "-f", "mp4"])
        .arg(part)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        // Inherited, so ffmpeg's errors show in the console. `-loglevel error` keeps it quiet
        // otherwise. The GPU-decode attempt stays silent: when it fails, ffmpeg lists every pixel
        // format it tried, and `make` already says it's retrying.
        .stderr(if gpu_decode { Stdio::null() } else { Stdio::inherit() })
        .spawn()
        .map_err(|e| format!("ffmpeg: {e}"))?;
    let stdout = child.stdout.take().expect("stdout is piped");
    PROGRESS.lock().unwrap().fraction = duration.map(|_| 0.0);
    // Ends when ffmpeg exits and closes the pipe.
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if let (Some(total), Some(us)) = (duration, line.strip_prefix("out_time_us=").and_then(|v| v.parse::<f64>().ok())) {
                PROGRESS.lock().unwrap().fraction = Some((us / 1e6 / total).clamp(0.0, 1.0) as f32);
            }
        }
    });
    *RUNNING.lock().unwrap() = Some(child);
    // Polled rather than waited on, so `shutdown` can take the child and kill it meanwhile.
    Ok(loop {
        {
            let mut running = RUNNING.lock().unwrap();
            let Some(child) = running.as_mut() else { break false };
            match child.try_wait() {
                Ok(None) => {}
                Ok(Some(status)) => {
                    running.take();
                    break status.success();
                }
                Err(_) => {
                    running.take();
                    break false;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(15));
    })
}

/// Kill the running transcode and start no more. Called when the app closes.
pub fn shutdown() {
    SHUTDOWN.store(true, Ordering::Relaxed);
    if let Some(mut child) = RUNNING.lock().unwrap().take() {
        let _ = child.kill();
        let _ = child.wait();
    }
}

fn entries() -> Vec<(PathBuf, u64)> {
    let Some(dir) = settings::cache_dir() else { return Vec::new() };
    let Ok(read) = std::fs::read_dir(dir) else { return Vec::new() };
    read.flatten()
        .filter_map(|e| Some((e.path(), e.metadata().ok().filter(|m| m.is_file())?.len())))
        .filter(|(p, _)| p.extension().is_some_and(|x| x == "mp4"))
        .collect()
}

fn is_part(path: &Path) -> bool {
    path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(PART))
}

/// Bytes used by the cache folder.
pub fn cache_size() -> u64 {
    entries().iter().map(|(_, len)| len).sum()
}

/// Delete every finished copy. Copies being written, and ones the OS won't delete while in use,
/// are left alone.
pub fn clear_cache() {
    for (path, _) in entries() {
        if !is_part(&path) {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Delete copies left half-written by a previous run that was killed mid-transcode.
pub fn remove_leftovers() {
    for (path, _) in entries() {
        if is_part(&path) {
            let _ = std::fs::remove_file(path);
        }
    }
}
