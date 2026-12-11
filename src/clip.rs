//! Saving a video's loop section as its own file. The clip is cut from the original video, not
//! the compressed copy, at the original size, and encoded with NVENC like the copies. Audio is
//! kept, re-encoded to AAC.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::proxy;

/// One save, from start until its result has been on screen for `SHOW_DONE`.
#[derive(Clone)]
pub struct Export {
    id: usize,
    /// File name of the clip being written.
    pub name: String,
    /// How far the encode is, 0 to 1.
    pub fraction: f32,
    /// When it finished, or `None` while running. Failed saves leave the list and go to
    /// [`take_errors`] instead.
    pub finished: Option<Instant>,
}

/// How long a finished save stays listed.
const SHOW_DONE: Duration = Duration::from_secs(4);

static EXPORTS: Mutex<Vec<Export>> = Mutex::new(Vec::new());
static ERRORS: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// The ffmpegs writing clips, kept here so `shutdown` can kill them.
static RUNNING: Mutex<Vec<(usize, Child)>> = Mutex::new(Vec::new());
static SHUTDOWN: AtomicBool = AtomicBool::new(false);
static HAS_EXPORTS: AtomicBool = AtomicBool::new(false);
static HAS_ERRORS: AtomicBool = AtomicBool::new(false);
static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

/// Saves running or recently finished, oldest first. Drops the ones finished over `SHOW_DONE` ago.
pub fn exports() -> Vec<Export> {
    if !HAS_EXPORTS.load(Ordering::Acquire) {
        return Vec::new();
    }
    let mut exports = EXPORTS.lock().unwrap();
    exports.retain(|e| e.finished.is_none_or(|at| at.elapsed() < SHOW_DONE));
    if exports.is_empty() {
        HAS_EXPORTS.store(false, Ordering::Release);
    }
    exports.clone()
}

/// Why saves failed since the last call.
pub fn take_errors() -> Vec<String> {
    if !HAS_ERRORS.swap(false, Ordering::AcqRel) {
        return Vec::new();
    }
    std::mem::take(&mut ERRORS.lock().unwrap())
}

/// Write `start..end` (seconds) of `src` to `dst`, in a background thread. It shows in
/// [`exports`] while running, and in [`take_errors`] if it fails.
pub fn save(src: PathBuf, dst: PathBuf, start: f64, end: f64) {
    let name = dst.file_name().unwrap_or(dst.as_os_str()).to_string_lossy().into_owned();
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    EXPORTS.lock().unwrap().push(Export { id, name: name.clone(), fraction: 0.0, finished: None });
    HAS_EXPORTS.store(true, Ordering::Release);
    std::thread::spawn(move || {
        let result = run(id, &src, &dst, start, end, &name);
        let mut exports = EXPORTS.lock().unwrap();
        match result {
            Ok(()) => {
                if let Some(export) = exports.iter_mut().find(|e| e.id == id) {
                    export.finished = Some(Instant::now());
                }
            }
            Err(e) => {
                exports.retain(|x| x.id != id);
                if exports.is_empty() {
                    HAS_EXPORTS.store(false, Ordering::Release);
                }
                if !SHUTDOWN.load(Ordering::Relaxed) {
                    ERRORS.lock().unwrap().push(format!("Couldn't save {name}: {e}"));
                    HAS_ERRORS.store(true, Ordering::Release);
                }
            }
        }
    });
}

fn set_fraction(id: usize, fraction: f32) {
    if let Some(export) = EXPORTS.lock().unwrap().iter_mut().find(|e| e.id == id) {
        export.fraction = fraction;
    }
}

fn run(id: usize, src: &Path, dst: &Path, start: f64, end: f64, name: &str) -> Result<(), String> {
    if !proxy::nvenc_works() {
        return Err("NVENC isn't available".into());
    }
    // Written beside the target and renamed when done, so a failed or killed save leaves no
    // half-written file under the chosen name.
    let part = dst.with_file_name(format!(".{name}.part"));
    // ffmpeg applies a rotation with a CPU filter. With frames on the GPU it drops the rotation
    // instead of failing, so rotated videos skip straight to CPU decoding.
    let attempts: &[bool] = if rotated(src) { &[false] } else { &[true, false] };
    for &gpu_decode in attempts {
        if SHUTDOWN.load(Ordering::Relaxed) {
            break;
        }
        if encode(id, src, &part, start, end, gpu_decode)? {
            return std::fs::rename(&part, dst).map_err(|e| {
                let _ = std::fs::remove_file(&part);
                e.to_string()
            });
        }
        let _ = std::fs::remove_file(&part);
        if gpu_decode && !SHUTDOWN.load(Ordering::Relaxed) {
            eprintln!("The GPU couldn't decode {}, retrying with CPU decoding", src.display());
        }
    }
    Err("ffmpeg couldn't encode the clip with NVENC".into())
}

/// Whether `src`'s video stream has a rotation tag. Unknown counts as rotated, the safe side.
fn rotated(src: &Path) -> bool {
    let Ok(out) = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream_side_data=rotation", "-of", "csv=p=0"])
        .arg(src)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    else {
        return true;
    };
    let text = String::from_utf8_lossy(&out.stdout);
    !out.status.success() || text.split(|c: char| !c.is_ascii_digit() && c != '-').any(|n| n.parse::<i32>().is_ok_and(|r| r % 360 != 0))
}

/// Run one ffmpeg writing the clip to `part`. Returns whether it succeeded.
fn encode(id: usize, src: &Path, part: &Path, start: f64, end: f64, gpu_decode: bool) -> Result<bool, String> {
    let length = end - start;
    // Without `-hwaccel_output_format cuda` frames would be copied back to system memory, so the
    // GPU attempt keeps them on the GPU from decoder to encoder. It fails on 10-bit videos
    // (H.264 NVENC is 8-bit only) and codecs NVDEC can't decode, hence the retry.
    let hwaccel: &[&str] = if gpu_decode { &["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"] } else { &[] };
    let pix_fmt: &[&str] = if gpu_decode { &[] } else { &["-pix_fmt", "yuv420p"] };
    let mut child = Command::new(proxy::ffmpeg())
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-nostats", "-progress", "pipe:1", "-y"])
        .args(hwaccel)
        // Before `-i`, so ffmpeg seeks the input; with re-encoding the cut is still frame-exact.
        .args(["-ss", &format!("{start:.3}")])
        .arg("-i")
        .arg(src)
        .args(["-t", &format!("{length:.3}")])
        .args(["-map", "0:v:0", "-map", "0:a:0?", "-sn", "-dn"])
        .args(["-c:v", "h264_nvenc", "-preset", "p6", "-rc", "vbr", "-cq", "18", "-b:v", "0"])
        .args(pix_fmt)
        .args(["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-f", "mp4"])
        .arg(part)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        // Same as the copies: the GPU attempt's errors are noise, the CPU attempt's are shown.
        .stderr(if gpu_decode { Stdio::null() } else { Stdio::inherit() })
        .spawn()
        .map_err(|e| format!("ffmpeg: {e}"))?;
    let stdout = child.stdout.take().expect("stdout is piped");
    set_fraction(id, 0.0);
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if let Some(us) = line.strip_prefix("out_time_us=").and_then(|v| v.parse::<f64>().ok()) {
                set_fraction(id, (us / 1e6 / length).clamp(0.0, 1.0) as f32);
            }
        }
    });
    RUNNING.lock().unwrap().push((id, child));
    // Polled, so `shutdown` can take the child and kill it meanwhile.
    Ok(loop {
        {
            let mut running = RUNNING.lock().unwrap();
            let Some(i) = running.iter().position(|(r, _)| *r == id) else { break false };
            match running[i].1.try_wait() {
                Ok(None) => {}
                Ok(Some(status)) => {
                    running.remove(i);
                    break status.success();
                }
                Err(_) => {
                    running.remove(i);
                    break false;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(15));
    })
}

/// Kill every running save. Called when the app closes. The half-written files are removed by
/// the save threads, if they get to run before the process ends.
pub fn shutdown() {
    SHUTDOWN.store(true, Ordering::Relaxed);
    for (_, mut child) in RUNNING.lock().unwrap().drain(..) {
        let _ = child.kill();
        let _ = child.wait();
    }
}
