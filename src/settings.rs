//! App settings, stored as JSON in the user's config folder (e.g. `~/.config/kinetiqa/settings.json`).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Where every board is saved to and opened from.
    pub boards_dir: PathBuf,
    /// Keep the top toolbar visible instead of auto-hiding it.
    pub always_show_toolbar: bool,
    /// Largest edge (in pixels) videos are decoded at. Videos bigger than this are compressed once
    /// to a cached copy of this size, which is what plays.
    pub video_max_edge: u32,
    /// ffmpeg binary used to make the compressed copies, if not the one on PATH. Useful when the
    /// system ffmpeg's NVENC needs a newer NVIDIA driver than the GPU supports.
    pub compress_ffmpeg: Option<PathBuf>,
}

/// The `video_max_edge` choices offered in the settings, with their labels.
pub const VIDEO_SIZES: &[(u32, &str)] = &[(1920, "1080p"), (1280, "720p"), (854, "480p")];

impl Default for Settings {
    fn default() -> Self {
        Self { boards_dir: default_boards_dir(), always_show_toolbar: false, video_max_edge: 1280, compress_ffmpeg: None }
    }
}

impl Settings {
    /// Saved settings, or the defaults if there are none (or they can't be read).
    pub fn load() -> Self {
        config_file()
            .and_then(|file| std::fs::read_to_string(file).ok())
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) -> Result<(), String> {
        let file = config_file().ok_or("no config folder found")?;
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(file, json).map_err(|e| e.to_string())
    }
}

/// `~/Kinetiqa` (or `Kinetiqa` in the working directory if there's no home folder).
pub fn default_boards_dir() -> PathBuf {
    home_dir().unwrap_or_default().join("Kinetiqa")
}

fn env_dir(var: &str) -> Option<PathBuf> {
    std::env::var_os(var).filter(|v| !v.is_empty()).map(PathBuf::from)
}

fn home_dir() -> Option<PathBuf> {
    if cfg!(windows) { env_dir("USERPROFILE") } else { env_dir("HOME") }
}

fn config_file() -> Option<PathBuf> {
    let dir = if cfg!(windows) {
        env_dir("APPDATA")?
    } else if cfg!(target_os = "macos") {
        home_dir()?.join("Library/Application Support")
    } else {
        env_dir("XDG_CONFIG_HOME").or_else(|| Some(home_dir()?.join(".config")))?
    };
    Some(dir.join("kinetiqa").join("settings.json"))
}

/// Folder for the compressed copies of large videos (e.g. `~/.cache/kinetiqa/videos`).
pub fn cache_dir() -> Option<PathBuf> {
    let dir = if cfg!(windows) {
        env_dir("LOCALAPPDATA")?
    } else if cfg!(target_os = "macos") {
        home_dir()?.join("Library/Caches")
    } else {
        env_dir("XDG_CACHE_HOME").or_else(|| Some(home_dir()?.join(".cache")))?
    };
    Some(dir.join("kinetiqa").join("videos"))
}
