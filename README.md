# Kinetiqa

**A desktop moodboard app, written in Rust.**

![Kinetiqa board with a playing video, an image and flowchart shapes connected by arrows](docs/screenshot.png)

Drop images, animated GIFs and videos onto an infinite board, then pan, zoom, move and resize
them. Add shapes, connect them with arrows, and type inside them. Boards save to files and can be
reopened later.

## Features

- Videos play on the board through ffmpeg, with play/pause and seeking. On NVIDIA GPUs, NVDEC decodes them, and the board converts the frames to RGB in a shader. Other machines decode on the CPU.
- Videos larger than the max resolution in Settings are compressed once to a cached copy, and the board plays that copy. The copy is encoded on an NVIDIA GPU with NVENC. While copies are being made, every video is paused and a screen over the whole window shows the progress. If the copy can't be made, for example without a working NVENC, the video shows as broken and doesn't play.
- Right-click a video to loop a section of it. "Save loop as video" cuts that section from the original file, at full size and with its audio, and encodes it with NVENC.
- Media loads on background threads, so the interface never freezes.
- Flowchart shapes and arrows, with text you can type inside them.
- Turn any item by 90°: press R (Shift+R turns it the other way), or right-click it and pick "Rotate right" or "Rotate left". Text inside shapes stays upright, and boards save the rotation.

## Building

You need [Rust](https://rustup.rs) and ffmpeg installed.

```sh
cargo run --release
```

### Using a separate ffmpeg for compression

Each ffmpeg release needs a minimum NVIDIA driver for NVENC. ffmpeg 9 needs driver 610 or newer, and older GPUs such as Pascal cards stop at driver 580. On those, NVENC fails, so no copies are made, large videos show as broken, and loops can't be saved. To get NVENC back, download an older static build, for example `ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz` from [FFmpeg-Builds](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases), and point Kinetiqa at its `ffmpeg` in `~/.config/kinetiqa/settings.json`:

```json
"compress_ffmpeg": "/home/you/.local/bin/ffmpeg-8.1"
```

Kinetiqa uses that binary only to make the compressed copies. Playback still uses the ffmpeg on PATH. Kinetiqa prints which encoder it picked on the first compression.
