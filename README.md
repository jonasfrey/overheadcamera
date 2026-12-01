# Overhead Camera

**Draw on paper. Get a clean digital copy, instantly.**

![Overhead Camera: the live camera view on the left with the sheet marked, the straightened, cleaned-up page on the right](docs/screenshot.png)

Pen and paper are still the fastest way to think something through. Getting the sketch onto your computer is the
annoying part: a phone photo comes out skewed, shadowed and grainy, and a scanner interrupts your flow every time.

Overhead Camera turns a webcam above your desk, or the phone in your pocket, into a live scanner. Show it once where
your sheet lies, then simply keep drawing. On screen you see your page as if it had just come out of a scanner: flat,
sharp, evenly lit, and updated with every line you add. When you like what you see, one key press saves it.

### Why you'll like it

- **It's live.** No scan button, no waiting. The digital copy grows while you draw.
- **Flat and true to size.** The camera may look at the desk at an angle; the page is straightened and keeps its real
  proportions. An A4 sheet stays A4.
- **Better than the camera itself.** Many frames are combined into one to remove the grain of cheap webcams, shadows
  and yellowish light are evened out, and pencil lines become crisp with one click.
- **Uses what you already have.** An ordinary USB webcam works, and so does your smartphone over Wi‑Fi.
- **Ready to share.** Save or copy with a single shortcut and paste the sketch into a document, a chat or a slide, or
  hand it straight to an AI assistant such as Claude or ChatGPT to discuss it or build on it.
- **Private and free.** Everything runs on your own computer. No account, no cloud, no subscription,
  and the code is open source. The optional AI redraw and description only send the result to an
  online service when you switch them on, and the redraw can run on your own machine instead.

### Made for

Designers and engineers who think on paper, teachers and students working through a problem by hand, makers planning
their next build, and anyone who would rather show their sketch to an AI than describe it in words.

### Three steps

1. Point a camera down at your desk.
2. Right-click the four corners of your sheet in the camera picture, or let the app find the sheet for you.
3. Draw. Press **Ctrl+S** whenever you want to keep a copy.

Overhead Camera runs on Linux.

---

## Getting started

You need:

- **Linux** with a desktop. Windows and macOS are not supported (the app talks to cameras through Linux's V4L2).
- **A camera:** a USB webcam mounted above the desk, or a phone (see [Using a phone](#using-a-phone-as-the-camera)).
- **Rust** to build the app, installed with [rustup](https://rustup.rs), and a C/C++ compiler (on Ubuntu:
  `sudo apt install build-essential`).

Then:

```sh
git clone https://github.com/jonasfrey/overheadcamera.git
cd overheadcamera
cargo run --release
```

The first start adds the app to the app menu, so from then on you can also start it by pressing Super and typing
*overhead*. That entry starts the program in `target/`; to have a copy that stays put, and the command
`overheadcamera`, install it:

```sh
./install.sh               # run it again to update
./install.sh --uninstall   # settings and sketches are kept
```

This puts the program into `~/.local/bin`, an entry into `~/.local/share/applications` and the icon into
`~/.local/share/icons`, replacing the entry the first start added. No root rights are needed.

To have the app open whenever you log in, tick *Start when I log in* under *Startup* in the app. This adds
`~/.config/autostart/overheadcamera.desktop`. It starts the program you ticked it in; `./install.sh` points it at the
installed one.

### Tips for a good picture

- Mount the camera as high and as straight above the sheet as you can. Any angle gets corrected, but a steeper view
  keeps lines sharper across the whole page.
- Bright, even light helps most. Soft shadows are removed by *Even out lighting*; hard shadows of your hand are not.
- Under *Camera settings*, switch exposure and white balance to manual so the image doesn't keep readjusting while your
  hand moves in and out of view.
- The *Sheet & crop* section shows the output size and its resolution in dpi. Around 150 dpi or more gives clean
  results.

### Using a phone as the camera

Any phone app that streams the camera as RTSP with H.264 video works. Tested with *IP Camera* by ShenYao on a Huawei
phone; [phoneascmaera/huawei_rtsp_setup.md](phoneascmaera/huawei_rtsp_setup.md) lists the settings.

Nothing extra has to be installed on the computer: the stream is received and decoded by the app itself.

1. Start the RTSP server in the phone app (phone and computer in the same Wi‑Fi).
2. In Overhead Camera, pick *Phone / network stream (RTSP)* as the camera, enter the URL, username and password shown
   in the phone app, and press *Connect*.

The phone's address changes with the network (hotspot, office, home). Every URL you connect to is saved with its login:
pick it again from the arrow next to the URL field instead of retyping it, and remove old ones with its *×*.

If the phone is off or the stream drops, the app keeps retrying every few seconds and continues as soon as the phone
streams again. Exposure and focus are set in the phone app.

When the picture falls more than half a second behind the phone, e.g. after a Wi-Fi dropout or because the computer
decodes slower than the phone sends, the app skips ahead to the next key frame instead of slowly catching up. Set the
phone app's key frame interval to 1–2 seconds if it has one: the shorter it is, the sooner the picture is live again.
For drawing, 15 fps is plenty and halves the work of decoding.

---

## Usage in detail

1. **Camera**: pick the device and mode (highest resolution is the default). Under *Camera settings* you can switch
   exposure and white balance to manual for a stable image. Changed values are remembered per camera and re-applied
   on start. The buttons above the camera image turn it (*Rotate 90°*), e.g. when the camera looks at the desk from
   the other side, or *Mirror* it for a camera that delivers mirrored pictures. The corners stay on the sheet and
   the result turns with the camera image, so rotating gives you a turned page and mirroring a mirrored one. The
   turn is remembered per camera.
2. **Sheet & crop**: right-click the four paper corners in the camera view, in any order; the first right-click
   starts a new outline, Esc cancels it. Or press *Detect sheet* for a bright sheet on a darker desk. Drag the corner
   handles (TL, TR, BR, BL) to adjust them, or click a handle and use the arrow keys for pixel-precise placement
   (Shift = 10 px); a loupe shows the magnified corner. Drag inside the outline to move it as a whole; its size in
   camera pixels is shown in its middle. The blue edge becomes the top of the output.
   *Rotate result 90°* / *Mirror result* change the orientation of the result. The paper format (A3–A6, US Letter, square, custom, or free from the
   corners; A4 by default) fixes the aspect ratio so the result isn't stretched.
3. **Noise reduction**: consecutive frames are averaged (temporal stacking). After the first *N* frames this turns into
   a running average, so new strokes keep appearing while you draw.
4. **Enhancement**: *Even out lighting* divides by an estimate of the bare paper brightness (removes shadows,
   vignetting, color casts), then black/white point, gamma, saturation, sharpening, and grayscale / black & white
   modes. Presets: *Natural*, *Scan*, *Pencil*, *Line art*.
5. **Export**: *Save* above the result (or Ctrl+S) writes `sketch_<timestamp>.png` into the export folder
   (`~/Pictures/overheadcamera` by default); *Copy* (or Ctrl+C) puts the result on the clipboard. The camera image has
   its own *Save* (`camera_<timestamp>.png`, full resolution) and *Copy*. *Freeze* (F) stops taking new frames, e.g.
   to tune the enhancement on a fixed image.

**Zoom**: scroll over the camera or the result view to zoom in around the pointer, drag to pan (in the camera view
outside the outline, or with the middle button), and double-click to see the whole image again. While zoomed in, a minimap in the corner shows where you are; click or drag in it to move
there. Zoomed-in views show the full resolution of the camera and of the result. In *Side by side*, drag the line
between the two images to give one of them more room; double-click it to center it again.

### Sharing with AI assistants

Every save also overwrites `latest.png` in the export folder with the saved image, scaled to at most 1568 px (AI models scale larger images
down anyway, and a smaller file uploads faster). To show your newest sketch to a coding agent such as Claude Code or
Codex, press Ctrl+S and tell it:

```
look at ~/Pictures/overheadcamera/latest.png
```

### Redraw and describe with AI (optional, online)

Two toggles above the result send the current result to an online model and show its answer over the result:

- **Image-to-image** redraws the sketch with an image model ([fal.ai](https://fal.ai), Google's
  *nano-banana-2.1* by default). By default it is restyled as a Leonardo da Vinci notebook drawing, with the
  composition and all handwriting kept. The redrawn image lies over your result; the *Opacity* slider below the
  buttons blends between the two.
- **Image-to-text** asks a vision model ([DeepSeek](https://platform.deepseek.com), *deepseek-flash* by default)
  about the sketch. Its answer appears in a box over the result, ready to select or copy.

Each time you switch one on, it runs again on the current result; switching it off hides the answer. While a
request runs, a box in the middle of the result shows its progress and a *Cancel* button.

Every successful run is kept in the export folder, in a folder named after its start time and mode, e.g.
`2026-11-03_18_30_05_image-to-image`. It holds the image exactly as it was sent (`input.jpg`), the prompt
(`prompt.txt`) and the answer (`output.png` or `output.txt`).

Under *Inference* on the left, enter the API key of each service (or set `FAL_KEY` and `DEEPSEEK_API_KEY` before
starting the app), and change the prompt, the model or the output resolution. Both services charge per request.

#### Redraw on your own computer (local model)

Image-to-image can also run offline with a Stable Diffusion model on your own machine: under *Inference*, set *Run*
to *Local (Python, SDXL-Turbo)* and switch *Image-to-image* on. Nothing else to install by hand: the first run

1. creates a Python environment of the app's own in `~/.local/share/overheadcamera/venv` (needs Python 3; on Debian
   or Ubuntu also the `python3-venv` package),
2. installs PyTorch, [diffusers](https://github.com/huggingface/diffusers) and friends into it (a few GB; without an
   NVIDIA driver the much smaller CPU-only PyTorch), and
3. downloads [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo) (about 7 GB) into the Hugging Face cache.

The progress of each step shows in the box over the result. Later runs only wait for the model to load, once per
session: the app keeps a small Python worker (`local_img2img.py`, written to `~/.cache/overheadcamera/`) running with
the model in memory. With an NVIDIA GPU a redraw takes a few seconds; on a CPU, minutes. Nothing leaves your
computer.

The environment is created with `python3`; a bare command name in the *Python* field, such as `python3.11`, uses
that interpreter instead. If you'd rather use a Python of your own that already has the packages (`pip install torch
diffusers transformers accelerate pillow`), enter the path of its interpreter, e.g. `~/venvs/sd/bin/python`; the app
installs nothing into it. *Delete Python environment* removes the app's own environment, e.g. to reinstall after a
graphics driver change.

The other settings: *Model* (any diffusers image-to-image model id or local folder), *Device* (`auto`, `cuda`, `mps`
or `cpu`), *Size* (the long side the model works at; 512 px for SDXL-Turbo), *Strength* (how far the redrawn image
may depart from your sketch), *Steps*, *Seed* and a short prompt of its own (Stable Diffusion reads only the first 77
tokens). The local model restyles the drawing more freely than the online one and doesn't preserve handwriting; a low
strength keeps more of the original. *Stop local model* ends the Python process and frees its memory.

Runs are saved like the online ones, and *Opacity* and the orientation buttons work the same way.

### Settings

Corners and all settings are saved on exit in `~/.local/share/overheadcamera/app.ron`. Corners are kept per source, so
switching between the overhead camera and the phone restores each one's crop. The stream password and the API keys
are stored there in plain text. The local model's Python environment lives next to it in `venv`.

---

## Under the hood

Rust + [egui](https://github.com/emilk/egui) (eframe). Cameras are read directly through V4L2 (MJPEG and YUYV); the
phone stream is received with [retina](https://github.com/scottlamb/retina) (RTSP) and decoded with
[OpenH264](https://github.com/cisco/openh264), which cargo builds from source along with the app. Its SIMD code
needs the assembler nasm; `.cargo/nasm.sh` uses the system's, or else builds nasm once into `~/.cache/overheadcamera`
(this needs internet on the first build; without, OpenH264 is built without it and decodes about a third slower). Decoding,
stacking and the perspective correction + enhancement each run on their own threads, so the interface stays smooth
even with 4K input.

| file | purpose |
|---|---|
| `src/main.rs` | window setup |
| `src/autostart.rs` | start at login (XDG autostart entry) |
| `src/menu.rs` | app menu entry, added on the first start |
| `src/app.rs` | egui UI |
| `src/camera.rs` | device/mode discovery, capture thread, camera controls |
| `src/rtsp.rs` | phone / RTSP source: RTSP session, H.264 decoding, reconnects |
| `src/pipeline.rs` | worker threads: JPEG/YUYV/I420 decode, stacking, rectify + enhance |
| `src/stack.rs` | frame averaging |
| `src/warp.rs` | homography + bilinear/bicubic perspective warp |
| `src/sheet.rs` | paper formats, orientation, output size |
| `src/enhance.rs` | lighting correction, levels, sharpening, color modes |
| `src/detect.rs` | automatic sheet detection |
| `src/img.rs` | image buffer types |
| `src/inference.rs` | image-to-image (fal.ai or the local worker) and image-to-text (DeepSeek) |
| `src/local_img2img.py` | Python worker for the local image model (diffusers), driven over stdin/stdout |

### Tests

```sh
cargo test                                                   # unit tests
cargo test --release -- --ignored --nocapture camera_smoke   # real camera, writes PNGs to the temp dir
OVERHEAD_TEST_DEVICE=/dev/video2 cargo test --release -- --ignored --nocapture camera_smoke
OVERHEAD_TEST_RTSP=rtsp://user:pw@192.168.1.52:8554/live cargo test --release -- --ignored --nocapture stream_smoke
FAL_KEY=… DEEPSEEK_API_KEY=… cargo test -- --ignored --nocapture inference_smoke  # real APIs, costs a little
cargo test --release -- --ignored --nocapture local_model_smoke     # real local model; installs the environment and downloads SDXL-Turbo
```

## License

Overhead Camera is created by Jonas Immanuel Frey. Copyright © 2026 Jonas Immanuel Frey.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later
version. See [LICENSE](LICENSE) for the full text.
