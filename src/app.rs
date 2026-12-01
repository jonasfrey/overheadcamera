use std::{
    borrow::Cow,
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        mpsc::{Receiver, Sender, channel},
    },
    time::{Duration, Instant},
};

use eframe::egui::{
    self, Align, Align2, Color32, ColorImage, ComboBox, CornerRadius, CursorIcon, FontId, Key,
    KeyboardShortcut, Mesh, Modifiers, PointerButton, Pos2, ProgressBar, Rect, Response, RichText,
    Sense, Shape, Slider, Stroke, StrokeKind, TextureHandle, TextureOptions, Ui, Vec2, pos2, vec2,
};
use serde::{Deserialize, Serialize};

use crate::{
    autostart,
    camera::{Capture, ControlKind, Controls, DeviceInfo, Mode, list_devices},
    detect::{detect_sheet, order_corners},
    enhance::{ColorMode, EnhanceSettings},
    img::{FrameOrientation, RgbImage},
    inference::{
        self, DEFAULT_IMAGE_PROMPT, DEFAULT_LOCAL_PROMPT, DEFAULT_TEXT_PROMPT, Finished,
        ImageBackend, InferenceSettings, LocalWorker, Resolution, Task,
    },
    pipeline::{Pipeline, ProcessSettings},
    rtsp::{self, StreamSettings},
    sheet::{MAX_OUTPUT_SIDE, Orientation, Paper, SheetSettings, quad_size},
    warp::Interpolation,
};

const DEFAULT_CORNERS: [[f32; 2]; 4] = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]];
const CORNER_LABELS: [&str; 4] = ["TL", "TR", "BR", "BL"];
const HANDLE_RADIUS: f32 = 7.0;
const GRAB_RADIUS: f32 = 20.0;
const ACCENT: Color32 = Color32::from_rgb(255, 196, 0);
const STREAM_LABEL: &str = "Phone / network stream (RTSP)";
const STREAM_KEY: &str = "stream";
/// Every save also writes the result under this fixed name, for handing it to other tools such as
/// an LLM agent.
const SHARE_FILE: &str = "latest.png";
/// Long side of the shared copy. Claude and GPT models downscale larger images anyway; a smaller
/// file is quicker to upload and costs fewer tokens.
const SHARE_MAX_SIDE: u32 = 1568;
const TOP_EDGE: Color32 = Color32::from_rgb(80, 200, 255);
/// Space between a view's border and its image while the whole image is shown.
const VIEW_MARGIN: f32 = 12.0;
/// Zoom factor per point of mouse wheel scrolling; a wheel notch (40 to 80 points, depending on
/// the system) zooms by roughly 10 to 20 %.
const WHEEL_ZOOM_SPEED: f32 = 0.0025;
/// Zooming in stops when one image pixel covers this many points.
const MAX_PIXEL_SIZE: f32 = 16.0;
const MINIMAP_SIZE: Vec2 = vec2(200.0, 150.0);
/// Height of the button row above each image.
const VIEW_BAR_HEIGHT: f32 = 30.0;
/// The side-by-side divider keeps both views at least this wide.
const MIN_VIEW_WIDTH: f32 = 160.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum View {
    Camera,
    Both,
    Result,
}

/// Everything that is remembered between sessions.
#[derive(Serialize, Deserialize)]
#[serde(default)]
struct Settings {
    device_name: Option<String>,
    device_path: Option<PathBuf>,
    mode: Option<Mode>,
    /// Camera control values the user changed, per device name, re-applied when it is opened.
    camera_controls: BTreeMap<String, BTreeMap<String, i32>>,
    /// Use the RTSP stream (e.g. the phone) instead of a USB camera.
    use_stream: bool,
    stream: StreamSettings,
    /// The connections used so far, latest first: the phone's address changes with the network.
    saved_streams: Vec<StreamSettings>,
    corners: [[f32; 2]; 4],
    /// Corners per source, so switching between e.g. the overhead camera and the phone keeps both.
    corners_by_source: BTreeMap<String, [[f32; 2]; 4]>,
    /// How the camera image is turned, also per source.
    orientation: FrameOrientation,
    orientation_by_source: BTreeMap<String, FrameOrientation>,
    sheet: SheetSettings,
    enhance: EnhanceSettings,
    stack_depth: u32,
    output_dir: String,
    view: View,
    /// Where the divider between camera and result sits in the side-by-side view (0..1).
    split: f32,
    inference: InferenceSettings,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            device_name: None,
            device_path: None,
            mode: None,
            camera_controls: BTreeMap::new(),
            use_stream: false,
            stream: StreamSettings::default(),
            saved_streams: Vec::new(),
            corners: DEFAULT_CORNERS,
            corners_by_source: BTreeMap::new(),
            orientation: FrameOrientation::default(),
            orientation_by_source: BTreeMap::new(),
            sheet: SheetSettings::default(),
            enhance: EnhanceSettings::default(),
            stack_depth: 8,
            output_dir: default_output_dir(),
            view: View::Both,
            split: 0.5,
            inference: InferenceSettings::default(),
        }
    }
}

/// The two images the app shows.
#[derive(Clone, Copy)]
enum Picture {
    Camera,
    Result,
}

enum JobResult {
    Saved(Result<PathBuf, String>),
    Copied(Result<(), String>),
}

struct Status {
    text: String,
    error: bool,
    since: Instant,
}

/// Zoom and pan of an image view. At `zoom` 1 the whole image fits into the view; `center` is the
/// image point (0..1) in the middle of the view.
struct ZoomPan {
    zoom: f32,
    center: Vec2,
    detail: Option<Detail>,
}

/// The display textures are downscaled, so a zoomed-in view shows the visible part of the
/// full-resolution image from this texture instead.
struct Detail {
    source: Arc<RgbImage>,
    /// Source pixels `[x0, y0, x1, y1)` in the texture, downscaled by `factor`.
    region: [usize; 4],
    factor: usize,
    tex: TextureHandle,
}

impl Default for ZoomPan {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            center: vec2(0.5, 0.5),
            detail: None,
        }
    }
}

impl ZoomPan {
    fn zoomed(&self) -> bool {
        self.zoom > 1.0
    }

    /// Screen rect of the whole image (`size` in pixels) in `view`; the view clips what lies outside.
    fn image_rect(&self, view: Rect, size: Vec2) -> Rect {
        let area = view.shrink(VIEW_MARGIN);
        let shown = fit(area, size).size() * self.zoom;
        Rect::from_min_size(area.center() - self.center * shown, shown)
    }

    /// The mouse wheel (or a pinch) zooms around the pointer, dragging pans when `pan` is set,
    /// pressing in the minimap moves the view there and a double-click shows the whole image again.
    fn update(&mut self, ui: &Ui, response: &Response, view: Rect, size: Vec2, pan: bool) {
        let area = view.shrink(VIEW_MARGIN);
        if !area.is_positive() {
            return;
        }
        let fitted = fit(area, size).size();
        if self.zoomed() {
            let map_rect = minimap_rect(view, size);
            let map = ui
                .interact(
                    map_rect,
                    response.id.with("minimap"),
                    Sense::click_and_drag(),
                )
                .on_hover_cursor(CursorIcon::Crosshair);
            // A quick click can start and end within one frame, so check `clicked` too.
            if (map.is_pointer_button_down_on() || map.clicked())
                && let Some(pos) = map.interact_pointer_pos()
            {
                self.center = (pos - map_rect.min) / map_rect.size();
            }
        }
        let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
        let factor = pinch * (scroll * WHEEL_ZOOM_SPEED).exp();
        if factor != 1.0
            && response.contains_pointer()
            && let Some(pointer) = ui.ctx().pointer_hover_pos()
        {
            self.zoom_at(pointer, factor, view, size);
        }
        if pan && response.dragged() {
            self.center -= response.drag_delta() / (fitted * self.zoom);
        }
        if response.double_clicked() {
            self.zoom = 1.0;
        }
        self.clamp(view, size);
    }

    /// Zooms by `factor`, keeping the image point under `pointer` where it is.
    fn zoom_at(&mut self, pointer: Pos2, factor: f32, view: Rect, size: Vec2) {
        let area = view.shrink(VIEW_MARGIN);
        let fitted = fit(area, size).size();
        let max_zoom = (MAX_PIXEL_SIZE * size.x / fitted.x).max(1.0);
        let anchor = (pointer - self.image_rect(view, size).min) / (fitted * self.zoom);
        self.zoom = (self.zoom * factor).clamp(1.0, max_zoom);
        self.center = anchor + (area.center() - pointer) / (fitted * self.zoom);
    }

    /// Keeps the view covered by the image; along an axis where the image is smaller than the
    /// view, centers it.
    fn clamp(&mut self, view: Rect, size: Vec2) {
        let area = view.shrink(VIEW_MARGIN);
        self.zoom = self.zoom.max(1.0);
        let shown = fit(area, size).size() * self.zoom;
        for axis in 0..2 {
            let half = area.size()[axis] / shown[axis] / 2.0;
            self.center[axis] = if half >= 0.5 {
                0.5
            } else {
                self.center[axis].clamp(half, 1.0 - half)
            };
        }
    }

    /// While zoomed in further than the display texture (`tex_size`) resolves, draws the visible
    /// part of the full-resolution `source` over it.
    fn draw_detail(
        &mut self,
        painter: &egui::Painter,
        name: &str,
        source: Option<&Arc<RgbImage>>,
        tex_size: Vec2,
        view: Rect,
        img_rect: Rect,
    ) {
        let ppp = painter.pixels_per_point();
        let visible = img_rect.intersect(view);
        let Some(source) = source.filter(|s| {
            self.zoomed()
                && img_rect.width() * ppp > tex_size.x
                && s.width as f32 > tex_size.x
                && visible.is_positive()
        }) else {
            self.detail = None;
            return;
        };
        let size = vec2(source.width as f32, source.height as f32);
        let lo = (visible.min - img_rect.min) / img_rect.size() * size;
        let hi = (visible.max - img_rect.min) / img_rect.size() * size;
        let (x0, y0) = (lo.x.max(0.0) as usize, lo.y.max(0.0) as usize);
        let x1 = (hi.x.ceil() as usize).min(source.width);
        let y1 = (hi.y.ceil() as usize).min(source.height);
        // At least one source pixel per screen pixel, whole blocks only.
        let factor = (((x1 - x0) as f32 / (visible.width() * ppp)) as usize).max(1);
        let region = [
            x0,
            y0,
            x0 + (x1 - x0) / factor * factor,
            y0 + (y1 - y0) / factor * factor,
        ];
        if region[2] == x0 || region[3] == y0 {
            self.detail = None;
            return;
        }
        let current = self.detail.as_ref().is_some_and(|d| {
            Arc::ptr_eq(&d.source, source) && d.region == region && d.factor == factor
        });
        if !current {
            let image = source.region_to_color_image(region, factor);
            match &mut self.detail {
                Some(d) => {
                    d.tex.set(image, TextureOptions::LINEAR);
                    d.source = source.clone();
                    d.region = region;
                    d.factor = factor;
                }
                None => {
                    self.detail = Some(Detail {
                        source: source.clone(),
                        region,
                        factor,
                        tex: painter
                            .ctx()
                            .load_texture(name, image, TextureOptions::LINEAR),
                    })
                }
            }
        }
        if let Some(d) = &self.detail {
            let at = |x: usize, y: usize| {
                img_rect.min + vec2(x as f32, y as f32) / size * img_rect.size()
            };
            let rect = Rect::from_min_max(at(region[0], region[1]), at(region[2], region[3]));
            painter.image(d.tex.id(), rect, unit_uv(), Color32::WHITE);
        }
    }

    /// The minimap with the visible part outlined while zoomed in, otherwise a hint on hover.
    /// `source_width` is the full-resolution width, for showing the zoom level in percent.
    fn draw_overlay(
        &self,
        painter: &egui::Painter,
        tex: &TextureHandle,
        view: Rect,
        img_rect: Rect,
        source_width: f32,
        hovered: bool,
    ) {
        let corner = view.right_bottom() - Vec2::splat(VIEW_MARGIN);
        if !self.zoomed() {
            if hovered {
                draw_tag(
                    painter,
                    corner,
                    Align2::RIGHT_BOTTOM,
                    "Scroll to zoom".into(),
                );
            }
            return;
        }
        let map = minimap_rect(view, tex.size_vec2());
        painter.rect_filled(
            map.expand(3.0),
            CornerRadius::same(3),
            Color32::from_black_alpha(200),
        );
        painter.image(tex.id(), map, unit_uv(), Color32::WHITE);
        let visible = img_rect.intersect(view);
        let to_map = |p: Pos2| map.min + (p - img_rect.min) / img_rect.size() * map.size();
        painter.rect_stroke(
            Rect::from_min_max(to_map(visible.min), to_map(visible.max)),
            CornerRadius::ZERO,
            Stroke::new(1.5, ACCENT),
            StrokeKind::Middle,
        );
        let percent = img_rect.width() * painter.pixels_per_point() / source_width * 100.0;
        draw_tag(
            painter,
            map.left_top() - vec2(3.0, 6.0),
            Align2::LEFT_BOTTOM,
            format!("{percent:.0} % · double-click: fit"),
        );
    }
}

#[derive(Clone, Copy)]
enum CropDrag {
    /// A corner, and the offset from the pointer to it at grab time.
    Corner(usize, Vec2),
    /// The whole outline: the corners and the (unclamped, normalized) pointer at grab time.
    Outline([[f32; 2]; 4], [f32; 2]),
}

pub struct OverheadApp {
    settings: Settings,
    pipeline: Pipeline,
    devices: Vec<DeviceInfo>,
    device: Option<usize>,
    capture: Option<Capture>,
    controls: Option<Controls>,
    /// Key into `Settings::corners_by_source` of the running source.
    source_key: Option<String>,
    /// Stream settings being edited; applied on "Connect".
    stream_draft: StreamSettings,
    preview: Option<TextureHandle>,
    result_tex: Option<TextureHandle>,
    result: Option<(Arc<RgbImage>, bool)>,
    frozen: bool,
    /// Input time of the last frame shown; see `logic`.
    shown_time: f64,
    /// What the left drag in the camera view moves.
    drag: Option<CropDrag>,
    selected_corner: Option<usize>,
    /// Corners right-clicked so far for a new sheet outline; the old outline stays in use until
    /// the fourth one.
    placing: Vec<[f32; 2]>,
    camera_zoom: ZoomPan,
    result_zoom: ZoomPan,
    /// Image-to-image: the result redrawn by the image model, shown over the result.
    image_task: Task<Finished<ColorImage>, TextureHandle>,
    /// How the result was turned since image-to-image was started; the redrawn image turns along.
    image_turn: FrameOrientation,
    /// Image-to-text: the vision model's answer about the result.
    text_task: Task<Finished<String>, String>,
    /// The local image model's Python process, once image-to-image has run locally.
    local_worker: LocalWorker,
    status: Option<Status>,
    jobs_tx: Sender<JobResult>,
    jobs_rx: Receiver<JobResult>,
    clipboard: Arc<Mutex<Option<arboard::Clipboard>>>,
    /// Whether the app starts at login. Kept in the autostart entry, not in `Settings`, so that
    /// removing it elsewhere (e.g. in GNOME Tweaks) is seen on the next start.
    autostart: bool,
}

impl OverheadApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut settings: Settings = cc
            .storage
            .and_then(|s| eframe::get_value(s, eframe::APP_KEY))
            .unwrap_or_default();
        // Don't lose the URL in use when it is typed over, also if it was entered before there
        // was a list.
        if settings.saved_streams.is_empty() {
            settings.stream.remember_in(&mut settings.saved_streams);
        }
        let pipeline = Pipeline::new(
            cc.egui_ctx.clone(),
            process_settings(&settings),
            settings.stack_depth,
        );
        let (jobs_tx, jobs_rx) = channel();
        let stream_draft = settings.stream.clone();
        let mut app = Self {
            settings,
            pipeline,
            devices: Vec::new(),
            device: None,
            capture: None,
            controls: None,
            source_key: None,
            stream_draft,
            preview: None,
            result_tex: None,
            result: None,
            frozen: false,
            shown_time: f64::NEG_INFINITY,
            drag: None,
            selected_corner: None,
            placing: Vec::new(),
            camera_zoom: ZoomPan::default(),
            result_zoom: ZoomPan::default(),
            image_task: Task::Off,
            image_turn: FrameOrientation::default(),
            text_task: Task::Off,
            local_worker: LocalWorker::default(),
            status: None,
            jobs_tx,
            jobs_rx,
            clipboard: Arc::new(Mutex::new(None)),
            autostart: autostart::is_enabled(),
        };
        app.pipeline.set_orientation(app.settings.orientation, None);
        app.rescan_devices();
        if app.settings.use_stream {
            app.start_stream();
        }
        app
    }

    fn set_status(&mut self, text: impl Into<String>, error: bool) {
        self.status = Some(Status {
            text: text.into(),
            error,
            since: Instant::now(),
        });
    }

    /// Refreshes the camera list and restarts the camera, unless it was stopped.
    fn rescan_devices(&mut self) {
        let stopped = self.stopped();
        let current = self.device.map(|i| self.devices[i].path.clone());
        if !self.settings.use_stream {
            // Release the current device first so it enumerates normally.
            self.capture = None;
            self.controls = None;
        }
        self.devices = list_devices();
        self.device = None;
        if self.settings.use_stream {
            return;
        }

        let wanted_path = current.or_else(|| self.settings.device_path.clone());
        let index = self
            .devices
            .iter()
            .position(|d| {
                Some(&d.path) == wanted_path.as_ref()
                    && Some(&d.name) == self.settings.device_name.as_ref()
            })
            .or_else(|| {
                self.devices
                    .iter()
                    .position(|d| Some(&d.name) == self.settings.device_name.as_ref())
            })
            .or((!self.devices.is_empty()).then_some(0));
        match index {
            Some(i) if stopped => self.device = Some(i),
            Some(i) => self.start_camera(i, self.settings.mode),
            None => self.set_status(
                "No camera found. Plug one in and press \"Rescan\", or pick the phone stream.",
                true,
            ),
        }
    }

    fn start_camera(&mut self, index: usize, mode: Option<Mode>) {
        self.capture = None;
        self.controls = None;
        let device = &self.devices[index];
        let Some(mode) = mode
            .filter(|m| device.modes.contains(m))
            .or(device.default_mode())
        else {
            return;
        };
        let name = device.name.clone();
        self.device = Some(index);
        self.settings.use_stream = false;
        self.settings.device_name = Some(name.clone());
        self.settings.device_path = Some(device.path.clone());
        self.settings.mode = Some(mode);
        self.switch_source(format!("camera:{name}"));
        let device = &self.devices[index];
        self.pipeline.reset_stack();
        self.capture = Some(Capture::start(
            &device.path,
            mode,
            self.pipeline.frame_sink(),
        ));

        match Controls::open(&device.path) {
            Ok(mut controls) => {
                if let Some(saved) = self.settings.camera_controls.get(&device.name) {
                    // Apply in device order so e.g. "auto exposure off" precedes "exposure time".
                    for i in 0..controls.list.len() {
                        let c = &controls.list[i];
                        if let Some(&v) = saved.get(&c.name)
                            && v != c.value
                        {
                            let _ = controls.set(i, v);
                        }
                    }
                }
                self.controls = Some(controls);
            }
            Err(e) => self.set_status(format!("Camera controls unavailable: {e}"), true),
        }
    }

    fn start_stream(&mut self) {
        self.capture = None;
        self.controls = None;
        self.device = None;
        self.settings.use_stream = true;
        self.switch_source(STREAM_KEY.into());
        self.pipeline.reset_stack();
        self.capture = Some(rtsp::start(
            self.settings.stream.clone(),
            self.pipeline.frame_sink(),
            self.pipeline.pause_flag(),
        ));
    }

    /// Closes the camera or stream right away and doesn't retry. The last image stays.
    fn stop_capture(&mut self) {
        self.capture = None;
        self.controls = None;
    }

    /// Whether the user stopped the selected source.
    fn stopped(&self) -> bool {
        self.capture.is_none() && (self.settings.use_stream || self.device.is_some())
    }

    /// Remembers the corners of the source being left and restores those of the new one.
    fn switch_source(&mut self, key: String) {
        self.remember_corners();
        if self.source_key.as_ref() != Some(&key) {
            // Don't show the previous source's image while the new one starts.
            self.preview = None;
            self.camera_zoom = ZoomPan::default();
            self.placing.clear();
        }
        if let Some(&corners) = self.settings.corners_by_source.get(&key) {
            self.settings.corners = corners;
        }
        if let Some(&orientation) = self.settings.orientation_by_source.get(&key) {
            self.settings.orientation = orientation;
        }
        self.pipeline
            .set_orientation(self.settings.orientation, None);
        self.source_key = Some(key);
    }

    fn remember_corners(&mut self) {
        if let Some(key) = &self.source_key {
            self.settings
                .corners_by_source
                .insert(key.clone(), self.settings.corners);
            self.settings
                .orientation_by_source
                .insert(key.clone(), self.settings.orientation);
        }
    }

    /// Why the source delivers no frames right now, if it doesn't.
    fn capture_problem(&self) -> Option<String> {
        let Some(capture) = &self.capture else {
            let text = if self.settings.use_stream {
                "Disconnected. Press \"Connect\" on the left to receive the stream again."
            } else {
                "Camera stopped. Press \"Start\" on the left to use it again."
            };
            return self.stopped().then(|| text.into());
        };
        let status = capture.status.lock().unwrap().clone();
        if status.running {
            return None;
        }
        Some(match status.error {
            Some(e) if self.settings.use_stream => format!("{e}\nRetrying every few seconds…"),
            Some(e) => e,
            None if self.settings.use_stream => {
                format!("Connecting to {}…", self.settings.stream.host())
            }
            None => "Starting camera…".into(),
        })
    }

    /// Size of the camera image as shown, i.e. after turning it.
    fn frame_size(&self) -> Option<(f32, f32)> {
        let frame = self.pipeline.latest_frame()?;
        Some((frame.width as f32, frame.height as f32))
    }

    /// Turns the camera image and the result a quarter turn clockwise. The corners stay on the
    /// sheet while the result turns with the camera image.
    fn rotate_camera(&mut self, ctx: &egui::Context) {
        let turn = |[x, y]: [f32; 2]| [1.0 - y, x];
        self.settings.orientation = self.settings.orientation.rotated();
        self.settings.corners = rotated_corners(self.settings.corners);
        self.image_turn = self.image_turn.rotated();
        self.turned_camera(ctx, turn, FrameOrientation::QUARTER_TURN);
    }

    /// Mirrors the camera image left-right. The corners stay on the sheet but swap sides, so the
    /// result is mirrored too, which fixes a camera that delivers mirrored pictures.
    fn mirror_camera(&mut self, ctx: &egui::Context) {
        let flip = |[x, y]: [f32; 2]| [1.0 - x, y];
        self.settings.orientation = self.settings.orientation.mirrored();
        let c = self.settings.corners.map(flip);
        self.settings.corners = [c[1], c[0], c[3], c[2]];
        self.image_turn = self.image_turn.mirrored();
        self.turned_camera(ctx, flip, FrameOrientation::MIRROR);
    }

    /// Moves everything else that lives in camera image coordinates along with a turn.
    fn turned_camera(
        &mut self,
        ctx: &egui::Context,
        map: impl Fn([f32; 2]) -> [f32; 2],
        change: FrameOrientation,
    ) {
        for p in &mut self.placing {
            *p = map(*p);
        }
        let [x, y] = map([self.camera_zoom.center.x, self.camera_zoom.center.y]);
        self.camera_zoom.center = vec2(x, y);
        self.pipeline
            .set_orientation(self.settings.orientation, Some(change));
        ctx.request_repaint();
    }

    /// Picks up new images from the pipeline and finished background jobs.
    fn poll(&mut self, ctx: &egui::Context) {
        if let Some(image) = self.pipeline.take_preview() {
            match &mut self.preview {
                Some(tex) => tex.set(image, TextureOptions::LINEAR),
                None => {
                    self.preview = Some(ctx.load_texture("camera", image, TextureOptions::LINEAR))
                }
            }
        }
        if let Some(processed) = self.pipeline.take_result() {
            match &mut self.result_tex {
                Some(tex) => tex.set(processed.display, TextureOptions::LINEAR),
                None => {
                    self.result_tex =
                        Some(ctx.load_texture("result", processed.display, TextureOptions::LINEAR))
                }
            }
            self.result = Some((processed.image, processed.grayscale));
        }
        let mut saved = Vec::new();
        self.image_task.poll(|run| {
            saved.push(("Image-to-image", run.saved));
            ctx.load_texture("image-to-image", run.output, TextureOptions::LINEAR)
        });
        self.text_task.poll(|run| {
            saved.push(("Image-to-text", run.saved));
            run.output
        });
        for (mode, saved) in saved {
            match saved {
                Ok(dir) => self.set_status(format!("{mode} saved in {}", dir.display()), false),
                Err(e) => self.set_status(format!("{mode} finished, but saving failed: {e}"), true),
            }
        }
        while let Ok(job) = self.jobs_rx.try_recv() {
            match job {
                JobResult::Saved(Ok(path)) => self.set_status(
                    format!("Saved {} and updated {SHARE_FILE}", path.display()),
                    false,
                ),
                JobResult::Saved(Err(e)) => self.set_status(format!("Saving failed: {e}"), true),
                JobResult::Copied(Ok(())) => self.set_status("Copied image to clipboard", false),
                JobResult::Copied(Err(e)) => self.set_status(format!("Copy failed: {e}"), true),
            }
        }
    }

    /// The full-resolution image behind a view, and whether it is grayscale.
    fn picture(&self, which: Picture) -> Option<(Arc<RgbImage>, bool)> {
        match which {
            Picture::Camera => self.pipeline.latest_frame().map(|f| (f, false)),
            Picture::Result => self.result.clone(),
        }
    }

    fn save(&mut self, ctx: &egui::Context, which: Picture) {
        let Some((image, gray)) = self.picture(which) else {
            self.set_status("Nothing to save yet", true);
            return;
        };
        let name = match which {
            Picture::Camera => "camera",
            Picture::Result => "sketch",
        };
        let dir = expand_home(&self.settings.output_dir);
        let tx = self.jobs_tx.clone();
        let ctx = ctx.clone();
        self.set_status("Saving…", false);
        std::thread::spawn(move || {
            let _ = tx.send(JobResult::Saved(save_png(&image, gray, &dir, name)));
            ctx.request_repaint();
        });
    }

    fn copy(&mut self, ctx: &egui::Context, which: Picture) {
        let Some((image, _)) = self.picture(which) else {
            self.set_status("Nothing to copy yet", true);
            return;
        };
        let clipboard = self.clipboard.clone();
        let tx = self.jobs_tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let rgba: Vec<u8> = image
                .data
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|&[r, g, b]| [r, g, b, 255])
                .collect();
            // The clipboard object has to stay alive: on X11 it serves the data to other apps.
            let mut guard = clipboard.lock().unwrap();
            if guard.is_none() {
                *guard = arboard::Clipboard::new().ok();
            }
            let result = match guard.as_mut() {
                Some(cb) => cb
                    .set_image(arboard::ImageData {
                        width: image.width,
                        height: image.height,
                        bytes: Cow::Owned(rgba),
                    })
                    .map_err(|e| e.to_string()),
                None => Err("no clipboard available".into()),
            };
            let _ = tx.send(JobResult::Copied(result));
            ctx.request_repaint();
        });
    }

    fn set_frozen(&mut self, frozen: bool) {
        self.frozen = frozen;
        self.pipeline.set_frozen(frozen);
    }

    /// Switching image-to-image on sends the current result to the image model; switching it off
    /// hides the redrawn image or cancels the request.
    fn set_image_inference(&mut self, ctx: &egui::Context, on: bool) {
        self.image_turn = FrameOrientation::default();
        self.image_task = match (on, self.result.clone()) {
            (false, _) => Task::Off,
            (true, None) => Task::Failed("There is no result to redraw yet.".into()),
            (true, Some((image, gray))) => Task::Running(inference::image_to_image(
                ctx.clone(),
                image,
                gray,
                self.settings.inference.image.clone(),
                expand_home(&self.settings.output_dir),
                self.local_worker.clone(),
            )),
        };
    }

    /// Like [`Self::set_image_inference`], for image-to-text.
    fn set_text_inference(&mut self, ctx: &egui::Context, on: bool) {
        self.text_task = match (on, self.result.clone()) {
            (false, _) => Task::Off,
            (true, None) => Task::Failed("There is no result to describe yet.".into()),
            (true, Some((image, gray))) => Task::Running(inference::image_to_text(
                ctx.clone(),
                image,
                gray,
                self.settings.inference.text.clone(),
                expand_home(&self.settings.output_dir),
            )),
        };
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let save = ctx
            .input_mut(|i| i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, Key::S)));
        // egui turns Ctrl+C into a Copy event rather than a key press.
        let copy = ctx.input(|i| i.events.iter().any(|e| matches!(e, egui::Event::Copy)));
        let freeze = ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::F));
        if save {
            self.save(ctx, Picture::Result);
        }
        if copy {
            self.copy(ctx, Picture::Result);
        }
        if freeze {
            self.set_frozen(!self.frozen);
        }

        // A focused widget (e.g. a slider) uses the arrow keys itself.
        let widget_focused = ctx.memory(|m| m.focused().is_some());
        if !self.placing.is_empty() && !widget_focused && ctx.input(|i| i.key_pressed(Key::Escape))
        {
            self.placing.clear();
        }
        if let Some(i) = self.selected_corner.filter(|_| !widget_focused) {
            let (dx, dy, shift, escape) = ctx.input(|inp| {
                let axis = |neg: Key, pos: Key| {
                    inp.key_pressed(pos) as i32 as f32 - inp.key_pressed(neg) as i32 as f32
                };
                (
                    axis(Key::ArrowLeft, Key::ArrowRight),
                    axis(Key::ArrowUp, Key::ArrowDown),
                    inp.modifiers.shift,
                    inp.key_pressed(Key::Escape),
                )
            });
            if escape {
                self.selected_corner = None;
            } else if (dx != 0.0 || dy != 0.0)
                && let Some((w, h)) = self.frame_size()
            {
                let step = if shift { 10.0 } else { 1.0 };
                let c = &mut self.settings.corners[i];
                c[0] = (c[0] + dx * step / w).clamp(0.0, 1.0);
                c[1] = (c[1] + dy * step / h).clamp(0.0, 1.0);
            }
        }
    }

    fn toolbar(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.heading("Overhead Camera");
            ui.separator();
            ui.selectable_value(&mut self.settings.view, View::Camera, "Camera");
            ui.selectable_value(&mut self.settings.view, View::Both, "Side by side");
            ui.selectable_value(&mut self.settings.view, View::Result, "Result");
            ui.separator();
            let mut frozen = self.frozen;
            if ui
                .toggle_value(&mut frozen, "Freeze")
                .on_hover_text("Stop taking new camera frames, e.g. to tune the enhancement (F)")
                .changed()
            {
                self.set_frozen(frozen);
            }
        });
    }

    fn status_bar(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            if let Some(status) = &self.status
                && (status.error || status.since.elapsed() < Duration::from_secs(8))
            {
                let color = if status.error {
                    ui.visuals().error_fg_color
                } else {
                    ui.visuals().text_color()
                };
                ui.label(RichText::new(&status.text).color(color));
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let stats = self.pipeline.stats();
                let mut parts = vec![format!("camera {:.1} fps", stats.camera_fps)];
                parts.push(format!("decode {:.0} ms", stats.decode_ms));
                parts.push(format!("stack {:.0} ms", stats.stack_ms));
                parts.push(format!("process {:.0} ms", stats.process_ms));
                if let Some((w, h)) = stats.output_size {
                    parts.push(format!("output {w}×{h}"));
                }
                if stats.decode_errors > 0 {
                    parts.push(format!("{} corrupt frames", stats.decode_errors));
                }
                ui.label(RichText::new(parts.join("  ·  ")).weak());
            });
        });
    }

    fn settings_panel(&mut self, ui: &mut Ui) {
        ui.spacing_mut().slider_width = 150.0;
        egui::CollapsingHeader::new(RichText::new("Camera").strong())
            .default_open(true)
            .show(ui, |ui| self.camera_section(ui));
        egui::CollapsingHeader::new(RichText::new("Noise reduction").strong())
            .default_open(true)
            .show(ui, |ui| self.stack_section(ui));
        egui::CollapsingHeader::new(RichText::new("Sheet & crop").strong())
            .default_open(true)
            .show(ui, |ui| self.sheet_section(ui));
        egui::CollapsingHeader::new(RichText::new("Enhancement").strong())
            .default_open(true)
            .show(ui, |ui| self.enhance_section(ui));
        egui::CollapsingHeader::new(RichText::new("Export").strong())
            .default_open(true)
            .show(ui, |ui| self.export_section(ui));
        egui::CollapsingHeader::new(RichText::new("Inference").strong())
            .default_open(true)
            .show(ui, |ui| self.inference_section(ui));
        egui::CollapsingHeader::new(RichText::new("Startup").strong())
            .default_open(true)
            .show(ui, |ui| self.startup_section(ui));
    }

    fn camera_section(&mut self, ui: &mut Ui) {
        let mut new_device = None;
        let mut new_mode = None;
        let mut pick_stream = false;
        let use_stream = self.settings.use_stream;
        let device_label = if use_stream {
            STREAM_LABEL.to_string()
        } else {
            self.device
                .map(|i| self.devices[i].label())
                .unwrap_or_else(|| "No camera".into())
        };
        ComboBox::from_id_salt("device")
            .width(ui.available_width() - 70.0)
            .selected_text(device_label)
            .show_ui(ui, |ui| {
                for (i, d) in self.devices.iter().enumerate() {
                    if ui
                        .selectable_label(!use_stream && self.device == Some(i), d.label())
                        .clicked()
                    {
                        new_device = Some(i);
                    }
                }
                if ui.selectable_label(use_stream, STREAM_LABEL).clicked() && !use_stream {
                    pick_stream = true;
                }
            });
        if use_stream {
            self.stream_ui(ui);
        } else if let Some(index) = self.device {
            let current = self.settings.mode;
            ComboBox::from_id_salt("mode")
                .width(ui.available_width() - 70.0)
                .selected_text(current.map(|m| m.label()).unwrap_or_default())
                .show_ui(ui, |ui| {
                    for m in &self.devices[index].modes {
                        if ui
                            .selectable_label(current == Some(*m), m.label())
                            .clicked()
                        {
                            new_mode = Some(*m);
                        }
                    }
                });
        }
        let status = self
            .capture
            .as_ref()
            .map(|c| c.status.lock().unwrap().clone());
        let error = status
            .as_ref()
            .and_then(|s| s.error.clone().filter(|_| !s.running));
        let stopped = self.stopped();
        let (mut stop, mut start) = (false, false);
        ui.horizontal(|ui| {
            if ui.button("Rescan").clicked() {
                self.rescan_devices();
            }
            if !use_stream && self.device.is_some() {
                if stopped {
                    start = ui.button("Start").clicked();
                } else {
                    stop = ui
                        .button("Stop")
                        .on_hover_text(
                            "Stop the camera and release it for other applications; the last \
                             image stays",
                        )
                        .clicked();
                }
            }
            if stopped {
                let text = if use_stream {
                    "disconnected"
                } else {
                    "stopped"
                };
                ui.label(RichText::new(text).weak());
                return;
            }
            let Some(status) = status.filter(|_| error.is_none()) else {
                return;
            };
            let text = match status.negotiated.filter(|_| status.running) {
                Some(m) if use_stream => {
                    let fps = m.fps();
                    let fps = if fps > 0.0 {
                        format!(" @ {fps:.0} fps")
                    } else {
                        String::new()
                    };
                    format!("receiving {}×{}{fps}", m.width, m.height)
                }
                Some(m) => format!("streaming {}", m.label()),
                None if use_stream => "connecting…".into(),
                None => "starting…".into(),
            };
            ui.label(RichText::new(text).weak());
        });
        // On its own line so that it wraps instead of widening the panel.
        if let Some(e) = error {
            ui.label(RichText::new(e).color(ui.visuals().error_fg_color));
        }
        if let Some(i) = new_device {
            self.start_camera(i, None);
        } else if pick_stream {
            self.start_stream();
        } else if let (Some(i), Some(m)) = (self.device, new_mode) {
            self.start_camera(i, Some(m));
        } else if stop {
            self.stop_capture();
        } else if let (Some(i), true) = (self.device, start) {
            self.start_camera(i, self.settings.mode);
        }

        egui::CollapsingHeader::new("Camera settings (exposure, white balance, …)")
            .default_open(false)
            .show(ui, |ui| self.controls_ui(ui));
    }

    fn stream_ui(&mut self, ui: &mut Ui) {
        let mut submit = false;
        let (mut pick, mut forget) = (None, None);
        let field_width = ui.available_width() - 140.0;
        egui::Grid::new("stream").num_columns(2).show(ui, |ui| {
            let draft = &mut self.stream_draft;
            let saved = &self.settings.saved_streams;
            let mut field = |ui: &mut Ui, value: &mut String, password: bool| {
                let response = ui.add(
                    egui::TextEdit::singleline(value)
                        .password(password)
                        .desired_width(field_width),
                );
                submit |= response.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
            };
            ui.label("URL");
            // In one cell: a grid only lets the widgets in its last column take the free width.
            ui.horizontal(|ui| {
                field(ui, &mut draft.url, false);
                if saved.is_empty() {
                    return;
                }
                let current = draft.url.trim();
                ComboBox::from_id_salt("saved urls")
                    .width(0.0)
                    .selected_text("")
                    .show_ui(ui, |ui| {
                        for (i, stream) in saved.iter().enumerate() {
                            ui.horizontal(|ui| {
                                if ui
                                    .small_button("×")
                                    .on_hover_text("Forget this URL")
                                    .clicked()
                                {
                                    forget = Some(i);
                                }
                                if ui
                                    .selectable_label(stream.url == current, &stream.url)
                                    .clicked()
                                {
                                    pick = Some(i);
                                }
                            });
                        }
                    })
                    .response
                    .on_hover_text("Saved URLs: pick one to connect to it");
            });
            ui.end_row();
            ui.label("Username");
            field(ui, &mut draft.username, false);
            ui.end_row();
            ui.label("Password");
            field(ui, &mut draft.password, true);
            ui.end_row();
        });
        if let Some(i) = forget {
            self.settings.saved_streams.remove(i);
        } else if let Some(i) = pick {
            self.stream_draft = self.settings.saved_streams[i].clone();
            submit = true;
        }
        let changed = self.stream_draft != self.settings.stream;
        let connected = self.capture.is_some();
        let mut disconnect = false;
        ui.horizontal(|ui| {
            submit |= ui
                .button(if changed || !connected {
                    "Connect"
                } else {
                    "Reconnect"
                })
                .clicked();
            if connected {
                disconnect = ui
                    .button("Disconnect")
                    .on_hover_text("Close the connection and stop retrying; the last image stays")
                    .clicked();
            }
            if changed && ui.button("Undo").clicked() {
                self.stream_draft = self.settings.stream.clone();
            }
        });
        if submit {
            self.stream_draft
                .remember_in(&mut self.settings.saved_streams);
            self.settings.stream = self.stream_draft.clone();
            self.start_stream();
        } else if disconnect {
            self.stop_capture();
        }
        ui.label(
            RichText::new(
                "In the phone's IP Camera app: RTSP server on, H.264, same Wi-Fi as this PC. The \
                 stream reconnects by itself when the phone is switched on later.",
            )
            .weak(),
        );
    }

    fn controls_ui(&mut self, ui: &mut Ui) {
        let Some(controls) = &mut self.controls else {
            ui.label(if self.settings.use_stream {
                "Set exposure, focus and white balance in the phone app."
            } else if self.stopped() {
                "Start the camera to change its settings."
            } else {
                "Not available for this camera."
            });
            return;
        };
        ui.label(
            RichText::new("Manual exposure and white balance give the most stable image.").weak(),
        );
        let mut write = None;
        for (i, c) in controls.list.iter().enumerate() {
            let enabled = !c.inactive && !c.read_only;
            let mut value = c.value;
            ui.add_enabled_ui(enabled, |ui| match c.kind {
                ControlKind::Integer => {
                    let slider = Slider::new(&mut value, c.min..=c.max)
                        .step_by(c.step as f64)
                        .text(&c.name);
                    if ui.add(slider).changed() {
                        write = Some((i, value));
                    }
                }
                ControlKind::Boolean => {
                    let mut on = value != 0;
                    if ui.checkbox(&mut on, &c.name).changed() {
                        write = Some((i, on as i32));
                    }
                }
                ControlKind::Menu => {
                    let current = c
                        .menu
                        .iter()
                        .find(|(idx, _)| *idx == value)
                        .map(|(_, name)| name.clone())
                        .unwrap_or_else(|| value.to_string());
                    ComboBox::from_label(&c.name)
                        .selected_text(current)
                        .show_ui(ui, |ui| {
                            for (idx, name) in &c.menu {
                                if ui.selectable_label(*idx == value, name).clicked() {
                                    write = Some((i, *idx));
                                }
                            }
                        });
                }
            });
        }
        let reset = ui.button("Reset camera settings to defaults").clicked();

        let device_name = self.settings.device_name.clone().unwrap_or_default();
        let mut error = None;
        if let Some((i, value)) = write {
            let name = controls.list[i].name.clone();
            match controls.set(i, value) {
                Ok(()) => {
                    self.settings
                        .camera_controls
                        .entry(device_name.clone())
                        .or_default()
                        .insert(name, value);
                }
                Err(e) => error = Some(format!("Could not set {name}: {e}")),
            }
        }
        if reset {
            for i in 0..controls.list.len() {
                let default = controls.list[i].default;
                // Fails for controls that became inactive due to an earlier reset; that's fine.
                let _ = controls.set(i, default);
            }
            self.settings.camera_controls.remove(&device_name);
        }
        if let Some(e) = error {
            self.set_status(e, true);
        }
    }

    fn stack_section(&mut self, ui: &mut Ui) {
        ui.add(
            Slider::new(&mut self.settings.stack_depth, 1..=64)
                .logarithmic(true)
                .text("frames averaged"),
        );
        self.pipeline.set_stack_depth(self.settings.stack_depth);
        let stacked = self.pipeline.stats().stacked_frames;
        let depth = self.settings.stack_depth;
        ui.add(
            ProgressBar::new(stacked as f32 / depth as f32)
                .text(format!("{stacked} / {depth} frames")),
        );
        ui.horizontal(|ui| {
            if ui.button("Restart averaging").clicked() {
                self.pipeline.reset_stack();
            }
            let mut frozen = self.frozen;
            if ui.checkbox(&mut frozen, "Freeze input").changed() {
                self.set_frozen(frozen);
            }
        });
        ui.label(
            RichText::new("More frames = less noise, but new strokes take longer to fully appear.")
                .weak(),
        );
    }

    fn sheet_section(&mut self, ui: &mut Ui) {
        let sheet = &mut self.settings.sheet;
        ComboBox::from_label("Paper")
            .selected_text(sheet.paper.label())
            .show_ui(ui, |ui| {
                for p in Paper::ALL {
                    ui.selectable_value(&mut sheet.paper, p, p.label());
                }
            });
        if sheet.paper == Paper::Custom {
            ui.horizontal(|ui| {
                ui.add(
                    egui::DragValue::new(&mut sheet.custom_mm[0])
                        .range(1.0..=2000.0)
                        .suffix(" mm"),
                );
                ui.label("×");
                ui.add(
                    egui::DragValue::new(&mut sheet.custom_mm[1])
                        .range(1.0..=2000.0)
                        .suffix(" mm"),
                );
            });
        }
        ui.add_enabled_ui(
            !matches!(sheet.paper, Paper::FromCorners | Paper::Square),
            |ui| {
                ui.horizontal(|ui| {
                    ui.radio_value(&mut sheet.orientation, Orientation::Auto, "Auto");
                    ui.radio_value(&mut sheet.orientation, Orientation::Portrait, "Portrait");
                    ui.radio_value(&mut sheet.orientation, Orientation::Landscape, "Landscape");
                });
            },
        );

        ui.horizontal_wrapped(|ui| {
            if ui
                .button("Detect sheet")
                .on_hover_text("Find a bright sheet on a darker desk")
                .clicked()
            {
                match self
                    .pipeline
                    .latest_frame()
                    .as_deref()
                    .and_then(detect_sheet)
                {
                    Some(corners) => {
                        self.settings.corners = corners;
                        self.placing.clear();
                        self.set_status("Sheet detected — fine-tune the corners if needed", false);
                    }
                    None => self.set_status(
                        "No sheet found. Right-click the four sheet corners in the camera view.",
                        true,
                    ),
                }
            }
            let c = self.settings.corners;
            if ui
                .button("Rotate result 90°")
                .on_hover_text("Rotate the result clockwise")
                .clicked()
            {
                self.settings.corners = [c[3], c[0], c[1], c[2]];
                self.image_turn = self.image_turn.rotated();
            }
            if ui.button("Mirror result").clicked() {
                self.settings.corners = [c[1], c[0], c[3], c[2]];
                self.image_turn = self.image_turn.mirrored();
            }
            if ui.button("Reset corners").clicked() {
                self.settings.corners = DEFAULT_CORNERS;
                self.placing.clear();
            }
        });

        let sheet = &mut self.settings.sheet;
        ui.checkbox(&mut sheet.native_resolution, "Native resolution")
            .on_hover_text("Output roughly as many pixels as the camera sees on the sheet");
        ui.add_enabled(
            !sheet.native_resolution,
            Slider::new(&mut sheet.long_side, 256..=MAX_OUTPUT_SIDE as u32)
                .logarithmic(true)
                .suffix(" px")
                .text("long side"),
        );
        ComboBox::from_label("Interpolation")
            .selected_text(format!("{:?}", sheet.interpolation))
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut sheet.interpolation, Interpolation::Bicubic, "Bicubic");
                ui.selectable_value(
                    &mut sheet.interpolation,
                    Interpolation::Bilinear,
                    "Bilinear",
                );
            });
        if let Some(size) = self.pipeline.stats().output_size {
            let dpi = sheet
                .dpi(size)
                .map(|d| format!(" (≈ {d:.0} dpi)"))
                .unwrap_or_default();
            ui.label(format!("Output: {} × {} px{dpi}", size.0, size.1));
        }
        ui.label(
            RichText::new(
                "Right-click the four sheet corners in the camera view, in any order, or drag the \
                 corner handles. Drag inside the outline to move it as a whole. Click a handle, \
                 then use the arrow keys for pixel-precise placement (Shift = 10 px). The blue \
                 edge is the top. Scroll to zoom, drag outside the outline (or with the middle \
                 button) to pan, double-click to see the whole image.",
            )
            .weak(),
        );
    }

    fn enhance_section(&mut self, ui: &mut Ui) {
        let e = &mut self.settings.enhance;
        ui.horizontal_wrapped(|ui| {
            ui.label("Presets:");
            if ui.button("Natural").clicked() {
                *e = EnhanceSettings::natural();
            }
            if ui.button("Scan").clicked() {
                *e = EnhanceSettings::scan();
            }
            if ui.button("Pencil").clicked() {
                *e = EnhanceSettings::pencil();
            }
            if ui.button("Line art").clicked() {
                *e = EnhanceSettings::line_art();
            }
        });
        ui.horizontal(|ui| {
            ui.radio_value(&mut e.mode, ColorMode::Color, "Color");
            ui.radio_value(&mut e.mode, ColorMode::Gray, "Grayscale");
            ui.radio_value(&mut e.mode, ColorMode::BlackWhite, "Black & white");
        });
        ui.checkbox(&mut e.flatten, "Even out lighting")
            .on_hover_text("Removes shadows, vignetting and color casts so the paper turns white");
        ui.add_enabled(
            e.flatten,
            Slider::new(&mut e.flatten_block, 16..=256)
                .logarithmic(true)
                .suffix(" px")
                .text("lighting detail"),
        );
        ui.add(Slider::new(&mut e.black_point, 0.0..=0.9).text("black point"));
        ui.add(Slider::new(&mut e.white_point, 0.1..=1.0).text("white point"));
        if e.white_point <= e.black_point + 0.02 {
            e.white_point = (e.black_point + 0.02).min(1.0);
        }
        ui.add(
            Slider::new(&mut e.gamma, 0.3..=3.0)
                .logarithmic(true)
                .text("gamma"),
        );
        ui.add_enabled(
            e.mode == ColorMode::Color,
            Slider::new(&mut e.saturation, 0.0..=3.0).text("saturation"),
        );
        ui.add(Slider::new(&mut e.sharpen_amount, 0.0..=3.0).text("sharpen"));
        ui.add_enabled(
            e.sharpen_amount > 0.0,
            Slider::new(&mut e.sharpen_radius, 0.5..=6.0)
                .suffix(" px")
                .text("sharpen radius"),
        );
        ui.add_enabled(
            e.mode == ColorMode::BlackWhite,
            Slider::new(&mut e.threshold, 0.05..=0.98).text("threshold"),
        );
    }

    fn export_section(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label("Folder");
            ui.add(
                egui::TextEdit::singleline(&mut self.settings.output_dir)
                    .desired_width(ui.available_width() - 60.0),
            );
            if ui.button("Open").clicked() {
                let dir = expand_home(&self.settings.output_dir);
                let _ = std::fs::create_dir_all(&dir);
                if let Err(e) = std::process::Command::new("xdg-open").arg(&dir).spawn() {
                    self.set_status(format!("Could not open folder: {e}"), true);
                }
            }
        });
        let share = Path::new(&self.settings.output_dir).join(SHARE_FILE);
        ui.label(
            RichText::new(format!(
                "Save and Copy are above each image; Ctrl+S and Ctrl+C save and copy the result. \
                 Every save also updates {} (at most {SHARE_MAX_SIDE} px), e.g. for Claude Code or \
                 Codex: \"look at {0}\".",
                share.display()
            ))
            .weak(),
        );
    }

    fn startup_section(&mut self, ui: &mut Ui) {
        let mut on = self.autostart;
        let response = ui
            .checkbox(&mut on, "Start when I log in")
            .on_hover_ui(|ui| {
                let program = autostart::program().map_or_else(|e| e, |p| p.display().to_string());
                let entry = autostart::entry_path().map_or_else(String::new, |p| p.display().to_string());
                ui.label(format!("Starts {program}, through {entry}"));
            });
        if response.changed() {
            match autostart::set_enabled(on) {
                Ok(()) => self.autostart = on,
                Err(e) => self.set_status(format!("Could not change the autostart: {e}"), true),
            }
        }
    }

    fn inference_section(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new(
                "Image-to-image and Image-to-text above the result redraw or describe the \
                 current result with an AI model and show the answer over it. Image-to-image \
                 runs online or with a model on this computer; Image-to-text online. Keys are \
                 stored in plain text with the other settings.",
            )
            .weak(),
        );
        let field_width = ui.available_width() - 90.0;
        let mut delete_env = false;
        let s = &mut self.settings.inference;

        ui.add_space(4.0);
        ui.label(RichText::new("Image-to-image").strong());
        ui.horizontal(|ui| {
            ui.label("Run");
            ComboBox::from_id_salt("image backend")
                .selected_text(s.image.backend.label())
                .show_ui(ui, |ui| {
                    for b in ImageBackend::ALL {
                        ui.selectable_value(&mut s.image.backend, b, b.label());
                    }
                });
        });
        match s.image.backend {
            ImageBackend::Fal => {
                egui::Grid::new("image inference")
                    .num_columns(2)
                    .show(ui, |ui| {
                        ui.label("API key");
                        ui.add(
                            egui::TextEdit::singleline(&mut s.image.api_key)
                                .password(true)
                                .hint_text("or set $FAL_KEY")
                                .desired_width(field_width),
                        );
                        ui.end_row();
                        ui.label("Model");
                        ui.add(
                            egui::TextEdit::singleline(&mut s.image.model)
                                .desired_width(field_width),
                        )
                        .on_hover_text(
                            "A fal.ai image editing endpoint that takes prompt and image_urls",
                        );
                        ui.end_row();
                        ui.label("Resolution");
                        ComboBox::from_id_salt("image resolution")
                            .selected_text(s.image.resolution.label())
                            .show_ui(ui, |ui| {
                                for r in Resolution::ALL {
                                    ui.selectable_value(&mut s.image.resolution, r, r.label());
                                }
                            });
                        ui.end_row();
                    });
                prompt_editor(
                    ui,
                    "image prompt",
                    &mut s.image.prompt,
                    DEFAULT_IMAGE_PROMPT,
                );
            }
            ImageBackend::Local => {
                let l = &mut s.image.local;
                ui.label(
                    RichText::new(
                        "Runs a Stable Diffusion model through Python on this computer; nothing \
                         is sent anywhere. The first run sets up a Python environment with \
                         PyTorch and diffusers and downloads the model (several GB together). \
                         A GPU makes it fast; on a CPU a run takes minutes.",
                    )
                    .weak(),
                );
                egui::Grid::new("local inference")
                    .num_columns(2)
                    .show(ui, |ui| {
                        ui.label("Python");
                        ui.add(
                            egui::TextEdit::singleline(&mut l.python)
                                .hint_text("empty: the app's own environment")
                                .desired_width(field_width),
                        )
                        .on_hover_text(format!(
                            "Leave empty and the app installs the packages into an environment \
                             of its own in {}, created with python3; a bare command name such \
                             as python3.11 creates it with that interpreter instead. Or enter \
                             the path of an interpreter that has the packages installed, e.g. \
                             ~/venv/bin/python. Changing it restarts the model.",
                            self.local_worker.env_dir().display()
                        ));
                        ui.end_row();
                        ui.label("Model");
                        ui.add(egui::TextEdit::singleline(&mut l.model).desired_width(field_width))
                            .on_hover_text(
                                "A Hugging Face model id or a local folder of a diffusers \
                                 image-to-image pipeline",
                            );
                        ui.end_row();
                        ui.label("Device");
                        ui.add(
                            egui::TextEdit::singleline(&mut l.device).desired_width(field_width),
                        )
                        .on_hover_text(
                            "auto picks the GPU if PyTorch sees one; or cuda, cuda:1, mps, \
                                 cpu",
                        );
                        ui.end_row();
                        ui.label("Size");
                        ui.add(
                            Slider::new(&mut l.size, 256..=1024)
                                .step_by(64.0)
                                .suffix(" px"),
                        )
                        .on_hover_text(
                            "Long side of the image the model works on. SDXL-Turbo is made for \
                             512; larger is slower and needs more memory.",
                        );
                        ui.end_row();
                        ui.label("Strength");
                        ui.add(Slider::new(&mut l.strength, 0.1..=0.9).fixed_decimals(2))
                            .on_hover_text(
                                "How far the redrawn image may depart from your sketch: low \
                                 keeps it nearly as it is, high draws a mostly new image",
                            );
                        ui.end_row();
                        ui.label("Steps");
                        ui.add(Slider::new(&mut l.steps, 1..=20)).on_hover_text(
                            "Inference steps; Turbo models need few. Raised automatically so \
                             that steps × strength is at least 1.",
                        );
                        ui.end_row();
                        ui.label("Seed");
                        ui.add(egui::DragValue::new(&mut l.seed).range(-1..=i64::MAX))
                            .on_hover_text("-1 picks a new random seed each run");
                        ui.end_row();
                    });
                prompt_editor(ui, "local prompt", &mut l.prompt, DEFAULT_LOCAL_PROMPT);
                ui.label(
                    RichText::new("The model reads only the first 77 words or so of the prompt.")
                        .weak(),
                );
                ui.horizontal(|ui| {
                    let running = self.local_worker.is_running();
                    if ui
                        .add_enabled(running, egui::Button::new("Stop local model"))
                        .on_hover_text(
                            "End the Python process and free the memory the model takes. The \
                             next run loads it again.",
                        )
                        .clicked()
                    {
                        self.local_worker.stop();
                    }
                    ui.weak(if running {
                        "Model process running"
                    } else {
                        "Starts with the first run"
                    });
                });
                if self.local_worker.env_exists()
                    && ui
                        .button("Delete Python environment")
                        .on_hover_text(format!(
                            "Delete {} with the installed packages (a few GB). The next run \
                             installs them again, e.g. after a graphics driver change. The \
                             downloaded model stays in the Hugging Face cache.",
                            self.local_worker.env_dir().display()
                        ))
                        .clicked()
                {
                    delete_env = true;
                }
            }
        }

        ui.add_space(8.0);
        ui.label(RichText::new("Image-to-text (DeepSeek)").strong());
        egui::Grid::new("text inference")
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("API key");
                ui.add(
                    egui::TextEdit::singleline(&mut s.text.api_key)
                        .password(true)
                        .hint_text("or set $DEEPSEEK_API_KEY")
                        .desired_width(field_width),
                );
                ui.end_row();
                ui.label("Model");
                ui.add(egui::TextEdit::singleline(&mut s.text.model).desired_width(field_width));
                ui.end_row();
            });
        ui.checkbox(&mut s.text.thinking, "Think before answering")
            .on_hover_text("More careful answers, but slower and more expensive");
        prompt_editor(ui, "text prompt", &mut s.text.prompt, DEFAULT_TEXT_PROMPT);

        if delete_env {
            self.image_task = Task::Off;
            if let Err(e) = self.local_worker.remove_env() {
                self.set_status(format!("Could not delete the environment: {e}"), true);
            }
        }
    }

    fn central(&mut self, ui: &mut Ui) {
        let rect = ui.available_rect_before_wrap();
        match self.settings.view {
            View::Camera => self.camera_pane(ui, rect),
            View::Result => self.result_pane(ui, rect),
            View::Both => {
                // A draggable divider; double-click puts it back in the middle.
                let min = (MIN_VIEW_WIDTH / rect.width()).min(0.5);
                let split_x = |split: f32| rect.left() + rect.width() * split.clamp(min, 1.0 - min);
                let x = split_x(self.settings.split);
                let handle = Rect::from_x_y_ranges(x - 4.0..=x + 4.0, rect.y_range());
                let divider = ui.interact(
                    handle,
                    ui.scope_id().with("divider"),
                    Sense::click_and_drag(),
                );
                if divider.dragged()
                    && let Some(p) = divider.interact_pointer_pos()
                {
                    self.settings.split = (p.x - rect.left()) / rect.width();
                }
                if divider.double_clicked() {
                    self.settings.split = 0.5;
                }
                self.settings.split = self.settings.split.clamp(min, 1.0 - min);
                let active = divider.hovered() || divider.dragged();
                if active {
                    ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
                }
                let x = split_x(self.settings.split);
                let (width, color) = if active {
                    (2.0, ACCENT)
                } else {
                    (1.0, Color32::from_gray(70))
                };
                ui.painter()
                    .vline(x, rect.y_range(), Stroke::new(width, color));
                self.camera_pane(
                    ui,
                    Rect::from_x_y_ranges(rect.left()..=x - 4.0, rect.y_range()),
                );
                self.result_pane(
                    ui,
                    Rect::from_x_y_ranges(x + 4.0..=rect.right(), rect.y_range()),
                );
            }
        }
    }

    /// The camera image with its buttons above it.
    fn camera_pane(&mut self, ui: &mut Ui, rect: Rect) {
        let (bar, view) = rect.split_top_bottom_at_y(rect.top() + VIEW_BAR_HEIGHT);
        let [mut copy, mut rotate, mut mirror, mut save] = [false; 4];
        view_bar(ui, bar, "Camera", |ui| {
            copy = ui
                .button("Copy")
                .on_hover_text("Copy the camera image to the clipboard")
                .clicked();
            rotate = ui
                .button("Rotate 90°")
                .on_hover_text(
                    "Turn the camera image and the result clockwise. The corners stay on the \
                     sheet.",
                )
                .clicked();
            mirror = ui
                .button("Mirror")
                .on_hover_text(
                    "Mirror the camera image left-right, e.g. for a camera that delivers \
                     mirrored pictures. The result is mirrored too.",
                )
                .clicked();
            save = ui
                .button("Save")
                .on_hover_text("Save the camera image as PNG in the export folder")
                .clicked();
        });
        let ctx = ui.ctx().clone();
        if copy {
            self.copy(&ctx, Picture::Camera);
        }
        if rotate {
            self.rotate_camera(&ctx);
        }
        if mirror {
            self.mirror_camera(&ctx);
        }
        if save {
            self.save(&ctx, Picture::Camera);
        }
        self.camera_view(ui, view);
    }

    /// The result with its buttons above it.
    fn result_pane(&mut self, ui: &mut Ui, rect: Rect) {
        let (bar, rest) = rect.split_top_bottom_at_y(rect.top() + VIEW_BAR_HEIGHT);
        let [mut copy, mut save] = [false; 2];
        let (image_was_on, text_was_on) = (self.image_task.is_on(), self.text_task.is_on());
        let (mut image_on, mut text_on) = (image_was_on, text_was_on);
        view_bar(ui, bar, "Result", |ui| {
            copy = ui
                .button("Copy")
                .on_hover_text("Copy the result to the clipboard (Ctrl+C)")
                .clicked();
            save = ui
                .button("Save")
                .on_hover_text("Save the result as PNG in the export folder (Ctrl+S)")
                .clicked();
            ui.toggle_value(&mut image_on, "Image-to-image")
                .on_hover_text(
                    "Redraw the result with the image model (prompt under Inference on the left) \
                     and show it over the result. Every time it is switched on, it runs again.",
                );
            ui.toggle_value(&mut text_on, "Image-to-text")
                .on_hover_text(
                    "Ask the vision model about the result and show its answer over it. Every \
                     time it is switched on, it runs again.",
                );
        });
        // The redrawn image's opacity, in a second row while image-to-image is on.
        let view = if image_on {
            let (row, view) = rest.split_top_bottom_at_y(rest.top() + VIEW_BAR_HEIGHT);
            let layout = egui::Layout::left_to_right(Align::Center);
            ui.scope_builder(egui::UiBuilder::new().max_rect(row).layout(layout), |ui| {
                ui.label("Opacity");
                ui.add(
                    Slider::new(&mut self.settings.inference.opacity, 0.0..=1.0)
                        .custom_formatter(|v, _| format!("{:.0} %", v * 100.0))
                        .custom_parser(|s| {
                            let percent = s.trim().trim_end_matches('%').trim();
                            percent.parse::<f64>().ok().map(|p| p / 100.0)
                        }),
                )
                .on_hover_text("0 % shows only your result, 100 % only the redrawn image");
            });
            view
        } else {
            rest
        };
        let ctx = ui.ctx().clone();
        if copy {
            self.copy(&ctx, Picture::Result);
        }
        if save {
            self.save(&ctx, Picture::Result);
        }
        if image_on != image_was_on {
            self.set_image_inference(&ctx, image_on);
        }
        if text_on != text_was_on {
            self.set_text_inference(&ctx, text_on);
        }
        self.result_view(ui, view);
        self.inference_overlays(ui, view);
    }

    /// Over the result view: the image-to-text answer along the top, and in the middle a box per
    /// request that is running (with a cancel button) or failed.
    fn inference_overlays(&mut self, ui: &mut Ui, view: Rect) {
        let inner = view.shrink(VIEW_MARGIN);
        if !inner.is_positive() {
            return;
        }
        let ctx = ui.ctx().clone();
        if let Task::Done(answer) = &self.text_task {
            // Below the "FROZEN" label.
            let top = if self.frozen { 26.0 } else { 0.0 };
            egui::Area::new(egui::Id::unique("image-to-text answer"))
                .fixed_pos(inner.left_top() + vec2(0.0, top))
                .constrain_to(inner)
                .show(&ctx, |ui| {
                    let frame = egui::Frame::popup(ui.style()).inner_margin(egui::Margin::same(10));
                    frame.show(ui, |ui| {
                        ui.set_width(inner.width() - 22.0);
                        ui.horizontal(|ui| {
                            ui.strong("Image-to-text");
                            ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                                if ui.button("Copy").on_hover_text("Copy the answer").clicked() {
                                    ctx.copy_text(answer.clone());
                                }
                            });
                        });
                        egui::ScrollArea::vertical()
                            .max_height((inner.height() - top) * 0.4)
                            .show(ui, |ui| {
                                // Read-only, but selectable.
                                ui.add(
                                    egui::TextEdit::multiline(&mut answer.as_str())
                                        .desired_width(f32::INFINITY)
                                        .desired_rows(1)
                                        .frame(egui::Frame::NONE),
                                );
                            });
                    });
                });
        }

        let shown = [
            matches!(self.image_task, Task::Running(_) | Task::Failed(_)),
            matches!(self.text_task, Task::Running(_) | Task::Failed(_)),
        ];
        if !shown.contains(&true) {
            return;
        }
        let mut actions = [None, None];
        egui::Area::new(egui::Id::unique("inference status"))
            .pivot(Align2::CENTER_CENTER)
            .fixed_pos(inner.center())
            .constrain_to(inner)
            .show(&ctx, |ui| {
                let frame = egui::Frame::popup(ui.style()).inner_margin(egui::Margin::same(12));
                frame.show(ui, |ui| {
                    ui.set_max_width((inner.width() - 24.0).min(420.0));
                    actions[0] = task_status(ui, "Image-to-image", &self.image_task);
                    if shown[0] && shown[1] {
                        ui.separator();
                    }
                    actions[1] = task_status(ui, "Image-to-text", &self.text_task);
                });
            });
        match actions[0] {
            Some(TaskAction::Retry) => self.set_image_inference(&ctx, true),
            Some(TaskAction::Stop) => self.set_image_inference(&ctx, false),
            None => {}
        }
        match actions[1] {
            Some(TaskAction::Retry) => self.set_text_inference(&ctx, true),
            Some(TaskAction::Stop) => self.set_text_inference(&ctx, false),
            None => {}
        }
    }

    fn camera_view(&mut self, ui: &mut Ui, rect: Rect) {
        let response = ui.allocate_rect(rect, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(4), Color32::from_gray(24));
        let Some(tex) = self.preview.clone() else {
            let error = self
                .capture
                .as_ref()
                .and_then(|c| c.status.lock().unwrap().error.clone());
            let text = if self.settings.use_stream || self.stopped() {
                self.capture_problem()
                    .unwrap_or_else(|| "Waiting for the stream…".into())
            } else if self.devices.is_empty() {
                "No camera found".to_string()
            } else if let Some(e) = error {
                format!("{e}\nPick another camera on the left or close the other application.")
            } else {
                "Waiting for camera…".to_string()
            };
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                text,
                FontId::proportional(18.0),
                Color32::GRAY,
            );
            return;
        };
        let size = tex.size_vec2();

        // A left drag that starts on a corner handle moves the corner, one that starts within the
        // outline moves the outline; any other drag pans.
        if response.drag_started() {
            let img_rect = self.camera_zoom.image_rect(rect, size);
            let corners = self.settings.corners;
            let pts = corners.map(|c| to_screen(img_rect, c));
            let origin = ui.input(|i| i.pointer.press_origin());
            self.drag = origin
                .filter(|_| {
                    self.placing.is_empty() && response.drag_started_by(PointerButton::Primary)
                })
                .and_then(|o| match nearest_corner(&pts, o) {
                    Some(i) => Some(CropDrag::Corner(i, pts[i] - o)),
                    None => inside(&pts, o).then(|| {
                        let grab = (o - img_rect.min) / img_rect.size();
                        CropDrag::Outline(corners, [grab.x, grab.y])
                    }),
                });
            match self.drag {
                Some(CropDrag::Corner(i, _)) => self.selected_corner = Some(i),
                Some(CropDrag::Outline(..)) => self.selected_corner = None,
                None => {}
            }
        }
        let panning = response.dragged()
            && self.drag.is_none()
            && !response.dragged_by(PointerButton::Secondary);
        self.camera_zoom.update(ui, &response, rect, size, panning);
        let img_rect = self.camera_zoom.image_rect(rect, size);
        painter.image(tex.id(), img_rect, unit_uv(), Color32::WHITE);
        let source = self
            .camera_zoom
            .zoomed()
            .then(|| self.pipeline.latest_frame())
            .flatten();
        self.camera_zoom.draw_detail(
            &painter,
            "camera detail",
            source.as_ref(),
            size,
            rect,
            img_rect,
        );

        if response.dragged()
            && let (Some(drag), Some(pos)) = (self.drag, response.interact_pointer_pos())
        {
            match drag {
                CropDrag::Corner(i, offset) => {
                    self.settings.corners[i] = to_norm(img_rect, pos + offset);
                }
                CropDrag::Outline(start, [gx, gy]) => {
                    let n = (pos - img_rect.min) / img_rect.size();
                    self.settings.corners = shifted(start, [n.x - gx, n.y - gy]);
                }
            }
        }
        if response.drag_stopped() {
            self.drag = None;
        }
        // Right-clicks place a new outline corner by corner; when four corners exist, the first
        // right-click starts over.
        if response.secondary_clicked()
            && let Some(pos) = response.interact_pointer_pos()
            && img_rect.contains(pos)
        {
            self.placing.push(to_norm(img_rect, pos));
            self.selected_corner = None;
            if let Ok(placed) = <[[f32; 2]; 4]>::try_from(self.placing.as_slice()) {
                self.settings.corners = order_normalized(placed, size);
                self.placing.clear();
            }
        }
        let pts = self.settings.corners.map(|c| to_screen(img_rect, c));
        if response.clicked() {
            self.selected_corner = response
                .interact_pointer_pos()
                .filter(|_| self.placing.is_empty())
                .and_then(|p| nearest_corner(&pts, p));
        }
        if response.clicked() || response.drag_started() {
            // Hand the arrow keys over to corner nudging.
            ui.memory_mut(|m| {
                if let Some(id) = m.focused() {
                    m.surrender_focus(id);
                }
            });
        }
        let pointer = response.hover_pos();
        let hovered = pointer
            .filter(|_| self.placing.is_empty())
            .and_then(|p| nearest_corner(&pts, p));
        let over_outline = hovered.is_none()
            && pointer.is_some_and(|p| self.placing.is_empty() && inside(&pts, p));
        if self.drag.is_some() || (panning && self.camera_zoom.zoomed()) {
            ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
        } else if hovered.is_some() || over_outline {
            ui.ctx().set_cursor_icon(CursorIcon::Grab);
        }

        if self.placing.is_empty() {
            dim_outside(&painter, img_rect, pts);
            painter.add(Shape::closed_line(pts.to_vec(), Stroke::new(1.5, ACCENT)));
            painter.line_segment([pts[0], pts[1]], Stroke::new(3.0, TOP_EDGE));
            let center = pts.iter().fold(Vec2::ZERO, |acc, p| acc + p.to_vec2()) / 4.0;
            for (i, &p) in pts.iter().enumerate() {
                let active = self.selected_corner == Some(i) || hovered == Some(i);
                let fill = if active {
                    ACCENT
                } else {
                    Color32::from_black_alpha(160)
                };
                painter.circle_filled(p, HANDLE_RADIUS, fill);
                painter.circle_stroke(p, HANDLE_RADIUS, Stroke::new(2.0, ACCENT));
                // Label outside the quad so it doesn't cover the content.
                let away = (p.to_vec2() - center).normalized() * 18.0;
                painter.text(
                    p + away,
                    Align2::CENTER_CENTER,
                    CORNER_LABELS[i],
                    FontId::monospace(13.0),
                    ACCENT,
                );
            }
            // The crop's own size in camera pixels, which the result keeps at native resolution.
            if let Some((w, h)) = self.frame_size() {
                let px = self.settings.corners.map(|[x, y]| [(x * w) as f64, (y * h) as f64]);
                let (w, h) = quad_size(px);
                let text = pixel_size(w.round() as usize, h.round() as usize);
                draw_tag(&painter, center.to_pos2(), Align2::CENTER_CENTER, text);
            }
        } else {
            // The new outline so far, with a rubber band to the pointer.
            let placed: Vec<Pos2> = self
                .placing
                .iter()
                .map(|&c| to_screen(img_rect, c))
                .collect();
            let line = placed.iter().copied().chain(pointer).collect();
            painter.add(Shape::line(line, Stroke::new(1.5, ACCENT)));
            for (i, &p) in placed.iter().enumerate() {
                painter.circle_filled(p, HANDLE_RADIUS, ACCENT);
                painter.text(
                    p + vec2(0.0, -18.0),
                    Align2::CENTER_CENTER,
                    (i + 1).to_string(),
                    FontId::monospace(13.0),
                    ACCENT,
                );
            }
        }

        if let Some(frame) = self.pipeline.latest_frame() {
            draw_size(&painter, rect, img_rect, pixel_size(frame.width, frame.height));
        }

        let loupe_corner = match self.drag {
            Some(CropDrag::Corner(i, _)) => Some(i),
            _ => self.selected_corner,
        };
        if let Some(i) = loupe_corner {
            let minimap = self.camera_zoom.zoomed().then(|| minimap_rect(rect, size));
            draw_loupe(
                &painter,
                &tex,
                rect,
                self.settings.corners[i],
                pts[i],
                minimap,
            );
        }

        // The image shown is the last one received; say so when the source is gone.
        let visible = img_rect.intersect(rect);
        if let Some(problem) = self.capture_problem() {
            let galley = painter.layout(
                problem,
                FontId::proportional(14.0),
                Color32::WHITE,
                visible.width() - 40.0,
            );
            let banner = Rect::from_min_size(
                visible.left_top() + vec2(8.0, 8.0),
                galley.size() + vec2(16.0, 10.0),
            );
            painter.rect_filled(
                banner,
                CornerRadius::same(4),
                Color32::from_black_alpha(200),
            );
            painter.galley(banner.min + vec2(8.0, 5.0), galley, Color32::WHITE);
        }

        let source_width = source.map_or(size.x, |s| s.width as f32);
        let idle = !response.dragged() && response.hovered();
        self.camera_zoom
            .draw_overlay(&painter, &tex, rect, img_rect, source_width, idle);
        if let Some(p) = pointer.filter(|p| idle && hovered.is_none() && img_rect.contains(*p)) {
            let text = match self.placing.len() {
                0 if over_outline => "Drag: move · Right-click: set corner".to_string(),
                0 => "Right-click: set corner".to_string(),
                n => format!("Right-click: corner {} of 4 · Esc: cancel", n + 1),
            };
            // Beside the pointer, on the side with more room.
            let h = if p.x > rect.center().x {
                Align::Max
            } else {
                Align::Min
            };
            let v = if p.y > rect.bottom() - 60.0 {
                Align::Max
            } else {
                Align::Min
            };
            let offset = vec2(
                if h == Align::Max { -14.0 } else { 14.0 },
                if v == Align::Max { -10.0 } else { 20.0 },
            );
            draw_tag(&painter, p + offset, Align2([h, v]), text);
        }
    }

    fn result_view(&mut self, ui: &mut Ui, rect: Rect) {
        let response = ui.allocate_rect(rect, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(4), Color32::from_gray(24));
        if let Some(e) = self.pipeline.error() {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                e,
                FontId::proportional(16.0),
                ui.visuals().error_fg_color,
            );
            return;
        }
        let Some(tex) = self.result_tex.clone() else {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "No result yet",
                FontId::proportional(18.0),
                Color32::GRAY,
            );
            return;
        };
        let size = tex.size_vec2();
        self.result_zoom
            .update(ui, &response, rect, size, response.dragged());
        let img_rect = self.result_zoom.image_rect(rect, size);
        painter.image(tex.id(), img_rect, unit_uv(), Color32::WHITE);
        let source = self.result.as_ref().map(|(image, _)| image.clone());
        self.result_zoom.draw_detail(
            &painter,
            "result detail",
            source.as_ref(),
            size,
            rect,
            img_rect,
        );
        if let Task::Done(redrawn) = &self.image_task {
            // Stretched over the result: the model keeps the composition, but its output size
            // only roughly has the result's aspect ratio.
            let tint = Color32::WHITE.gamma_multiply(self.settings.inference.opacity);
            painter.add(turned_image(redrawn.id(), img_rect, self.image_turn, tint));
        }
        if response.dragged() && self.result_zoom.zoomed() {
            ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
        }
        painter.rect_stroke(
            img_rect,
            CornerRadius::ZERO,
            Stroke::new(1.0, Color32::from_gray(80)),
            StrokeKind::Outside,
        );
        if let Some(image) = &source {
            let mut text = pixel_size(image.width, image.height);
            if let Task::Done(redrawn) = &self.image_task {
                // Shown turned along with the result.
                let [mut w, mut h] = redrawn.size();
                if self.image_turn.quarter_turns % 2 == 1 {
                    std::mem::swap(&mut w, &mut h);
                }
                text += &format!("\nredrawn {}", pixel_size(w, h));
            }
            draw_size(&painter, rect, img_rect, text);
        }
        if self.frozen {
            painter.text(
                rect.left_top() + vec2(16.0, 16.0),
                Align2::LEFT_TOP,
                "FROZEN",
                FontId::proportional(14.0),
                ACCENT,
            );
        }
        let source_width = source.map_or(size.x, |s| s.width as f32);
        let idle = !response.dragged() && response.hovered();
        self.result_zoom
            .draw_overlay(&painter, &tex, rect, img_rect, source_width, idle);
    }
}

impl eframe::App for OverheadApp {
    /// Pauses the pipeline while the window can't be seen: minimized, on another workspace or,
    /// if the compositor tells, covered. eframe then skips `ui` and runs only this, with the
    /// input still that of the last frame shown.
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let hidden = ctx.input(|i| i.time) == self.shown_time;
        self.pipeline.set_paused(hidden);
        if hidden {
            // Showing the window again normally brings a new frame by itself; this is a fallback.
            ctx.request_repaint_after(Duration::from_secs(1));
        }
    }

    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.shown_time = ctx.input(|i| i.time);
        self.poll(&ctx);
        self.handle_shortcuts(&ctx);

        egui::Panel::top("toolbar").show(ui, |ui| self.toolbar(ui));
        egui::Panel::bottom("status").show(ui, |ui| self.status_bar(ui));
        egui::Panel::left("settings")
            .resizable(true)
            .default_size(360.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.settings_panel(ui));
            });
        egui::CentralPanel::default().show(ui, |ui| self.central(ui));

        self.pipeline
            .set_settings(&process_settings(&self.settings));
        // Keep status texts (capture errors, timeouts) fresh even without new frames.
        ctx.request_repaint_after(Duration::from_millis(500));
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        self.remember_corners();
        eframe::set_value(storage, eframe::APP_KEY, &self.settings);
    }

    fn on_exit(&mut self) {
        // A run in progress is dropped with the app; don't leave Python finishing it.
        self.image_task = Task::Off;
        self.local_worker.stop();
    }
}

/// A row of buttons above a view, with the view's name on the right.
fn view_bar(ui: &mut Ui, bar: Rect, name: &str, add_buttons: impl FnOnce(&mut Ui)) {
    let layout = egui::Layout::left_to_right(Align::Center);
    ui.scope_builder(egui::UiBuilder::new().max_rect(bar).layout(layout), |ui| {
        add_buttons(ui);
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            ui.weak(name);
        });
    });
}

/// What the user asked of a request in the status box.
#[derive(Clone, Copy)]
enum TaskAction {
    Retry,
    /// Cancel a running request or dismiss a failed one; either switches the mode off.
    Stop,
}

/// A running request with a spinner and a cancel button, or why it failed. Nothing otherwise.
fn task_status<T, D>(ui: &mut Ui, name: &str, task: &Task<T, D>) -> Option<TaskAction> {
    let mut action = None;
    match task {
        Task::Running(job) => {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.strong(name);
                ui.label(format!("{} {} s", job.stage(), job.elapsed().as_secs()));
            });
            if ui.button("Cancel").clicked() {
                action = Some(TaskAction::Stop);
            }
        }
        Task::Failed(error) => {
            ui.label(
                RichText::new(format!("{name} failed"))
                    .strong()
                    .color(ui.visuals().error_fg_color),
            );
            ui.label(error);
            ui.horizontal(|ui| {
                if ui.button("Retry").clicked() {
                    action = Some(TaskAction::Retry);
                }
                if ui.button("Close").clicked() {
                    action = Some(TaskAction::Stop);
                }
            });
        }
        Task::Off | Task::Done(_) => {}
    }
    action
}

/// A multi-line prompt with a button that restores `default`.
fn prompt_editor(ui: &mut Ui, id: &str, prompt: &mut String, default: &str) {
    ui.horizontal(|ui| {
        ui.label("Prompt");
        if ui
            .add_enabled(prompt != default, egui::Button::new("Reset"))
            .on_hover_text("Restore the default prompt")
            .clicked()
        {
            *prompt = default.to_string();
        }
    });
    ui.add(
        egui::TextEdit::multiline(prompt)
            .id_salt(id)
            .desired_rows(4)
            .desired_width(f32::INFINITY),
    );
}

fn process_settings(s: &Settings) -> ProcessSettings {
    ProcessSettings {
        corners: s.corners,
        sheet: s.sheet.clone(),
        enhance: s.enhance.clone(),
    }
}

/// A texture drawn into `rect` after turning it by `o`, the way [`RgbImage::oriented`] turns
/// an image.
fn turned_image(tex: egui::TextureId, rect: Rect, o: FrameOrientation, tint: Color32) -> Shape {
    let mut mesh = Mesh::with_texture(tex);
    for uv in [
        pos2(0.0, 0.0),
        pos2(1.0, 0.0),
        pos2(1.0, 1.0),
        pos2(0.0, 1.0),
    ] {
        let [x, y] = turned_point(o, [uv.x, uv.y]);
        mesh.vertices.push(egui::epaint::Vertex {
            pos: rect.min + vec2(x, y) * rect.size(),
            uv,
            color: tint,
        });
    }
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    Shape::mesh(mesh)
}

/// Where a normalized image point ends up when the image is turned by `o`.
fn turned_point(o: FrameOrientation, [x, y]: [f32; 2]) -> [f32; 2] {
    let mut p = if o.mirror { [1.0 - x, y] } else { [x, y] };
    for _ in 0..o.quarter_turns % 4 {
        p = [1.0 - p[1], p[0]];
    }
    p
}

fn unit_uv() -> Rect {
    Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0))
}

/// Largest rect with the aspect ratio of `size` that fits centered into `outer`.
fn fit(outer: Rect, size: Vec2) -> Rect {
    let scale = (outer.width() / size.x).min(outer.height() / size.y);
    Rect::from_center_size(outer.center(), size * scale)
}

/// Screen position of a normalized image point.
fn to_screen(img_rect: Rect, p: [f32; 2]) -> Pos2 {
    img_rect.min + vec2(p[0], p[1]) * img_rect.size()
}

/// Normalized image point at a screen position, clamped to the image.
fn to_norm(img_rect: Rect, p: Pos2) -> [f32; 2] {
    let n = (p - img_rect.min) / img_rect.size();
    [n.x.clamp(0.0, 1.0), n.y.clamp(0.0, 1.0)]
}

/// Whether `pos` lies within the outline through `pts`, which may be concave or crossed.
fn inside(pts: &[Pos2; 4], pos: Pos2) -> bool {
    // Even-odd rule: count the edges crossing the ray from `pos` to the right.
    (0..4)
        .filter(|&i| {
            let (a, b) = (pts[i], pts[(i + 1) % 4]);
            (a.y > pos.y) != (b.y > pos.y)
                && pos.x < a.x + (pos.y - a.y) / (b.y - a.y) * (b.x - a.x)
        })
        .count()
        % 2
        == 1
}

/// `corners` (normalized) moved by `by`, but no further than the image's edges, so the outline
/// keeps its shape.
fn shifted(corners: [[f32; 2]; 4], mut by: [f32; 2]) -> [[f32; 2]; 4] {
    for (axis, d) in by.iter_mut().enumerate() {
        let lo = corners.iter().map(|c| c[axis]).fold(f32::INFINITY, f32::min);
        let hi = corners.iter().map(|c| c[axis]).fold(f32::NEG_INFINITY, f32::max);
        // Not `clamp`, which panics should the corners stick out of the image.
        *d = d.max(-lo).min(1.0 - hi);
    }
    corners.map(|[x, y]| [x + by[0], y + by[1]])
}

/// The corner handle within grabbing distance of `pos`, the nearest one if several are.
fn nearest_corner(pts: &[Pos2; 4], pos: Pos2) -> Option<usize> {
    (0..4)
        .map(|i| (i, pts[i].distance(pos)))
        .filter(|(_, d)| *d <= GRAB_RADIUS)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

/// Moves the corners along with a quarter turn of the camera image and reorders them so that the
/// result turns clockwise too instead of keeping its orientation.
fn rotated_corners(corners: [[f32; 2]; 4]) -> [[f32; 2]; 4] {
    let turn = |[x, y]: [f32; 2]| [1.0 - y, x];
    let c = corners.map(turn);
    [c[3], c[0], c[1], c[2]]
}

/// Puts corners clicked in any order into TL, TR, BR, BL order, judged in the pixels of an image
/// of `size`.
fn order_normalized(corners: [[f32; 2]; 4], size: Vec2) -> [[f32; 2]; 4] {
    let px = corners.map(|[x, y]| [(x * size.x) as f64, (y * size.y) as f64]);
    order_corners(px).map(|[x, y]| [(x / size.x as f64) as f32, (y / size.y as f64) as f32])
}

/// Where the minimap of an image of `size` goes: bottom-right in `view`, at most a third of it.
fn minimap_rect(view: Rect, size: Vec2) -> Rect {
    let bounds = Rect::from_min_size(Pos2::ZERO, MINIMAP_SIZE.min(view.size() / 3.0));
    let map = fit(bounds, size).size();
    Rect::from_min_size(view.right_bottom() - map - Vec2::splat(VIEW_MARGIN), map)
}

/// Small text on a dark background, placed at `pos` according to `align`.
fn draw_tag(painter: &egui::Painter, pos: Pos2, align: Align2, text: String) {
    let galley = painter.layout_no_wrap(text, FontId::proportional(12.0), Color32::WHITE);
    let rect = align.anchor_size(pos, galley.size() + vec2(8.0, 4.0));
    painter.rect_filled(rect, CornerRadius::same(3), Color32::from_black_alpha(200));
    painter.galley(rect.min + vec2(4.0, 2.0), galley, Color32::WHITE);
}

/// The pixel size of the picture behind a view, in the bottom left corner of the visible image.
/// It is only painted, so copying or saving the picture leaves it out.
fn draw_size(painter: &egui::Painter, view: Rect, img_rect: Rect, text: String) {
    let visible = img_rect.intersect(view.shrink(VIEW_MARGIN));
    if visible.is_positive() {
        draw_tag(painter, visible.left_bottom() + vec2(6.0, -6.0), Align2::LEFT_BOTTOM, text);
    }
}

fn pixel_size(width: usize, height: usize) -> String {
    format!("{width} × {height} px")
}

/// Darkens the camera image outside the selected quad.
fn dim_outside(painter: &egui::Painter, img_rect: Rect, pts: [Pos2; 4]) {
    // Sort into screen-clockwise order so each quad corner pairs with the nearest image corner,
    // independent of how the user rotated the corner assignment.
    let q =
        order_corners(pts.map(|p| [p.x as f64, p.y as f64])).map(|[x, y]| pos2(x as f32, y as f32));
    let r = [
        img_rect.left_top(),
        img_rect.right_top(),
        img_rect.right_bottom(),
        img_rect.left_bottom(),
    ];
    let color = Color32::from_black_alpha(140);
    let mut mesh = Mesh::default();
    for i in 0..4 {
        let j = (i + 1) % 4;
        let base = mesh.vertices.len() as u32;
        for p in [r[i], r[j], q[j], q[i]] {
            mesh.colored_vertex(p, color);
        }
        mesh.add_triangle(base, base + 1, base + 2);
        mesh.add_triangle(base, base + 2, base + 3);
    }
    painter.add(Shape::mesh(mesh));
}

/// Magnified view around a corner for precise placement, in the view corner farthest from the
/// handle that `avoid` (the minimap) leaves free.
fn draw_loupe(
    painter: &egui::Painter,
    tex: &TextureHandle,
    view: Rect,
    corner: [f32; 2],
    screen: Pos2,
    avoid: Option<Rect>,
) {
    const SIZE: f32 = 180.0;
    const HALF_TEXELS: f32 = 24.0;
    let inner = view.shrink(VIEW_MARGIN);
    let spots = [
        inner.left_top(),
        inner.right_top() - vec2(SIZE, 0.0),
        inner.left_bottom() - vec2(0.0, SIZE),
        inner.right_bottom() - Vec2::splat(SIZE),
    ]
    .map(|min| Rect::from_min_size(min, Vec2::splat(SIZE)));
    let Some(rect) = spots
        .into_iter()
        .filter(|r| avoid.is_none_or(|a| !r.intersects(a)))
        .max_by(|a, b| {
            a.center()
                .distance(screen)
                .total_cmp(&b.center().distance(screen))
        })
    else {
        return;
    };
    let [tw, th] = tex.size().map(|v| v as f32);
    let half = vec2(HALF_TEXELS / tw, HALF_TEXELS / th);
    let uv = Rect::from_min_max(
        pos2(corner[0], corner[1]) - half,
        pos2(corner[0], corner[1]) + half,
    );
    painter.rect_filled(rect, CornerRadius::ZERO, Color32::BLACK);
    painter.image(tex.id(), rect, uv, Color32::WHITE);
    let c = rect.center();
    let stroke = Stroke::new(1.0, ACCENT);
    painter.line_segment([pos2(rect.left(), c.y), pos2(c.x - 6.0, c.y)], stroke);
    painter.line_segment([pos2(c.x + 6.0, c.y), pos2(rect.right(), c.y)], stroke);
    painter.line_segment([pos2(c.x, rect.top()), pos2(c.x, c.y - 6.0)], stroke);
    painter.line_segment([pos2(c.x, c.y + 6.0), pos2(c.x, rect.bottom())], stroke);
    painter.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(2.0, ACCENT),
        StrokeKind::Outside,
    );
}

fn default_output_dir() -> String {
    let pictures = std::process::Command::new("xdg-user-dir")
        .arg("PICTURES")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| PathBuf::from(s.trim()))
        .filter(|p| p.is_dir())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Pictures")))
        .unwrap_or_else(|| PathBuf::from("."));
    pictures
        .join("overheadcamera")
        .to_string_lossy()
        .into_owned()
}

fn expand_home(path: &str) -> PathBuf {
    match (path.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ => PathBuf::from(path),
    }
}

/// Saves `image` as `<name>_<timestamp>.png` in `dir` and a smaller copy as [`SHARE_FILE`].
fn save_png(image: &RgbImage, grayscale: bool, dir: &Path, name: &str) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let stamp = chrono::Local::now().format("%Y-%m-%d_%H-%M-%S");
    let mut path = dir.join(format!("{name}_{stamp}.png"));
    let mut n = 1;
    while path.exists() {
        path = dir.join(format!("{name}_{stamp}_{n}.png"));
        n += 1;
    }
    let (w, h) = (image.width as u32, image.height as u32);
    let img = if grayscale {
        let luma = image.data.as_chunks::<3>().0.iter().map(|p| p[0]).collect();
        image::DynamicImage::ImageLuma8(image::GrayImage::from_raw(w, h, luma).unwrap())
    } else {
        image::DynamicImage::ImageRgb8(image::RgbImage::from_raw(w, h, image.data.clone()).unwrap())
    };
    img.save(&path).map_err(|e| e.to_string())?;

    let share = if w.max(h) > SHARE_MAX_SIDE {
        img.resize(
            SHARE_MAX_SIDE,
            SHARE_MAX_SIDE,
            image::imageops::FilterType::Lanczos3,
        )
    } else {
        img
    };
    // Written under another name first so that readers never see a half-written file.
    let partial = dir.join(".latest-partial.png");
    share.save(&partial).map_err(|e| e.to_string())?;
    std::fs::rename(&partial, dir.join(SHARE_FILE)).map_err(|e| e.to_string())?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zoom_keeps_the_point_under_the_pointer() {
        let view = Rect::from_min_size(Pos2::ZERO, vec2(824.0, 624.0));
        let size = vec2(4000.0, 3000.0);
        let mut zp = ZoomPan::default();
        // The whole image is fitted into the 800×600 area inside the margin.
        assert_eq!(
            zp.image_rect(view, size),
            Rect::from_min_size(pos2(12.0, 12.0), vec2(800.0, 600.0))
        );

        let pointer = pos2(212.0, 162.0);
        let before = to_norm(zp.image_rect(view, size), pointer);
        zp.zoom_at(pointer, 3.0, view, size);
        zp.clamp(view, size);
        assert_eq!(zp.zoom, 3.0);
        let after = to_norm(zp.image_rect(view, size), pointer);
        assert!((after[0] - before[0]).abs() < 1e-5 && (after[1] - before[1]).abs() < 1e-5);

        // Panning past the edge stops with the image edge at the view edge.
        zp.center = vec2(-1.0, 2.0);
        zp.clamp(view, size);
        let shown = zp.image_rect(view, size);
        assert!((shown.left() - 12.0).abs() < 1e-3 && (shown.bottom() - 612.0).abs() < 1e-3);

        // Zoom is limited to MAX_PIXEL_SIZE points per image pixel, and never below fitting.
        zp.zoom_at(pointer, 1e6, view, size);
        assert_eq!(zp.image_rect(view, size).width(), size.x * MAX_PIXEL_SIZE);
        zp.zoom_at(pointer, 1e-6, view, size);
        zp.clamp(view, size);
        assert_eq!(zp.zoom, 1.0);
        assert_eq!(zp.center, vec2(0.5, 0.5));
    }

    #[test]
    fn rotated_corners_turn_the_result_clockwise() {
        let corners = [[0.125, 0.25], [0.75, 0.25], [0.75, 0.875], [0.125, 0.875]];
        // The old bottom-left corner becomes the result's top-left, so the result turns clockwise.
        assert_eq!(
            rotated_corners(corners),
            [[0.125, 0.125], [0.75, 0.125], [0.75, 0.75], [0.125, 0.75]]
        );
    }

    #[test]
    fn turned_points_land_on_the_turned_pixels() {
        // 3×2 image, pixel value = index.
        let img = RgbImage::from_raw(3, 2, (0..6u8).flat_map(|i| [i; 3]).collect());
        for quarter_turns in 0..4 {
            for mirror in [false, true] {
                let o = FrameOrientation {
                    quarter_turns,
                    mirror,
                };
                let turned = img.oriented(o);
                let (w, h) = (turned.width as f32, turned.height as f32);
                for i in 0..6 {
                    let center = [(i % 3) as f32 + 0.5, (i / 3) as f32 + 0.5];
                    let [x, y] = turned_point(o, [center[0] / 3.0, center[1] / 2.0]);
                    let (tx, ty) = ((x * w) as usize, (y * h) as usize);
                    assert_eq!(turned.data[(ty * turned.width + tx) * 3], i as u8, "{o:?}");
                }
            }
        }
    }

    #[test]
    fn clicked_corners_are_ordered() {
        // Clicked as BR, TL, BL, TR on a wide image.
        let clicked = [[0.8, 0.9], [0.2, 0.1], [0.1, 0.8], [0.9, 0.2]];
        let ordered = order_normalized(clicked, vec2(1600.0, 900.0));
        assert_eq!(ordered, [[0.2, 0.1], [0.9, 0.2], [0.8, 0.9], [0.1, 0.8]]);
    }

    #[test]
    fn inside_follows_the_outline() {
        // A dart: concave at its bottom-right corner.
        let pts = [pos2(0.0, 0.0), pos2(100.0, 0.0), pos2(40.0, 40.0), pos2(0.0, 100.0)];
        assert!(inside(&pts, pos2(10.0, 10.0)));
        assert!(inside(&pts, pos2(10.0, 80.0)));
        assert!(!inside(&pts, pos2(60.0, 60.0)));
        assert!(!inside(&pts, pos2(-1.0, 10.0)));
        assert!(!inside(&pts, pos2(10.0, -1.0)));
    }

    #[test]
    fn shifted_outline_keeps_its_shape_at_the_edges() {
        let c = [[0.2, 0.1], [0.9, 0.2], [0.8, 0.9], [0.1, 0.8]];
        let near = |a: [[f32; 2]; 4], b: [[f32; 2]; 4]| {
            a.iter()
                .zip(&b)
                .all(|(p, q)| (p[0] - q[0]).abs() < 1e-6 && (p[1] - q[1]).abs() < 1e-6)
        };
        assert!(near(
            shifted(c, [0.05, -0.05]),
            [[0.25, 0.05], [0.95, 0.15], [0.85, 0.85], [0.15, 0.75]]
        ));
        // Stops at the right and top edges.
        assert!(near(
            shifted(c, [0.5, -0.5]),
            [[0.3, 0.0], [1.0, 0.1], [0.9, 0.8], [0.2, 0.7]]
        ));
    }

    #[test]
    fn save_png_never_overwrites_and_keeps_gray_small() {
        let dir = std::env::temp_dir().join(format!("overheadcamera-test-{}", std::process::id()));
        let mut img = RgbImage::new(4, 3);
        img.data.fill(200);
        let a = save_png(&img, true, &dir, "sketch").unwrap();
        let b = save_png(&img, false, &dir, "sketch").unwrap();
        assert_ne!(a, b);
        let gray = image::open(&a).unwrap();
        assert_eq!(gray.color(), image::ColorType::L8);
        assert_eq!((gray.width(), gray.height()), (4, 3));
        assert_eq!(image::open(&b).unwrap().color(), image::ColorType::Rgb8);
        assert_eq!(image::open(dir.join(SHARE_FILE)).unwrap().width(), 4);

        let wide = RgbImage::new(3200, 100);
        let c = save_png(&wide, true, &dir, "sketch").unwrap();
        assert_eq!(image::open(&c).unwrap().width(), 3200);
        let shared = image::open(dir.join(SHARE_FILE)).unwrap();
        assert_eq!((shared.width(), shared.height()), (SHARE_MAX_SIDE, 49));
        assert_eq!(shared.color(), image::ColorType::L8);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
