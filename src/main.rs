//! Live digitizer for sketches drawn under an overhead USB camera.

mod app;
mod autostart;
mod camera;
mod detect;
mod enhance;
mod img;
mod inference;
mod pipeline;
mod rtsp;
mod sheet;
mod stack;
mod warp;

use eframe::egui;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Overhead Camera")
            // Matches overheadcamera.desktop, which gives the window its icon on Wayland.
            .with_app_id("overheadcamera")
            .with_icon(
                eframe::icon_data::from_png_bytes(include_bytes!("../assets/overheadcamera.png"))
                    .expect("the icon is a valid PNG"),
            )
            .with_inner_size([1500.0, 950.0])
            .with_min_inner_size([900.0, 600.0]),
        ..Default::default()
    };
    eframe::run_native(
        "overheadcamera",
        options,
        Box::new(|cc| Ok(Box::new(app::OverheadApp::new(cc)))),
    )
}
