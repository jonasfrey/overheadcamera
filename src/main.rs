//! Live digitizer for sketches drawn under an overhead USB camera.

mod app;
mod autostart;
mod camera;
mod detect;
mod enhance;
mod img;
mod inference;
mod menu;
mod pipeline;
mod rtsp;
mod sheet;
mod stack;
mod warp;

use eframe::egui;

/// Most workers the image processing gets. One per CPU thread, rayon's default, only burns CPU on
/// a machine with many of them: the loops over a frame take a few milliseconds each, too short
/// for waking that many threads to pay off. With 32, the same pictures cost 6 cores instead of 2.4.
const MAX_WORKERS: usize = 8;

fn main() -> eframe::Result {
    // An explicit `RAYON_NUM_THREADS` still wins.
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        let cpus = std::thread::available_parallelism().map_or(MAX_WORKERS, |n| n.get());
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(cpus.min(MAX_WORKERS))
            .build_global();
    }

    match menu::add_if_missing() {
        Ok(Some(entry)) => println!(
            "Added Overhead Camera to the app menu ({}): press Super and type \"overhead\".",
            entry.display()
        ),
        Ok(None) => {}
        Err(e) => eprintln!("Could not add Overhead Camera to the app menu: {e}"),
    }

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
