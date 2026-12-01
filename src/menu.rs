//! The app's entry in the app menu, which lets it be found by pressing Super and typing its name.
//! `install.sh` writes it for the installed program; until then, the first start of any build,
//! e.g. with `cargo run`, adds one that starts that build.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::autostart;

const ICON: &[u8] = include_bytes!("../assets/overheadcamera.svg");

/// Adds the menu entry and its icon to `~/.local/share` (or `$XDG_DATA_HOME`), unless there is an
/// entry already. Returns the entry when it was added.
pub fn add_if_missing() -> Result<Option<PathBuf>, String> {
    let data = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        .ok_or("HOME is not set")?;
    add_to(&data, &autostart::program()?)
}

fn add_to(data: &Path, exe: &Path) -> Result<Option<PathBuf>, String> {
    let entry = data.join("applications/overheadcamera.desktop");
    if entry.exists() {
        return Ok(None);
    }
    let icons = data.join("icons/hicolor");
    // The entry last: should the icon fail, the next start tries again.
    write(&icons.join("scalable/apps/overheadcamera.svg"), ICON)?;
    write(&entry, autostart::desktop_entry(exe).as_bytes())?;
    // A stale cache would hide the new icon.
    if icons.join("icon-theme.cache").exists() {
        let _ = Command::new("gtk-update-icon-cache")
            .args(["-q", "-t", "-f"])
            .arg(&icons)
            .status();
    }
    Ok(Some(entry))
}

fn write(path: &Path, contents: &[u8]) -> Result<(), String> {
    std::fs::create_dir_all(path.parent().unwrap())
        .and_then(|()| std::fs::write(path, contents))
        .map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_is_added_once() {
        let data = std::env::temp_dir().join(format!("overheadcamera-menu-{}", std::process::id()));
        let exe = Path::new("/home/me/overheadcamera/target/debug/overheadcamera");

        let entry = add_to(&data, exe).unwrap().expect("there was no entry yet");
        assert_eq!(entry, data.join("applications/overheadcamera.desktop"));
        let text = std::fs::read_to_string(&entry).unwrap();
        assert!(text.contains(&format!("\nExec={}\n", exe.display())));
        assert!(data.join("icons/hicolor/scalable/apps/overheadcamera.svg").is_file());

        // One made by install.sh, or edited by the user, stays as it is.
        std::fs::write(&entry, "mine").unwrap();
        assert_eq!(add_to(&data, Path::new("/elsewhere/overheadcamera")).unwrap(), None);
        assert_eq!(std::fs::read_to_string(&entry).unwrap(), "mine");

        std::fs::remove_dir_all(&data).unwrap();
    }
}
