//! Starting the app when the user logs in, through an XDG autostart entry, which GNOME, KDE and
//! the other Linux desktops read.

use std::path::{Path, PathBuf};

/// The app's desktop entry. `install.sh` and `menu` put it into the app menu; its `Exec` line is
/// replaced by the path of the program.
const DESKTOP_ENTRY: &str = include_str!("../assets/overheadcamera.desktop");

/// `~/.config/autostart/overheadcamera.desktop`.
pub fn entry_path() -> Option<PathBuf> {
    let config = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
    Some(config.join("autostart").join("overheadcamera.desktop"))
}

pub fn is_enabled() -> bool {
    entry_path().is_some_and(|p| p.exists())
}

/// Adds or removes the autostart entry. It starts the program that is running now.
pub fn set_enabled(on: bool) -> Result<(), String> {
    let path = entry_path().ok_or("HOME is not set")?;
    let result = if on {
        let exe = program()?;
        std::fs::create_dir_all(path.parent().unwrap())
            .and_then(|()| std::fs::write(&path, desktop_entry(&exe)))
    } else {
        match std::fs::remove_file(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            other => other,
        }
    };
    result.map_err(|e| format!("{}: {e}", path.display()))
}

/// The program running now.
pub fn program() -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    // Once the file was replaced, e.g. by running install.sh again, Linux reports it as deleted;
    // the new file is at the same place.
    Ok(match exe.to_str().and_then(|s| s.strip_suffix(" (deleted)")) {
        Some(path) => PathBuf::from(path),
        None => exe,
    })
}

pub fn desktop_entry(exe: &Path) -> String {
    DESKTOP_ENTRY
        .lines()
        .map(|line| {
            if line.starts_with("Exec=") {
                format!("Exec={}\n", exec_arg(exe))
            } else {
                format!("{line}\n")
            }
        })
        .collect()
}

/// `path` as one argument of a desktop entry's `Exec` line: quoted if needed, with the escapes the
/// desktop entry specification asks for inside quotes, and then those of a string value.
fn exec_arg(path: &Path) -> String {
    let path = path.to_string_lossy();
    if path
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || "/._+-".contains(c))
    {
        return path.into_owned();
    }
    let mut arg = String::from("\"");
    for c in path.chars() {
        match c {
            '"' | '`' | '$' => arg.extend(['\\', '\\', c]),
            '\\' => arg.push_str(r"\\\\"),
            '%' => arg.push_str("%%"),
            _ => arg.push(c),
        }
    }
    arg.push('"');
    arg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_starts_the_given_program() {
        let entry = desktop_entry(Path::new("/home/me/.local/bin/overheadcamera"));
        assert!(entry.starts_with("[Desktop Entry]\n"));
        assert!(entry.contains("\nExec=/home/me/.local/bin/overheadcamera\n"));
        assert_eq!(entry.matches("Exec=").count(), 1);
        assert!(entry.contains("\nIcon=overheadcamera\n"));
    }

    #[test]
    fn exec_paths_are_quoted_when_needed() {
        assert_eq!(exec_arg(Path::new("/opt/my apps/oc")), r#""/opt/my apps/oc""#);
        assert_eq!(exec_arg(Path::new("/a/100%/$b")), r#""/a/100%%/\\$b""#);
        assert_eq!(exec_arg(Path::new(r"/a\b")), r#""/a\\\\b""#);
    }
}
