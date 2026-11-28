#!/bin/sh
# Builds Overhead Camera and installs it for the current user, with an entry in the app menu.
#
#   ./install.sh               build and install; run it again to update
#   ./install.sh --uninstall   remove it again; settings and saved sketches are kept
set -eu
cd "$(dirname "$0")"

data_dir="${XDG_DATA_HOME:-$HOME/.local/share}"
bin="$HOME/.local/bin/overheadcamera"
menu_entry="$data_dir/applications/overheadcamera.desktop"
icon="$data_dir/icons/hicolor/scalable/apps/overheadcamera.svg"
autostart="${XDG_CONFIG_HOME:-$HOME/.config}/autostart/overheadcamera.desktop"

if [ "${1:-}" = "--uninstall" ]; then
    rm -f "$bin" "$menu_entry" "$icon" "$autostart"
    echo "Removed Overhead Camera. Settings ($data_dir/overheadcamera) and sketches are kept."
    exit 0
fi

cargo build --release

mkdir -p "$(dirname "$bin")"
# Copied next to the old program and then renamed, so that a running Overhead Camera keeps working.
cp target/release/overheadcamera "$bin.new"
mv -f "$bin.new" "$bin"
install -Dm644 assets/overheadcamera.svg "$icon"

case "$bin" in
    *[!A-Za-z0-9/._+-]*) exec_arg="\"$bin\"" ;;
    *) exec_arg="$bin" ;;
esac
write_entry() {
    mkdir -p "$(dirname "$1")"
    EXEC="$exec_arg" awk '/^Exec=/ { print "Exec=" ENVIRON["EXEC"]; next } { print }' \
        assets/overheadcamera.desktop >"$1"
}
write_entry "$menu_entry"
# Autostart was switched on in the app, possibly while running it from target/: start this copy.
if [ -f "$autostart" ]; then
    write_entry "$autostart"
fi

if [ -f "$data_dir/icons/hicolor/icon-theme.cache" ]; then
    gtk-update-icon-cache -q -t -f "$data_dir/icons/hicolor" || true
fi

echo "Installed $bin."
echo "Find it in the app menu as \"Overhead Camera\"; switch on \"Start when I log in\" under Startup."
