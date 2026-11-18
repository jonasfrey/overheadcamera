#!/bin/sh
# nasm for the build of OpenH264 (see config.toml): the system's, or else one built from source
# once into ~/.cache/overheadcamera. If that fails too, e.g. offline, OpenH264 is built without
# its assembly: decoding is slower, but works.
set -eu

version=2.16.03
sha256=5bc940dd8a4245686976a8f7e96ba9340a0915f2d5b88356874890e207bdb581

if system=$(command -v nasm); then
    exec "$system" "$@"
fi

dir=${XDG_CACHE_HOME:-$HOME/.cache}/overheadcamera/nasm-$version
nasm=$dir/bin/nasm
if [ ! -x "$nasm" ]; then
    mkdir -p "$dir"
    # The build runs nasm several times in parallel; the first one builds it, the others wait.
    exec 9>"$dir/lock"
    flock 9
    if [ ! -x "$nasm" ]; then
        build=$(mktemp -d)
        if (
            set -e
            cd "$build"
            url=https://www.nasm.us/pub/nasm/releasebuilds/$version/nasm-$version.tar.gz
            if command -v curl >/dev/null; then
                curl -fsSL --connect-timeout 10 --max-time 300 -o src.tar.gz "$url"
            else
                wget -q --timeout=10 -O src.tar.gz "$url"
            fi
            echo "$sha256  src.tar.gz" | sha256sum -c --quiet
            tar -xzf src.tar.gz
            cd "nasm-$version"
            # Cargo's jobserver isn't meant for this make.
            unset MAKEFLAGS MFLAGS
            ./configure
            make -j"$(nproc)" nasm
            mkdir -p "$dir/bin"
            cp nasm "$nasm.part"
            mv "$nasm.part" "$nasm"
        ) >"$dir/build.log" 2>&1; then
            rm -rf "$build"
        else
            rm -rf "$build"
            echo "Could not build nasm, see $dir/build.log" >&2
            exit 1
        fi
    fi
    exec 9>&-
fi
exec "$nasm" "$@"
