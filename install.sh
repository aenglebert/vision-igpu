#!/bin/sh
# vision-igpu quick install: Strata's image encoder on an AMD integrated GPU (Vulkan RADV).
#
#   ./install.sh --config <your strata-<model>.json>            # check, download, convert, test, then PRINT the config section
#   ./install.sh --config <your strata-<model>.json> --apply    # same, and write the section (backup: <config>.before-vision-igpu)
#   ./install.sh --config <your strata-<model>.json> --restore  # put the backup back
#
# Other options: --mmproj <BF16 mmproj.gguf> --model <text model .gguf> (default: taken from the config's "vision" section),
# --budget N (image tokens, default 1024), --dir <install dir> (default ~/.local/share/vision-igpu),
# --binary <path> (use a strata-vision-radeon-igpu you built instead of downloading the release).
# Needs no root.  Nothing outside --dir is written, except the config with --apply / --restore.
set -eu

VERSION=0.2.0
URL="https://github.com/aenglebert/vision-igpu/releases/download/v$VERSION"
TARBALL="strata-vision-radeon-igpu-$VERSION-linux-x86_64.tar.gz"
HERE=$(cd "$(dirname "$0")" && pwd)

CONFIG= MMPROJ= MODEL= BUDGET=1024 BINARY= APPLY=0 RESTORE=0
DIR="${XDG_DATA_HOME:-$HOME/.local/share}/vision-igpu"
while [ $# -gt 0 ]; do
    case "$1" in
        --config) CONFIG=$2; shift 2 ;;
        --mmproj) MMPROJ=$2; shift 2 ;;
        --model) MODEL=$2; shift 2 ;;
        --budget) BUDGET=$2; shift 2 ;;
        --dir) DIR=$2; shift 2 ;;
        --binary) BINARY=$2; shift 2 ;;
        --apply) APPLY=1; shift ;;
        --restore) RESTORE=1; shift ;;
        -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
        *) echo "unknown option $1 (see --help)"; exit 2 ;;
    esac
done

say() { printf '\n== %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
PY=$(command -v python3 || true)
[ -n "$PY" ] || die "python3 is needed (for the mmproj conversion and the config section)"

if [ "$RESTORE" = 1 ]; then
    [ -n "$CONFIG" ] || die "--restore needs --config"
    "$PY" "$HERE/outils/strata_config.py" restore "$CONFIG"
    echo "Restart Strata to go back to the previous image encoder."
    exit 0
fi

say "1/6 system"
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || die "the prebuilt binary is for Linux x86_64 only (build from source otherwise)"
GLIBC=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')
echo "glibc ${GLIBC:-unknown} (the release binary needs 2.38 or newer)"
if [ -z "$BINARY" ] && [ -n "$GLIBC" ] && [ "$(printf '2.38\n%s\n' "$GLIBC" | sort -V | head -n 1)" != 2.38 ]; then
    die "glibc $GLIBC is older than 2.38: build from source (README.md) and pass --binary build/strata-vision-radeon-igpu"
fi
VK=
for d in /usr/lib /usr/lib64 /usr/lib/x86_64-linux-gnu /lib/x86_64-linux-gnu /lib64; do
    [ -e "$d/libvulkan.so.1" ] && VK="$d/libvulkan.so.1" && break
done
RADV=$(ls /usr/share/vulkan/icd.d/radeon_icd*.json /etc/vulkan/icd.d/radeon_icd*.json 2>/dev/null | head -n 1 || true)
if [ -z "$VK" ] || [ -z "$RADV" ]; then
    [ -n "$VK" ] || echo "missing: the Vulkan loader (libvulkan.so.1)"
    [ -n "$RADV" ] || echo "missing: the RADV Vulkan driver (radeon_icd*.json)"
    echo "install them, then run this again:"
    echo "  Arch:            sudo pacman -S vulkan-icd-loader vulkan-radeon"
    echo "  Debian / Ubuntu: sudo apt install libvulkan1 mesa-vulkan-drivers"
    echo "  Fedora:          sudo dnf install vulkan-loader mesa-vulkan-drivers"
    exit 1
fi
echo "Vulkan loader $VK, RADV $RADV"

say "2/6 encoder binary"
mkdir -p "$DIR/bin" "$DIR/models"
EXE="$DIR/bin/strata-vision-radeon-igpu"
if [ -n "$BINARY" ]; then
    cp "$BINARY" "$EXE"
    echo "copied $BINARY"
else
    command -v curl >/dev/null || die "curl is needed to download the release (or pass --binary)"
    T=$(mktemp -d)
    curl -fL --proto '=https' -o "$T/$TARBALL" "$URL/$TARBALL"
    curl -fL --proto '=https' -o "$T/SHA256SUMS" "$URL/SHA256SUMS"
    (cd "$T" && grep " $TARBALL\$" SHA256SUMS | sha256sum -c -) || die "checksum mismatch"
    tar -xzf "$T/$TARBALL" -C "$DIR"
    mv "$DIR/strata-vision-radeon-igpu-$VERSION-linux-x86_64/strata-vision-radeon-igpu" "$EXE"
    rm -rf "$T"
fi
chmod +x "$EXE"

say "3/6 integrated GPU"
"$EXE" --list-devices || die "no usable integrated GPU through RADV (see the lines above); this encoder needs an AMD iGPU"

say "4/6 mmproj"
if [ -n "$CONFIG" ]; then
    [ -f "$CONFIG" ] || die "no config $CONFIG"
    eval "$("$PY" "$HERE/outils/strata_config.py" show "$CONFIG")"
    [ -n "$MMPROJ" ] || MMPROJ=$CUR_mmproj
    [ -n "$MODEL" ] || MODEL=$CUR_model
fi
[ -n "$MMPROJ" ] && [ -f "$MMPROJ" ] || die "no mmproj: pass --config with a \"vision\" section, or --mmproj <the model's BF16 mmproj .gguf>"
[ -n "$MODEL" ] && [ -f "$MODEL" ] || die "no text model: pass --config with a \"vision\" section, or --model <the text model .gguf>"
case "$MMPROJ" in "$DIR"/*) die "the config already points at a converted mmproj ($MMPROJ); pass --mmproj <the original BF16 mmproj>" ;; esac
OUT="$DIR/models/$(basename "$MMPROJ" .gguf)-F16-ffpad.gguf"
if [ -f "$OUT" ]; then
    echo "already converted: $OUT"
else
    if [ ! -x "$DIR/venv/bin/python" ]; then
        "$PY" -m venv "$DIR/venv" || die "python3 -m venv failed (Debian/Ubuntu: sudo apt install python3-venv)"
        "$DIR/venv/bin/pip" install --quiet --disable-pip-version-check numpy gguf
    fi
    "$DIR/venv/bin/python" "$HERE/outils/mmproj_f16.py" "$MMPROJ" "$OUT.f16.tmp"
    "$DIR/venv/bin/python" "$HERE/outils/mmproj_pad_ffn.py" "$OUT.f16.tmp" "$OUT.tmp"
    rm -f "$OUT.f16.tmp"
    mv "$OUT.tmp" "$OUT"
fi

say "5/6 test encode"
T=$(mktemp -d)
"$PY" "$HERE/outils/strata_config.py" testimage "$T/test.png"
R=$(printf 'ENC %s %s\nQUIT\n' "$T/test.png" "$T/test.sve" | "$EXE" --mmproj "$OUT" --model "$MODEL" --max-tokens "$BUDGET" --quiet 2>"$T/stderr.log" || true)
echo "$R"
case "$R" in *"OK "*) rm -rf "$T" ;; *) die "test encode failed, log: $T/stderr.log" ;; esac

say "6/6 Strata config"
if [ "$APPLY" = 1 ]; then
    [ -n "$CONFIG" ] || die "--apply needs --config"
    "$PY" "$HERE/outils/strata_config.py" apply "$CONFIG" "$EXE" "$OUT" "$MODEL" --budget "$BUDGET"
    echo "Restart Strata to use it.  Roll back: $0 --config $CONFIG --restore"
else
    echo "Replace the \"vision\" section of your Strata config with this (or run again with --apply):"
    "$PY" "$HERE/outils/strata_config.py" print "$EXE" "$OUT" "$MODEL" --budget "$BUDGET"
fi
