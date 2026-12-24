#!/usr/bin/env bash
# Installs everything tools/simulate.py needs in build/simtools (Linux x86_64, about 13 GB, 5 to 10 minutes).
#   sudo apt-get install -y build-essential git ninja-build pkg-config python3-venv \
#        libglib2.0-dev libpixman-1-dev libslirp-dev libgcrypt20-dev
#   PYTHON=python3.12 tools/setup_sim.sh          # esp-ppq needs Python 3.11 or 3.12
# Espressif's GitHub release files are taken from their own mirror; arduino-cli checks the checksums.
set -euo pipefail
CLI=1.6.1 CORE=3.3.12 ESPDLX=1.2.0 QEMU=esp-develop-9.2.2-20261109
MIRROR=https://dl.espressif.com/github_assets
HERE=$(cd "$(dirname "$0")" && pwd)
T=$(dirname "$HERE")/build/simtools
mkdir -p "$T/bin" "$T/user/libraries"
cd "$T"

# arduino-cli with the esp32 core and espdlx, separate from any Arduino IDE on this machine
curl -fsSL "https://downloads.arduino.cc/arduino-cli/arduino-cli_${CLI}_Linux_64bit.tar.gz" | tar xz arduino-cli
curl -fsSL "$MIRROR/espressif/arduino-esp32/releases/download/$CORE/package_esp32_index.json" |
  sed -E "s#https://github.com/([^\"]*/releases/download/)#$MIRROR/\1#" > package_esp32_index.json
cat > arduino-cli.yaml <<Y
board_manager: {additional_urls: ["file://$T/package_esp32_index.json"]}
directories: {data: "$T/arduino", downloads: "$T/arduino/staging", user: "$T/user"}
network: {proxy: "${HTTPS_PROXY:-}", connection_timeout: 900s}
Y
printf '#!/bin/sh\nexec "%s/arduino-cli" --config-file "%s/arduino-cli.yaml" "$@"\n' "$T" "$T" > bin/arduino-cli
chmod +x bin/arduino-cli
bin/arduino-cli core update-index > /dev/null
bin/arduino-cli core install "esp32:esp32@$CORE" > core.log || { tail -20 core.log; exit 1; }
rm -rf arduino/staging
[ -d user/libraries/espdlx ] ||
  git clone -q --depth 1 -b "$ESPDLX" https://github.com/salernosimone/arduino-espdlx user/libraries/espdlx

# QEMU from source, because the release needs qemu-esp32s3.patch, and timing/qemu-timing.patch for --chip-speed
if [ ! -x bin/qemu-system-xtensa ]; then
  rm -rf qemu-src
  git clone -q --depth 1 -b "$QEMU" https://github.com/espressif/qemu qemu-src
  cd qemu-src
  git apply "$HERE/qemu-esp32s3.patch" "$HERE/timing/qemu-timing.patch"
  export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.https://github.com/qemu/.insteadOf
  export GIT_CONFIG_VALUE_0=https://gitlab.com/qemu-project/
  ./configure --target-list=xtensa-softmmu --without-default-features --enable-tcg --enable-gcrypt \
    --enable-slirp --enable-pixman --enable-plugins --disable-werror > "$T/qemu.log" 2>&1 || { tail -20 "$T/qemu.log"; exit 1; }
  ninja -C build qemu-system-xtensa >> "$T/qemu.log" 2>&1 || { tail -20 "$T/qemu.log"; exit 1; }
  ln -sf ../qemu-src/build/qemu-system-xtensa "$T/bin/qemu-system-xtensa"
  cd "$T"
fi

# TORCH_INDEX=https://download.pytorch.org/whl/cpu gives a much smaller torch
[ -d venv ] || "${PYTHON:-python3}" -m venv venv
venv/bin/pip install -q torch ${TORCH_INDEX:+--index-url "$TORCH_INDEX"}
venv/bin/pip install -q numpy opencv-python-headless esp-ppq==1.3.17
echo "ready: $T/venv/bin/python tools/simulate.py"
