#!/bin/bash
# Install llama.cpp on a Raspberry Pi 5 and build it for the Pi.
#
# Downloads the llama.cpp source, installs the build tools, then
# compiles llama-server (and the other tools) in ~/llama.cpp/build/bin.
#
# This pins llama.cpp to the version in use on 6 Dec 2026 -- the
# last commit before 7 Dec 2026 -- instead of whatever is latest
# on master today, so a fresh install reproduces the build that
# was working with the voice pipeline.
#
# To pin a different exact commit instead, set LLAMA_COMMIT to a
# full commit hash (find yours with: cd ~/llama.cpp && git rev-parse HEAD)
# and the script will check that out instead of the 6 Dec 2026 one.
# To use the latest master instead, set LLAMA_COMMIT=latest.
#
# Usage:
#   chmod +x install-llama-cpp-pi5.sh
#   ./install-llama-cpp-pi5.sh
#   LLAMA_COMMIT=latest ./install-llama-cpp-pi5.sh
#
# Takes a while to compile (tens of minutes on a Pi 5). The Pi will
# get hot and throttle to 85 C while compiling -- that is normal, it
# just slows the build down. If it keeps throttling hard, re-run with
# fewer jobs: JOBS=2 ./install-llama-cpp-pi5.sh

set -e

JOBS="${JOBS:-4}"
LLAMA_DIR="$HOME/llama.cpp"
LLAMA_COMMIT="${LLAMA_COMMIT:-}"

echo "Installing build tools..."
sudo apt update
sudo apt install -y build-essential cmake libcurl4-openssl-dev git

if [ -d "$LLAMA_DIR" ]; then
    echo "llama.cpp already exists at $LLAMA_DIR -- updating it..."
    cd "$LLAMA_DIR"
    git fetch origin
else
    echo "Cloning llama.cpp..."
    git clone https://github.com/ggerganov/llama.cpp.git "$LLAMA_DIR"
    cd "$LLAMA_DIR"
fi

if [ "$LLAMA_COMMIT" = "latest" ]; then
    echo "Checking out latest master..."
    git checkout master
    git pull origin master
elif [ -n "$LLAMA_COMMIT" ]; then
    echo "Checking out commit $LLAMA_COMMIT..."
    git checkout "$LLAMA_COMMIT"
else
    # Version in use on 6 Dec 2026: last commit before 7 Dec 2026.
    PINNED="$(git rev-list -n 1 --before="2026-12-07 00:00:00" master)"
    echo "Checking out llama.cpp as of 6 Dec 2026: $PINNED"
    git checkout "$PINNED"
fi

echo "Configuring build (native Pi 5, Release, no prebuilt web UI)..."
# Remove any old build directory first: reconfiguring over a stale
# build preserves the old cache and the half-populated UI assets
# folder (bundle/workbox files missing), which is what blocked the
# build earlier. A fresh build directory avoids that entirely.
rm -rf build
# LLAMA_USE_PREBUILT_UI=OFF: the prebuilt web UI assets download
# step fails on a partial download and blocks the whole build.
# With it off, llama-server builds without an embedded web UI,
# which the voice pipeline does not need (it talks to the API).
cmake -B build -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_USE_PREBUILT_UI=OFF

echo "Building with $JOBS jobs (this takes a while)..."
cmake --build build -j "$JOBS"

echo
echo "Done. Binaries are in $LLAMA_DIR/build/bin, including:"
echo "  $LLAMA_DIR/build/bin/llama-server"
echo
echo "Start the server with, for example:"
echo "  $LLAMA_DIR/build/bin/llama-server -m ~/qwen2.5-1.5b-instruct-q4_k_m.gguf -c 2048 -t 4 --port 8080"
