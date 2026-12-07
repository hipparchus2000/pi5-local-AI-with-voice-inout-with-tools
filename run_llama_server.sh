#!/bin/bash
# Start llama-server for the Pi voice assistant.
#
# Why this script sets LD_LIBRARY_PATH:
# llama-server is dynamically linked -- it needs libllama-server-impl.so
# (and friends) at run time. Those .so files live next to the binary
# in llama.cpp/build/bin, and the loader only finds them there if that
# directory is on the library path (or the binary is run from there).
# If you move just the binary into another folder, the loader can no
# longer find them, and you get:
#   error while loading shared libraries: libllama-server-impl.so:
#   cannot open shared object file: No such file or directory
# This script finds the .so files wherever they are under
# llama.cpp/build and adds that directory to LD_LIBRARY_PATH before
# starting the server, so moving the project folder does not break it.
#
# Usage: ./run_llama_server.sh
# Server listens on http://localhost:8080

set -e

# Directory this script lives in, whatever folder you run it from.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

SERVER="$SCRIPT_DIR/llama.cpp/build/bin/llama-server"
MODEL="qwen2.5-1.5b-instruct-q4_k_m.gguf"

if [ ! -x "$SERVER" ]; then
    echo "llama-server not found at: $SERVER" >&2
    echo "Check that llama.cpp is inside this project folder." >&2
    exit 1
fi

# Find the directory holding libllama-server-impl.so and put it
# on the library search path.
LIB_FILE="$(find "$SCRIPT_DIR/llama.cpp/build" -name 'libllama-server-impl.so' -print -quit 2>/dev/null || true)"
if [ -n "$LIB_FILE" ]; then
    LIB_DIR="$(dirname "$LIB_FILE")"
    export LD_LIBRARY_PATH="$LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
    # Fall back to the usual place, next to the binary.
    export LD_LIBRARY_PATH="$SCRIPT_DIR/llama.cpp/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if [ ! -f "$MODEL" ]; then
    echo "Model not found at: $MODEL" >&2
    echo "Edit MODEL at the top of this script to point at your .gguf file." >&2
    exit 1
fi

exec "$SERVER" -m "$MODEL" -c 2048 -t 4 --port 8080

