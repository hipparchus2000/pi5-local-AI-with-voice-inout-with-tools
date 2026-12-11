# Performance notes — Pi 500 (no NVMe), Dec 2026

Why the Pi 500 was slower than the Pi 5: `llama-server` memory-maps
the ~1 GB GGUF, so the model weights page in from disk on every
token. On the Pi 5's NVMe that is fast enough not to notice; on the
Pi 500's SD card it runs at ~10-20 MB/s and every reply re-reads the
model. The Python side also stole CPU from the model (pure-Python
audio loops) and waited for all of Piper before playing anything.

## Changes

1. **`run_llama_server.sh` — `--no-mmap --mlock` (full load at startup)**
   The server now reads the whole ~1 GB model into RAM when it
   starts instead of memory-mapping it and paging weights in from
   disk on every token. `--no-mmap` does the full read; `--mlock`
   locks the pages so they can never be swapped or paged back out.
   Either flag alone is half the fix: `--mlock` without `--no-mmap`
   still faults pages in lazily, and `--no-mmap` without `--mlock`
   leaves the weights swappable. RAM cost ~1 GB on an 8 GB Pi.
   Startup takes longer (one full read); every turn after that runs
   from RAM. `-c 2048` and `-t 4` unchanged. Comment in the script
   also points at a USB 3 SSD as the fast storage route on a Pi 500
   (no NVMe slot): move the .gguf there and point `MODEL` at it.

2. **`voice_pipeline_with_tools.py` — numpy `_downsample` / `_rms`**
   The per-frame audio maths is now vectorised. Results verified
   bit-identical to the old pure-Python code at factors 3.0, 2.75625
   (44100 Hz mic), 2.0 and 1.0; RMS identical to 0.0 difference.
   If numpy is missing the script prints one warning and falls back
   to the old pure-Python functions (same results, slower). Added
   to `install_python_packages.sh` (`pip install numpy`).

3. **`voice_pipeline_with_tools.py` — streaming `speak_text`**
   Piper's stdout is piped into `aplay` in 8 KB chunks instead of
   waiting for the whole reply via `communicate()`. Playback starts
   while synthesis is still running. Same voice, same 22050 Hz.
   Failures (Piper dies / no audio device) are caught and both
   child processes are reaped instead of hanging.

4. **`voice_pipeline_with_tools.py` — Whisper `cpu_threads=4`**
   Was left at faster-whisper's default; now all 4 cores are used
   explicitly. `base.en` int8 is still the default; `WHISPER_MODEL_SIZE`
   is the one-line change for `tiny.en` (2-3x faster transcription,
   mishears more -- see the comment at the top of the script).

5. **`voice_pipeline_with_tools.py` — no SD write per turn**
   The recorded utterance is now built as WAV bytes in memory
   (`_AUDIO_WAV_BYTES`) and passed to faster-whisper as a file-like
   object. `transcribe_audio()` is unchanged (no arguments, returns
   text) and falls back to `temp_input.wav` on disk if the in-memory
   path ever fails.

6. **Microphone selection (`voice_pipeline_with_tools.py`,
   `list_audio.py`) — Dec 2026**
   The old name match ("UACDemo" / "USB Audio") found nothing on
   the Pi 500, whose mic has a different name. New rule, same in
   both places: one input device is used automatically; several
   devices are listed and the user picks by number, with the
   name-matched mic as the default (Enter takes it). A mic picked
   by number is kept across the retry loop in `_open_mic` instead
   of being re-found by name. `list_audio.py` now prints the chosen
   PyAudio device index as well as listing.

## What to check on the Pi 500

- `pip install numpy` in the venv (or re-run
  `install_python_packages.sh`), then copy the changed files over
  and restart both the server (`run_llama_server.sh`) and the
  pipeline (`voice_pipeline_with_tools.sh`).
- Watch the per-turn timing line: `LLM` should drop once `--mlock`
  has taken effect (first turn after starting the server is still
  slow -- that is the one load). If `LLM` stays slow, check
  `vcgencmd get_throttled` (the 500's keyboard case cools worse)
  and `free -h` (mlock needs ~1 GB free).
- If transcription is the slow leg, try `WHISPER_MODEL_SIZE =
  "tiny.en"`.
