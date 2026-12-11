import os
import sys
import io
import json
import subprocess
import requests
import wave
import struct
import math
import time
import contextlib
import pyaudio
from faster_whisper import WhisperModel

# numpy is used for the per-frame audio maths (_downsample / _rms).
# The pure-Python versions of those two functions loop over every
# sample in Python and steal a noticeable share of the Pi's 4 cores
# from llama-server; the numpy versions do the same work in C.
# If numpy is not installed the script still works -- it prints a
# warning once and falls back to the slow pure-Python path.
# Install it on the Pi with: pip install numpy
try:
    import numpy as np
except ImportError:  # pragma: no cover - missing-numpy path
    np = None
    print(
        "WARNING: numpy is not installed -- audio downsampling and RMS "
        "will use the slow pure-Python path. Run: pip install numpy",
        file=sys.stderr,
    )

# Configuration
LLAMA_SERVER_URL = "http://localhost:8080/v1/chat/completions"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
#PIPER_MODEL_PATH = os.path.join(BASE_DIR, "voices", "en_US-lessac-medium.onnx")
PIPER_MODEL_PATH = os.path.join(BASE_DIR, "voices", "en_US-amy-medium.onnx")
TODO_FILE = os.path.join(BASE_DIR, "todo.txt")
# File tools (list_directory, read_local_file, write_local_file) are
# off by default: they add hundreds of tokens to every prompt, which
# is what makes a cold-cache turn slow. Set this to True to turn
# them back on.
ENABLE_FILE_TOOLS = False

# "base.en" is the default: accurate enough for short commands at
# ~2 s per utterance on a Pi 5. "tiny.en" is the one-line swap if
# transcription is the slow leg -- roughly 2-3x faster, but it
# mishears more, especially names and mumbling. "small.en" is more
# accurate than base.en and noticeably slower; not recommended here.
WHISPER_MODEL_SIZE = "base.en"
WHISPER_CPU_THREADS = 4  # use all 4 Pi cores for transcription
# The recorded utterance is kept in memory (see _AUDIO_WAV_BYTES)
# instead of being written to disk every turn, so the SD card is
# never touched for it. AUDIO_FILE is only a fallback name, used if
# the in-memory path ever fails.
AUDIO_FILE = "temp_input.wav"

# Voice-activity settings -- tune these to your mic/room.
# RMS is measured on 16-bit samples (0-32768). Your room noise floor
# sits around 140-160; speech jumps well clear of it.
SPEECH_THRESHOLD = 160
SILENCE_SECONDS = 0.9   # stop recording after this long with no speech
MAX_SECONDS = 30        # give up on one utterance after this long
SAMPLE_RATE = 16000     # rate Whisper wants; the mic stream may run faster
FRAMES_PER_BUFFER = 1024

stt = WhisperModel(
    WHISPER_MODEL_SIZE, device="cpu", compute_type="int8",
    cpu_threads=WHISPER_CPU_THREADS,
)

# --- 1. DEFINE LOCAL TOOLS ---

def list_directory(directory="."):
    """List files and folders in a local directory."""
    try:
        path = os.path.expanduser(directory)
        items = os.listdir(path)
        return json.dumps({"files": items})
    except Exception as e:
        return json.dumps({"error": str(e)})

def read_local_file(filepath):
    """Read the contents of a local text file."""
    try:
        path = os.path.expanduser(filepath)
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        return json.dumps({"content": content[:2000]})  # Truncate large files for safety
    except Exception as e:
        return json.dumps({"error": str(e)})

def write_local_file(filepath, content):
    """Write text content to a local file."""
    try:
        path = os.path.expanduser(filepath)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return json.dumps({"status": "success", "message": f"Successfully wrote to {filepath}"})
    except Exception as e:
        return json.dumps({"error": str(e)})

# --- todo.txt tools ---

def _read_todo_items():
    if not os.path.exists(TODO_FILE):
        return []
    with open(TODO_FILE, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def _write_todo_items(items):
    with open(TODO_FILE, "w", encoding="utf-8") as f:
        for item in items:
            f.write(item + "\n")

def list_todo():
    """List the current tasks in todo.txt."""
    items = _read_todo_items()
    return json.dumps({"todo": items})

def add_todo(task):
    """Append a task to todo.txt."""
    try:
        task = str(task).strip()
        if not task:
            return json.dumps({"error": "Empty task"})
        with open(TODO_FILE, "a", encoding="utf-8") as f:
            f.write(task + "\n")
        return json.dumps({"status": "success", "message": f"Added to todo.txt: {task}"})
    except Exception as e:
        return json.dumps({"error": str(e)})

def remove_todo(task):
    """Remove a task from todo.txt.

    `task` can be a 1-based number ("2") or text matching a task
    (first task containing that text, case-insensitive, is removed).
    """
    try:
        items = _read_todo_items()
        if not items:
            return json.dumps({"error": "todo.txt is empty"})
        key = str(task).strip()
        removed = None
        if key.isdigit():
            idx = int(key) - 1
            if 0 <= idx < len(items):
                removed = items.pop(idx)
        else:
            for i, item in enumerate(items):
                if key.lower() in item.lower():
                    removed = items.pop(i)
                    break
        if removed is None:
            return json.dumps({"error": f"No matching task: {task}", "todo": items})
        _write_todo_items(items)
        return json.dumps({"status": "success", "message": f"Removed from todo.txt: {removed}"})
    except Exception as e:
        return json.dumps({"error": str(e)})

# Map function names to actual Python functions
AVAILABLE_TOOLS = {
    "list_directory": list_directory,
    "read_local_file": read_local_file,
    "write_local_file": write_local_file,
    "list_todo": list_todo,
    "add_todo": add_todo,
    "remove_todo": remove_todo,
}

# File tools are off by default (see ENABLE_FILE_TOOLS above), so
# remove them from what the model can call.
if not ENABLE_FILE_TOOLS:
    for _name in ("list_directory", "read_local_file", "write_local_file"):
        AVAILABLE_TOOLS.pop(_name, None)

# --- 2. DEFINE TOOL SCHEMAS FOR QWEN ---
# Kept deliberately terse: the tool definitions are the bulk of every
# prompt sent to the server (hundreds of tokens). On a cache miss the
# server has to re-process all of them, which is what makes a turn
# take ~30s instead of ~3s, so every word here costs real time.
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files in a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {"type": "string"}
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_local_file",
            "description": "Read a local text file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string"}
                },
                "required": ["filepath"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_local_file",
            "description": "Write text to a local file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["filepath", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_todo",
            "description": "List tasks in todo.txt.",
            "parameters": {"type": "object", "properties": {}},
            "required": []
        }
    },
    {
        "type": "function",
        "function": {
            "name": "add_todo",
            "description": "Add a task to todo.txt.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string"}
                },
                "required": ["task"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "remove_todo",
            "description": "Remove a task from todo.txt by number or matching text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string"}
                },
                "required": ["task"]
            }
        }
    },
]

# File tools are off by default (see ENABLE_FILE_TOOLS above), so
# don't send their definitions to the model either -- that's the part
# that costs prompt tokens on every turn.
if not ENABLE_FILE_TOOLS:
    TOOLS_SCHEMA = [
        t for t in TOOLS_SCHEMA
        if t["function"]["name"] not in (
            "list_directory", "read_local_file", "write_local_file",
        )
    ]

# --- 3. LISTENING: one continuous stream, wait for sound, record until silence ---
# No arecord subprocess, no temp chunk files on disk -- the mic is opened
# once and frames are read straight into memory.
#
# Note: PyAudio/PortAudio talks to the hardware device directly, so it
# will NOT resample for you the way arecord's plughw does. This mic
# does not support 16 kHz natively, so the stream runs at the mic's own
# rate (usually 48 kHz) and each frame is downsampled to 16 kHz in code.

def _find_mic_index(pa):
    """Find the USB mic by name; fall back to the default input."""
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info.get("maxInputChannels", 0) > 0 and (
            "UACDemo" in info["name"] or "USB Audio" in info["name"]
        ):
            return i
    return None

def _input_devices(pa):
    """All input devices as (index, name) pairs, in PyAudio order."""
    devices = []
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info.get("maxInputChannels", 0) > 0:
            devices.append((i, info["name"]))
    return devices

def _find_mic_index_or_single(pa):
    """Name match if there is one, else the only input device.

    Used by the retry loop in _open_mic: a mic that appears late
    (or one whose name doesn't match "UACDemo"/"USB Audio", e.g. on
    a Pi 500) is still picked up, provided it is the only input.
    Returns None when there is no match and not exactly one input.
    """
    matched = _find_mic_index(pa)
    if matched is not None:
        return matched
    inputs = _input_devices(pa)
    if len(inputs) == 1:
        return inputs[0][0]
    return None

def _choose_mic_index(pa):
    """Pick the mic to use at startup.

    - If exactly one input device exists, use it automatically --
      this is the Pi 500 case, where the mic's name doesn't match
      "UACDemo" / "USB Audio" and the old code found nothing.
    - If several exist, list them and ask the user to pick one by
      number. The name-matched mic (if any) is the default, so
      pressing Enter takes it; otherwise the first device is the
      default. The prompt only appears when there is more than one
      input to choose between -- with a single input there is
      nothing to ask, so it is used silently and an unattended /
      auto-started run is never left waiting at a prompt.
    Returns an input device index, or None if there are no inputs
    at all right now (the caller then waits and retries).
    """
    inputs = _input_devices(pa)
    if not inputs:
        return None
    matched = _find_mic_index(pa)
    if len(inputs) == 1:
        if matched is None:
            print(f"Using the only input device: {inputs[0][1]}")
        return inputs[0][0]
    print("Input devices:")
    for n, (i, name) in enumerate(inputs, 1):
        mark = " (default)" if matched is not None and i == matched else ""
        print(f"  {n}: {name}{mark}")
    default = 1
    if matched is not None:
        default = next(n for n, (i, _name) in enumerate(inputs, 1) if i == matched)
    while True:
        try:
            choice = input(
                f"Choose a microphone [1-{len(inputs)}] "
                f"(default {default}): "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nNo microphone chosen.")
            return None
        if choice == "":
            return inputs[default - 1][0]
        if choice.isdigit() and 1 <= int(choice) <= len(inputs):
            return inputs[int(choice) - 1][0]
        print(f"Please enter a number from 1 to {len(inputs)}.")

def _open_mic(pa, mic_index, max_attempts=30, wait_seconds=2):
    """Open the mic, retrying if it is busy or not there yet.

    The mic can be unavailable because another copy of this script (or
    an arecord test) is still holding it, or because the USB device
    dropped off and hasn't come back yet. Instead of crashing with a
    traceback, wait and retry for up to max_attempts * wait_seconds,
    then give up with a plain message.
    Returns (stream, stream_rate), or None if the mic never appeared.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            with _silence_stderr():
                # Re-find the mic each time ONLY if no mic was chosen
                # at startup (mic_index None): it may have been
                # unplugged and plugged back in (possibly at a
                # different index) while we were waiting. A mic the
                # user picked by number is kept as-is -- re-finding
                # by name would silently discard their choice.
                if mic_index is None:
                    mic_index = _find_mic_index_or_single(pa)
                stream, stream_rate = _open_mic_stream(pa, mic_index)
            if attempt > 1:
                print("Mic is back -- listening.")
            return stream, stream_rate
        except OSError:
            if attempt == 1:
                print(
                    "Mic not available -- it may be in use by another program, "
                    "or unplugged. Waiting for it..."
                )
            time.sleep(wait_seconds)
    print(
        "Could not open the mic after "
        f"{max_attempts * wait_seconds} seconds. Check it is plugged in "
        "and no other program is using it, then start the script again."
    )
    return None

def _list_input_devices(pa):
    """Print the input devices PyAudio can see, for diagnosis."""
    print("Input devices PyAudio can see:")
    found = False
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info.get("maxInputChannels", 0) > 0:
            print(f"  {i}: {info['name']} ({info['maxInputChannels']} channel(s))")
            found = True
    if not found:
        print("  (none)")

@contextlib.contextmanager
def _silence_stderr():
    """Temporarily send fd 2 to /dev/null.

    The ALSA/JACK spam comes from C code inside PortAudio, not Python,
    so Python-level stderr redirection does nothing -- only dup2 on
    the file descriptor silences it. Use it only around PyAudio
    setup, so real errors later still show.
    """
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stderr = os.dup(2)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(old_stderr, 2)
        os.close(devnull)
        os.close(old_stderr)

def _open_mic_stream(pa, mic_index):
    """Try the mic's likely native rates in order; return (stream, rate)."""
    for rate in (48000, 44100, 32000, 16000):
        try:
            stream = pa.open(
                format=pyaudio.paInt16, channels=1, rate=rate,
                input=True, input_device_index=mic_index,
                frames_per_buffer=FRAMES_PER_BUFFER,
            )
            return stream, rate
        except OSError:
            continue
    raise OSError("Could not open the mic at any of 48000/44100/32000/16000 Hz")

def _downsample_py(data, factor):
    """Pure-Python downsample (fallback when numpy is missing).

    Downsample 16-bit mono audio by `factor` (nearest-sample).
    Identical results to _downsample, just much slower.
    """
    if factor == 1:
        return data
    samples = struct.unpack("<%dh" % (len(data) // 2), data)
    out = [samples[int(i * factor)] for i in range(int(len(samples) / factor))]
    return struct.pack("<%dh" % len(out), *out)

def _rms_py(data):
    """Pure-Python RMS (fallback when numpy is missing)."""
    if len(data) < 2:
        return 0
    samples = struct.unpack("<%dh" % (len(data) // 2), data)
    return math.sqrt(sum(s * s for s in samples) / len(samples))

def _downsample(data, factor):
    """Downsample 16-bit mono audio by `factor` (nearest-sample).

    Vectorised with numpy when available: the index list is
    int(i * factor) for i in range(n_out), exactly as the old
    pure-Python loop computed it, so results are identical for
    integer and non-integer factors alike (e.g. 44100 -> 16000
    uses factor 2.75625, whose sample picks are irregular).
    """
    if factor == 1:
        return data
    if np is None:
        return _downsample_py(data, factor)
    samples = np.frombuffer(data, dtype="<i2")
    n_out = int(len(samples) / factor)
    if n_out <= 0:
        return b""
    idx = (np.arange(n_out, dtype=np.float64) * factor).astype(np.int64)
    return samples[idx].tobytes()

def _rms(data):
    """RMS level of 16-bit mono audio (0-32768 scale)."""
    if len(data) < 2:
        return 0
    if np is None:
        return _rms_py(data)
    samples = np.frombuffer(data, dtype="<i2").astype(np.float64)
    return float(np.sqrt(np.mean(samples * samples)))

# Holds the most recent utterance as WAV bytes in memory, set by
# listen_and_record. transcribe_audio() reads from here instead of
# from disk, so a turn never writes to (or reads from) the SD card.
# None until the first recording; AUDIO_FILE is the fallback path.
_AUDIO_WAV_BYTES = None

def listen_and_record(stream, stream_rate):
    """Wait silently until speech starts, then record until ~1.5s of
    silence. Returns (path, record_seconds) -- record_seconds is the
    time from first speech to the end of the recording, not counting
    the idle wait beforehand. Prints nothing while waiting or recording."""
    global _AUDIO_WAV_BYTES
    factor = stream_rate / SAMPLE_RATE
    # Each downsampled frame is FRAMES_PER_BUFFER / factor samples at 16 kHz.
    frame_seconds = (FRAMES_PER_BUFFER / factor) / SAMPLE_RATE
    trigger_frames = 5  # ~0.1s of speech to trigger (see note below)
    silence_frames = max(1, int(SILENCE_SECONDS / frame_seconds))
    max_frames = int(MAX_SECONDS / frame_seconds)
    # Pre-roll: keep the last 0.5s of audio while waiting, so the first
    # word isn't lost -- recording only starts after the trigger fires,
    # which is already ~0.1s into your speech.
    preroll_frames = max(1, int(0.5 / frame_seconds))
    preroll = []

    # 1. Wait for sound. The counter decays by 1 on a quiet frame instead
    # of resetting to 0, so speech that hovers around the threshold --
    # a frame over, a frame under -- still accumulates and triggers,
    # instead of waiting forever.
    above = 0
    while True:
        data = stream.read(FRAMES_PER_BUFFER, exception_on_overflow=False)
        data = _downsample(data, factor)
        preroll.append(data)
        if len(preroll) > preroll_frames:
            preroll.pop(0)
        if _rms(data) > SPEECH_THRESHOLD:
            above += 1
            if above >= trigger_frames:
                break
        else:
            above = max(0, above - 1)
    record_start = time.time()

    # 2. Keep recording while the user is talking, starting with the
    # pre-roll so the first word is included.
    frames = list(preroll)
    silence = 0
    last_speech = -1
    while silence < silence_frames and len(frames) < max_frames:
        data = stream.read(FRAMES_PER_BUFFER, exception_on_overflow=False)
        data = _downsample(data, factor)
        frames.append(data)
        if _rms(data) > SPEECH_THRESHOLD:
            silence = 0
            last_speech = len(frames) - 1
        else:
            silence += 1

    # Trim trailing silence, keeping ~0.5s after the last speech frame,
    # so Whisper doesn't chew through dead air.
    keep = last_speech + max(1, int(0.5 / frame_seconds)) + 1
    frames = frames[:keep]
    # Build the WAV in memory instead of writing temp_input.wav to
    # the SD card every turn. The return value is unchanged
    # (AUDIO_FILE, record_seconds) -- AUDIO_FILE is now just the
    # fallback name transcribe_audio() uses if the in-memory path
    # ever fails.
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(b"".join(frames))
    _AUDIO_WAV_BYTES = buf.getvalue()
    return AUDIO_FILE, time.time() - record_start

def transcribe_audio():
    """Transcribe the most recent utterance.

    Uses the in-memory WAV bytes from listen_and_record (faster-whisper
    accepts a file-like object). If that is unavailable, or the
    in-memory transcribe fails, falls back to the temp file on disk.
    Interface unchanged: no arguments, returns the recognised text.
    """
    if _AUDIO_WAV_BYTES is not None and len(_AUDIO_WAV_BYTES) > 44:
        try:
            segments, _ = stt.transcribe(
                io.BytesIO(_AUDIO_WAV_BYTES), language="en", vad_filter=False
            )
            return " ".join([segment.text.strip() for segment in segments])
        except Exception:
            pass  # fall through to the on-disk file below
    if not os.path.exists(AUDIO_FILE) or os.path.getsize(AUDIO_FILE) <= 44:
        return ""
    segments, _ = stt.transcribe(AUDIO_FILE, language="en", vad_filter=False)
    return " ".join([segment.text.strip() for segment in segments])

def query_llama_with_tools(user_prompt):
    """Sends prompt with tool definitions and handles iterative tool-calling loop."""
    todo_items = _read_todo_items()
    todo_text = (
        "\n".join(f"{i+1}. {item}" for i, item in enumerate(todo_items))
        if todo_items else "(todo.txt is empty)"
    )
    messages = [
        {"role": "system", "content": (
            "You are a helpful voice assistant. Keep final spoken answers short.\n"
            "You manage the user's todo list in todo.txt. Its current contents are:\n"
            f"{todo_text}\n"
            "Use list_todo, add_todo and remove_todo for tasks. Do not invent tasks. "
            "After add_todo or remove_todo, report the tool's result directly; "
            "do not call list_todo as well unless the user asked to see the list."
        )},
        {"role": "user", "content": user_prompt}
    ]

    for _ in range(3):  # Max 3 tool-call iterations per turn
        payload = {
            "messages": messages,
            "tools": TOOLS_SCHEMA,
            "temperature": 0.3,
            "max_tokens": 150
        }

        try:
            response = requests.post(LLAMA_SERVER_URL, json=payload, timeout=120)
            if response.status_code != 200:
                return f"Server Error {response.status_code}"

            response_data = response.json()["choices"][0]["message"]

            # Check if Qwen decided to call a tool
            if "tool_calls" in response_data and response_data["tool_calls"]:
                messages.append(response_data)

                for tool_call in response_data["tool_calls"]:
                    func_name = tool_call["function"]["name"]
                    func_args = json.loads(tool_call["function"]["arguments"])

                    if func_name in AVAILABLE_TOOLS:
                        tool_result = AVAILABLE_TOOLS[func_name](**func_args)
                    else:
                        tool_result = json.dumps({"error": f"Tool {func_name} not found"})

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "content": tool_result
                    })
                continue
            else:
                return response_data.get("content", "Done.")

        except requests.exceptions.ConnectionError:
            return "Error: Could not connect to llama-server."
        except requests.exceptions.ReadTimeout:
            return "Error: The model took too long to respond on your CPU. Try asking a simpler question."

def play_thinking_sound():
    """A short, soft blip while the model thinks -- a low, quiet tone
    with a smooth fade in and out, not a sharp ping."""
    rate = 22050
    duration = 0.15
    freq = 520
    amplitude = 0.25
    n = int(rate * duration)
    frames = bytearray()
    for i in range(n):
        t = i / rate
        # Sine envelope: fades in and out smoothly, so no click.
        env = math.sin(math.pi * i / n)
        sample = int(32767 * amplitude * env * math.sin(2 * math.pi * freq * t))
        frames += struct.pack("<h", sample)
    player = subprocess.Popen(
        ["aplay", "-r", str(rate), "-f", "S16_LE", "-t", "raw", "-"],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    player.communicate(input=bytes(frames))

def speak_text(text):
    """Speak `text` through Piper + aplay, streaming.

    The old version waited for Piper to synthesise the WHOLE reply
    (communicate) before aplay played a single sample, so nothing
    was heard until synthesis finished. Here Piper's stdout is
    piped into aplay in 8 KB chunks, so playback starts while
    synthesis is still running -- the reply is heard sooner and
    the "speak" time in the timing line is now mostly playback.
    Same voice (PIPER_MODEL_PATH) and same 22050 Hz rate.
    """
    print(f"\nAssistant: {text}\n")
    if not text:
        return
    piper_process = subprocess.Popen(
        ["piper", "--model", PIPER_MODEL_PATH, "--output-raw"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    player = subprocess.Popen(
        ["aplay", "-r", "22050", "-f", "S16_LE", "-t", "raw", "-"],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        # Feed Piper its text, then close its stdin so it starts
        # synthesising and producing audio on stdout.
        piper_process.stdin.write(text.encode("utf-8"))
        piper_process.stdin.close()
        # Stream Piper's raw PCM into aplay as it arrives.
        while True:
            chunk = piper_process.stdout.read(8192)
            if not chunk:
                break
            player.stdin.write(chunk)
    except (BrokenPipeError, OSError):
        # Piper died (bad model path?) or aplay went away (no audio
        # device) -- nothing more to play; fall through to cleanup.
        pass
    finally:
        # Close both stdins first, so neither child can block forever
        # waiting for input, then reap both processes.
        for proc_stdin in (piper_process.stdin, player.stdin):
            try:
                proc_stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass
        player.wait()
        piper_process.wait()

if __name__ == "__main__":
    # PyAudio setup is where all the ALSA/JACK probing noise comes
    # from, so silence fd 2 just for that part.
    with _silence_stderr():
        pa = pyaudio.PyAudio()
    mic_index = _choose_mic_index(pa)
    if mic_index is None:
        print("No input device found yet. Waiting for one to appear...")
        _list_input_devices(pa)
    result = None
    try:
        result = _open_mic(pa, mic_index)
    except KeyboardInterrupt:
        print("\nExiting voice assistant. Goodbye!")
        pa.terminate()
        sys.exit(0)
    if result is None:
        _list_input_devices(pa)
        pa.terminate()
        sys.exit(1)
    stream, stream_rate = result
    try:
        while True:
            t0 = time.time()
            _, record_seconds = listen_and_record(stream, stream_rate)
            t1 = time.time()
            user_text = transcribe_audio()
            t2 = time.time()

            if not user_text:
                continue

            print(f"You said: {user_text}")

            # Short soft blip so you know it's thinking.
            play_thinking_sound()

            # Query LLM with tool support
            reply = query_llama_with_tools(user_text)
            t3 = time.time()

            if reply:
                speak_text(reply)
            t4 = time.time()
            print(f"Timing: record {record_seconds:.1f}s, transcribe {t2-t1:.1f}s, "
                  f"LLM {t3-t2:.1f}s, speak {t4-t3:.1f}s, "
                  f"total (speech to end of reply) {t4-t1+record_seconds:.1f}s")

    except KeyboardInterrupt:
        print("\nExiting voice assistant. Goodbye!")
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()
