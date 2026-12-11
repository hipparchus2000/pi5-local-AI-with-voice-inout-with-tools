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
try:
    import numpy as np
except ImportError:
    np = None
    print(
        "WARNING: numpy is not installed -- audio downsampling and RMS "
        "will use the slow pure-Python path. Run: pip install numpy",
        file=sys.stderr,
    )

# Configuration
LLAMA_SERVER_URL = "http://localhost:8080/v1/chat/completions"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PIPER_MODEL_PATH = os.path.join(BASE_DIR, "voices", "en_US-amy-medium.onnx")
TODO_FILE = os.path.join(BASE_DIR, "todo.txt")
ENABLE_FILE_TOOLS = False

WHISPER_MODEL_SIZE = "base.en"
WHISPER_CPU_THREADS = 4
AUDIO_FILE = "temp_input.wav"

# Voice-activity settings
SPEECH_THRESHOLD = 160
SILENCE_SECONDS = 0.9  
MAX_SECONDS = 10        
SAMPLE_RATE = 16000    
FRAMES_PER_BUFFER = 1024

print("Loading Whisper model...")
stt = WhisperModel(
    WHISPER_MODEL_SIZE, device="cpu", compute_type="int8",
    cpu_threads=WHISPER_CPU_THREADS,
)
print("Whisper model loaded.")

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
        return json.dumps({"content": content[:2000]})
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
    """Remove a task from todo.txt."""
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

AVAILABLE_TOOLS = {
    "list_directory": list_directory,
    "read_local_file": read_local_file,
    "write_local_file": write_local_file,
    "list_todo": list_todo,
    "add_todo": add_todo,
    "remove_todo": remove_todo,
}

if not ENABLE_FILE_TOOLS:
    for _name in ("list_directory", "read_local_file", "write_local_file"):
        AVAILABLE_TOOLS.pop(_name, None)

TOOLS_SCHEMA = [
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

# --- Microphone / Audio Helpers ---

def _find_mic_index(pa):
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info.get("maxInputChannels", 0) > 0 and (
            "UACDemo" in info["name"] or "USB Audio" in info["name"] or "default" in info["name"].lower()
        ):
            return i
    return None

def _input_devices(pa):
    devices = []
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info.get("maxInputChannels", 0) > 0:
            devices.append((i, info["name"]))
    return devices

def _find_mic_index_or_single(pa):
    matched = _find_mic_index(pa)
    if matched is not None:
        return matched
    inputs = _input_devices(pa)
    if len(inputs) == 1:
        return inputs[0][0]
    return None

def _choose_mic_index(pa):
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
    for attempt in range(1, max_attempts + 1):
        try:
            with _silence_stderr():
                if mic_index is None:
                    mic_index = _find_mic_index_or_single(pa)
                stream, stream_rate = _open_mic_stream(pa, mic_index)
            if attempt > 1:
                print("Mic is back -- opening stream successfully.")
            return stream, stream_rate
        except OSError:
            if attempt == 1:
                print("Mic not available -- waiting for it...")
            time.sleep(wait_seconds)
    print("Could not open the mic. Check connection.")
    return None

def _list_input_devices(pa):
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
    raise OSError("Could not open the mic at any tested rate.")

def _downsample_py(data, factor):
    if factor == 1:
        return data
    samples = struct.unpack("<%dh" % (len(data) // 2), data)
    out = [samples[int(i * factor)] for i in range(int(len(samples) / factor))]
    return struct.pack("<%dh" % len(out), *out)

def _rms_py(data):
    if len(data) < 2:
        return 0
    samples = struct.unpack("<%dh" % (len(data) // 2), data)
    return math.sqrt(sum(s * s for s in samples) / len(samples))

def _downsample(data, factor):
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
    if len(data) < 2:
        return 0
    if np is None:
        return _rms_py(data)
    samples = np.frombuffer(data, dtype="<i2").astype(np.float64)
    return float(np.sqrt(np.mean(samples * samples)))

_AUDIO_WAV_BYTES = None

def listen_and_record(stream, stream_rate):
    global _AUDIO_WAV_BYTES
    factor = stream_rate / SAMPLE_RATE
    frame_seconds = (FRAMES_PER_BUFFER / factor) / SAMPLE_RATE
    trigger_frames = 5  
    silence_frames = max(1, int(SILENCE_SECONDS / frame_seconds))
    max_frames = int(MAX_SECONDS / frame_seconds)
    preroll_frames = max(1, int(0.5 / frame_seconds))
    preroll = []

    print("\n🎤 Listening for speech... (speak now)")
   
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
                print("🔴 Speech detected, recording...")
                break
        else:
            above = max(0, above - 1)
    record_start = time.time()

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

    keep = last_speech + max(1, int(0.5 / frame_seconds)) + 1
    frames = frames[:keep]
   
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(b"".join(frames))
    _AUDIO_WAV_BYTES = buf.getvalue()
    return AUDIO_FILE, time.time() - record_start

def transcribe_audio():
    print("⏳ Transcribing audio...")
    if _AUDIO_WAV_BYTES is not None and len(_AUDIO_WAV_BYTES) > 44:
        try:
            segments, _ = stt.transcribe(
                io.BytesIO(_AUDIO_WAV_BYTES), language="en", vad_filter=False
            )
            return " ".join([segment.text.strip() for segment in segments])
        except Exception:
            pass
    if not os.path.exists(AUDIO_FILE) or os.path.getsize(AUDIO_FILE) <= 44:
        return ""
    segments, _ = stt.transcribe(AUDIO_FILE, language="en", vad_filter=False)
    return " ".join([segment.text.strip() for segment in segments])

def query_llama_with_tools(user_prompt):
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
            "Use list_todo, add_todo and remove_todo for tasks."
        )},
        {"role": "user", "content": user_prompt}
    ]

    for _ in range(3):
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
            return "Error: The model took too long to respond."

def play_thinking_sound():
    rate = 22050
    duration = 0.15
    freq = 520
    amplitude = 0.25
    n = int(rate * duration)
    frames = bytearray()
    for i in range(n):
        t = i / rate
        env = math.sin(math.pi * i / n)
        sample = int(32767 * amplitude * env * math.sin(2 * math.pi * freq * t))
        frames += struct.pack("<h", sample)
    player = subprocess.Popen(
        ["aplay", "-r", str(rate), "-f", "S16_LE", "-t", "raw", "-"],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    player.communicate(input=bytes(frames))

def speak_text(text):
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
        piper_process.stdin.write(text.encode("utf-8"))
        piper_process.stdin.close()
        while True:
            chunk = piper_process.stdout.read(8192)
            if not chunk:
                break
            player.stdin.write(chunk)
    except (BrokenPipeError, OSError):
        pass
    finally:
        for proc_stdin in (piper_process.stdin, player.stdin):
            try:
                proc_stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass
        player.wait()
        piper_process.wait()

if __name__ == "__main__":
    with _silence_stderr():
        pa = pyaudio.PyAudio()
       
    mic_index = _choose_mic_index(pa)
    if mic_index is None:
        print("No input device found.")
        _list_input_devices(pa)
        pa.terminate()
        sys.exit(1)
       
    result = None
    try:
        result = _open_mic(pa, mic_index)
    except KeyboardInterrupt:
        print("\nExiting. Goodbye!")
        pa.terminate()
        sys.exit(0)
       
    if result is None:
        pa.terminate()
        sys.exit(1)
       
    stream, stream_rate = result
    print(f"Microphone opened successfully at {stream_rate} Hz.")

    try:
        while True:
            t0 = time.time()
            _, record_seconds = listen_and_record(stream, stream_rate)
            t1 = time.time()
           
            user_text = transcribe_audio()
            t2 = time.time()

            if not user_text:
                print("(No speech recognized, listening again...)")
                continue

            print(f"You said: {user_text}")
            play_thinking_sound()

            reply = query_llama_with_tools(user_text)
            t3 = time.time()

            if reply:
                speak_text(reply)
            t4 = time.time()
           
            print(f"[Timing: record {record_seconds:.1f}s, transcribe {t2-t1:.1f}s, LLM {t3-t2:.1f}s, speak {t4-t3:.1f}s]")

    except KeyboardInterrupt:
        print("\nExiting voice assistant. Goodbye!")
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()
