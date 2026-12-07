![System diagram](localVoiceAssistantForRPi5.png)
🎙️ Local AI Voice Assistant on a Raspberry Pi 5
Talk to a Pi. It talks back. No cloud, no subscription, no data leaving the house.
An offline, voice-controlled assistant that runs entirely on a Raspberry Pi 5 — speech in, speech out, with a local LLM that can actually do things. Ask it to manage your todo list, and it does: it calls a tool, updates a plain-text file, and tells you what it did.
> Mic → Whisper → Qwen → Piper → your TV speakers.  
> About 9–15 seconds, speech to end of reply.
![System diagram](pi5_speech_io_ai_tools_block_diagram.png)
Why this exists
Cloud voice assistants are fast, but they send your voice to someone else's server. This one doesn't. Everything — speech recognition, the language model, and speech synthesis — runs on the Pi in your living room, on a £60-ish board, using about as much power as a light bulb.
It also turns out to be a genuinely useful way to manage a todo list when your hands are busy.
What it can do
Listen — continuous listening via a USB microphone, with a voice-activity trigger so it only wakes up when you speak
Understand — a local LLM (Qwen 2.5 1.5B) that understands natural language and can call tools
Act — three todo tools built in:
`list_todo` — read the list out loud
`add_todo` — add an item
`remove_todo` — remove an item, by number or by name
Reply out loud — natural-sounding British voice (Piper, Amy) through the TV speakers
Extend it — the same tool mechanism can read a sensor, switch a light, or run a script. The todo list is just the proof it works. File tools are included in the code but switched off by default (`ENABLE_FILE_TOOLS = False`).
Why these models?
Job	Model	Why
Speech-to-text	faster-whisper, `base.en`, int8	Fast and accurate enough on a Pi CPU, ~2 s per utterance
Language model	Qwen 2.5 1.5B Instruct, Q4_K_M (~1 GB)	The smallest model I found that reliably calls tools — and it's fast: LLM replies in 1.6–4.4 s, versus ~10 s warm / 26–38 s cold for the 3B version
Text-to-speech	Piper, `en_GB-amy-medium`	Clear British voice, runs locally, no API key
The whole stack runs through llama.cpp, not Ollama — on this hardware llama.cpp is significantly faster, and it gives direct control over the prompt cache, which is what makes repeat questions quick.
Hardware
Raspberry Pi 5, 8 GB, Raspberry Pi OS (Trixie)
USB microphone — I use a cheap UACDemo mic from Amazon (ALSA `hw:2,0`)
TV — micro-HDMI from the Pi, for the display and for audio out through the TV speakers
Storage: NVMe drive (see the quirk below)
Install
```bash
git clone https://github.com/hipparchus2000/pi5-local-AI-with-voice-inout-with-tools.git
cd pi5-local-AI-with-voice-inout-with-tools
```
Then, in order:
`./install_models.sh` — downloads Qwen, Whisper and Piper models from Hugging Face as GGUF / ONNX files
`./install_python_packages.sh` — Python packages, in a virtual environment (`~/myenv`)
`./install_llama_cpp.sh` — downloads llama.cpp and compiles it for the Pi 5. This one takes a while (tens of minutes), and the Pi will get hot and throttle to 85 °C while it compiles — that's normal.
`list_audio.sh` is there to help debug the USB microphone if you need it.
Run
Two terminals. First, the LLM server:
```bash
./run_llama_server.sh
```
Then, in the other terminal, the voice loop:
```bash
./voice_pipeline_with_tools.sh
```
Just speak. It waits for silence before answering, so there's no need to rush — mumble first, think, then speak.
A typical exchange
Note the second todo request is much faster — that's the LLM prompt cache kicking in:
```
$ ./voice_pipeline_with_tools.sh

You said: Hello, how are you?
Assistant: Hello! I'm just a tool to help you manage your tasks. How can I assist you today?
Timing: record 1.7s, transcribe 1.8s, LLM 8.3s, speak 7.1s, total (speech to end of reply) 18.8s

You said: list my to-do's
Assistant: You have the following tasks in your todo list:
  1. finish documentation
  2. clean the house
  3. charge the battery in the van
  4. decorate kitchen
  5. wrap Christmas presents
Timing: record 1.8s, transcribe 1.8s, LLM 6.5s, speak 14.5s, total (speech to end of reply) 24.5s

You said: like to do is
Assistant: To do list: finish documentation, clean the house, charge the battery in the van, decorate kitchen, wrap Christmas presents.
Timing: record 1.1s, transcribe 1.7s, LLM 2.8s, speak 9.7s, total (speech to end of reply) 15.3s
```
With the 1.5B model, a typical round trip is now record ~2–4 s, transcribe ~2 s, LLM 1.6–4.4 s, speak ~3–6 s — about 9–15 s in total.
Project layout
```
.
├── voice_pipeline_with_tools.py   # the main loop: mic → Whisper → Qwen → Piper
├── voice_pipeline_with_tools.sh   # run the pipeline
├── run_llama_server.sh            # start llama-server on :8080
├── install_models.sh              # download the models
├── install_python_packages.sh     # Python deps
├── install_llama_cpp.sh           # build llama.cpp for the Pi 5
├── list_audio.sh                  # USB mic debugging
├── todo.txt                       # the todo list (plain text, not committed)
├── pi5_speech_io_ai_tools_block_diagram.png    # system diagram (above)
└── .gitignore                     # keeps models, venv and todo.txt out of git
```
Known quirks (honest notes)
NVMe: the SK hynix BC501A drive in my Pi drops off after ~750 MB of sustained writes. Resumable downloads and write-pacing help; it's a drive quirk, not a software bug.
HDMI: switching the TV away from the Pi can drop Pi Connect screen sharing. The voice pipeline keeps working — only the remote screen goes.
Login: Pi Connect screen sharing needs a local desktop login (autologin is off). The remote shell works without one.
Ideas for next
Read a temperature / humidity sensor and answer "how warm is it in here?"
Switch a light or a plug on and off by voice
Read the calendar out loud in the morning
A bigger model on a PC with a GPU — same script, much faster
Author
Jeff Davies — hipparchus2000@gmail.com
Built through a lot of trial and error, mostly on a Raspberry Pi 5 in Aberystwyth.
