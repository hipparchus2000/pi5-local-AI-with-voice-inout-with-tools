# pi5-local-AI-with-voice-inout-with-tools
python program to implement voice in and out with local AI (LLM) and tool calling, so you can add delete and read from todo list

The program uses llama.cpp rather than ollama as this is significantly faster on this hardware. This is the framework that runs the model. I have through much trial and error and advice from AI chosen Qwen 2.5 1.5b 4 bit quantisation. Specifically as it is very solid, and also knows how to use tools. 

The three tools I've added in the code are list todos, add a todo and delete a todo. There are also deselected the ability to do the same to any file (assumes text). But you could change this to do anything in terms of reading hardware sensors, activiting a light or other bit of hardware.

So there is an install_model.sh which downloads qwen (LLM that does the processing of the input text) and whisper which is voice-in text out LLM. And also Piper text to speech LLM.So it runs 3 LLMs at the same time.

To install:

note - I use a USB microphone I bought cheap on Amazon, called UACDemo and the HDMI audio out through my TV. 
1. install_models.sh downloads the LLMs mentioned above from hugging face as GGUF files.
2. install_python_packages.sh   
3. install_python_packages.sh
4. install_llama_cpp.sh
step 4 downloads and compiles llama, can take a while.

The list_audio is to help with USB microphone debugging if you need it.

To run:
in one window run the LLM server like this:

./run_llama_server.sh 

then in another window run the python command loop like this:

./voice_pipeline_with_tools.sh 

Here is a typical exchange. Note the second time the todo list is requested, the LLM is faster due to LLM cache:

jeff@rpi5:~/pi5-local-AI-with-voice-inout-with-tools $ ./voice_pipeline_with_tools.sh 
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




Jeff Davies
hipparchus2000@gmail.com

