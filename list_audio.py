import pyaudio

p = pyaudio.PyAudio()
for i in range(p.get_device_count()):
    dev_info = p.get_device_info_by_index(i)
    if dev_info.get("maxInputChannels") > 0:
        print(f"Index {i}: {dev_info.get('name')} (Channels: {dev_info.get('maxInputChannels')})")
p.terminate()
