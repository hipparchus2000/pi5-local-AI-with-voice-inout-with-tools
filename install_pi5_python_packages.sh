sudo apt install portaudio19-dev
python3 -m venv ~/myenv
source ~/myenv/bin/activate
pip install pyaudio
sudo apt install -y pkg-config libavformat-dev libavcodec-dev libavdevice-dev libavutil-dev libavfilter-dev libswscale-dev libswresample-dev
pip install "av<15"

