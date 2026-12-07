cd ~/llama.cpp
cd ~/llama.cpp
rm -rf build
cmake -B build -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build -j 4

