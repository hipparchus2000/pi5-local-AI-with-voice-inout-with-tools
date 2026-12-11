"""List the Pi's audio input devices and pick the mic source.

Same choosing rule as voice_pipeline_with_tools.py:
- one input device  -> use it automatically, print it;
- several           -> list them and ask which one, by number;
                      the "UACDemo" / "USB Audio" name match, if any,
                      is the default (Enter takes it);
- none              -> say so.

Prints the chosen PyAudio device index at the end -- that is the
number to use when a script needs one (input_device_index=...).
Run via ./list_audio.sh
"""
import pyaudio

NAME_MATCHES = ("UACDemo", "USB Audio")


def main():
    p = pyaudio.PyAudio()
    try:
        inputs = []
        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            if info.get("maxInputChannels", 0) > 0:
                inputs.append((i, info["name"], info.get("maxInputChannels")))
        if not inputs:
            print("No input devices found.")
            return

        matched = next(
            (i for i, name, _ch in inputs
             if any(m in name for m in NAME_MATCHES)),
            None,
        )

        if len(inputs) == 1:
            i, name, channels = inputs[0]
            if matched is None:
                print(f"Only one input device: {name}")
            print(f"Using input device index {i}: {name} "
                  f"(Channels: {channels})")
            return

        print("Input devices:")
        for n, (i, name, channels) in enumerate(inputs, 1):
            mark = " (default)" if matched is not None and i == matched else ""
            print(f"  {n}: Index {i}: {name} (Channels: {channels}){mark}")
        default = 1
        if matched is not None:
            default = next(n for n, (i, _n, _c) in enumerate(inputs, 1)
                           if i == matched)
        while True:
            try:
                choice = input(
                    f"Choose a microphone [1-{len(inputs)}] "
                    f"(default {default}): "
                ).strip()
            except (EOFError, KeyboardInterrupt):
                print("\nNo microphone chosen.")
                return
            if choice == "":
                chosen = inputs[default - 1]
                break
            if choice.isdigit() and 1 <= int(choice) <= len(inputs):
                chosen = inputs[int(choice) - 1]
                break
            print(f"Please enter a number from 1 to {len(inputs)}.")
        i, name, channels = chosen
        print(f"Chosen input device index {i}: {name} "
              f"(Channels: {channels})")
    finally:
        p.terminate()


if __name__ == "__main__":
    main()
