"""
find_mic.py

Tests every microphone for 1.5 seconds each and shows which one hears you.
Keep talking the whole time (for example: "testing one two three...").

Run:  python find_mic.py
"""

import numpy as np
import sounddevice as sd

SECONDS = 1.5
SKIP_WORDS = ["voicemeeter", "stereo mix", "sound mapper", "primary sound"]

print("Keep talking loudly until the test finishes...\n")

results = []
for i, dev in enumerate(sd.query_devices()):
    if dev["max_input_channels"] < 1:
        continue
    name = dev["name"]
    if any(w in name.lower() for w in SKIP_WORDS):
        continue
    host = sd.query_hostapis(dev["hostapi"])["name"]
    sr = int(dev["default_samplerate"])
    try:
        audio = sd.rec(int(SECONDS * sr), samplerate=sr, channels=1,
                       dtype="float32", device=i)
        sd.wait()
    except Exception:
        print(f"[{i:>3}] {name} ({host})  -> cannot open")
        continue
    level = float(np.sqrt(np.mean(audio ** 2)))
    results.append((level, i, name, host))
    bar = "#" * min(40, int(level * 800))
    print(f"[{i:>3}] {level:.4f} {bar:<40} {name} ({host})")

if results:
    results.sort(reverse=True)
    level, i, name, host = results[0]
    print("\nLoudest device:")
    print(f"  id {i}: {name} ({host})  level {level:.4f}")
    print("\nIn stt_module.py use:  ContinuousSTT(device=%d, ...)" % i)
    if level < 0.005:
        print("\nAll levels are very low. Check that the mic is not muted and that\n"
              "Windows allows microphone access (Settings > Privacy > Microphone).")
else:
    print("No usable microphone found.")
