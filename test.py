import sounddevice as sd, numpy as np
extra = sd.WasapiSettings(auto_convert=True)
def cb(indata, f, t, s): print(f"level {np.sqrt(np.mean(indata**2)):.4f}", end="\r")
with sd.InputStream(samplerate=16000, channels=1, device=62,
                    extra_settings=extra, callback=cb):
    input("Speak... press Enter to stop\n")