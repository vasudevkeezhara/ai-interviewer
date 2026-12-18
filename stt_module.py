"""
stt_module.py  (put it in backend/modules/stt/transcribe.py)

Continuous English speech-to-text using NVIDIA Parakeet (NeMo).

What this version improves for ACCURACY:
  * Low-pass raised from 4 kHz to 7 kHz (4 kHz was cutting off s/f/t/th sounds).
  * No fixed gain + clipping on the audio the model hears. Each answer is
    normalized to a steady loudness instead.
  * Noise floor is measured at start-up, so the speech threshold fits your room.
  * A turn needs 0.2 s of real sound to start (coughs/keyboard clicks ignored).
  * Lone fillers / noise ("uh", "the") are not sent as answers.
  * Better default model (parakeet-tdt-0.6b-v2).
  * NeMo runs with num_workers=0 (on Windows each call used to spawn a process).
  * Warns when the mic drops audio because the CPU is too busy.
  * Test mode:  python transcribe.py --file recording.wav
    (checks the model alone, without microphone or filters)

Install (Python 3.10-3.12; CUDA GPU strongly recommended):
    pip install torch torchaudio
    pip install "nemo_toolkit[asr]" sounddevice numpy requests scipy
    pip install resemblyzer                 # only if ENABLE_SPEAKER_FILTER = True

Run:
    python transcribe.py                    # live microphone
    python transcribe.py --file test.wav    # test the model on a 16-bit wav file
    python transcribe.py --device 62        # pick a microphone id

IMPORTANT for barge-in: use headphones, or turn on echo cancellation in the
browser. Otherwise the mic hears the AI's own voice and thinks it is an
interruption.
"""

import argparse
import atexit
import collections
import logging
import os
import queue
import signal
import tempfile
import threading
import time
import wave
from math import gcd

import numpy as np
import requests
import sounddevice as sd
from scipy.signal import butter, resample_poly, sosfilt

# ------------------------------------------------------------------ settings
ORCHESTRATOR_URL = "http://127.0.0.1:8000"       # 127.0.0.1 is safer than localhost on Windows
STATUS_ENDPOINT = "/modules/status"
PARTIAL_ENDPOINT = "/modules/stt/partial"
TRANSCRIPT_ENDPOINT = "/modules/stt/transcript"
EVENT_ENDPOINT = "/modules/stt/event"
MODULE_NAME = "stt"

MIC_DEVICE = 62                 # id found by find_mic.py (None = Windows default)

SAMPLE_RATE = 16000
BLOCK_SECONDS = 0.1

# Parakeet model (downloaded once from Hugging Face, then cached):
#   nvidia/parakeet-tdt-0.6b-v2    English, most accurate small model, punctuation + capitals
#   nvidia/parakeet-tdt-1.1b       English, lowercase, no punctuation (set MODEL_HAS_PUNCTUATION = False)
#   nvidia/parakeet-ctc-1.1b       English, lowercase, no punctuation, fast
#   nvidia/parakeet-ctc-0.6b       English, lowercase, no punctuation (least accurate)
MODEL_NAME = "nvidia/parakeet-tdt-0.6b-v2"
MODEL_HAS_PUNCTUATION = True    # True only for models that output . ? !
DEVICE = "auto"                 # "auto" = GPU if available, else CPU | "cuda" | "cpu"

DEMO_BARGE_IN = False           # True = after each answer pretend the AI speaks for 6 s
DEBUG_SAVE_WAV = True           # saves what the MODEL hears to last_answer.wav - LISTEN to it!

# microphone level
INPUT_GAIN = 2.0                # used ONLY to measure loudness for speech detection
TARGET_RMS = 0.08               # each answer is normalized to this loudness before the model
MAX_NORM_GAIN = 20.0            # never boost more than this (stops amplifying pure noise)

# microphone filter (set ENABLE_FILTER = False to test without it)
ENABLE_FILTER = True
HIGH_PASS_HZ = 100              # cut everything below this (rumble, hum, desk bumps)
LOW_PASS_HZ = 7000              # cut everything above this. Keep >= 6000 or accuracy drops
FILTER_ORDER = 4                # steeper = sharper cut

# noise calibration at start-up (stay quiet for this long when the program starts)
CALIBRATION_SECONDS = 1.5
NOISE_MULTIPLIER = 3.0          # speech threshold = noise floor x this (never below SPEECH_THRESHOLD)

# optional: only accept the enrolled interviewee's voice
ENABLE_SPEAKER_FILTER = False
SPEAKER_THRESHOLD = 0.75        # similarity needed to accept (tune: 0.65-0.85)
MIN_VERIFY_SECONDS = 1.5        # shorter clips are too unreliable to judge, so they pass
ENROLL_SECONDS = 10             # how long the interviewee speaks during enroll()

# end-of-turn detection
SPEECH_THRESHOLD = 0.01         # minimum volume counted as speech
START_BLOCKS = 2                # blocks in a row that must be loud to start a turn (0.2 s)
SILENCE_SHORT = 1.0             # pause after which we check "is the sentence finished?"
SILENCE_LONG = 3.5              # max wait when the sentence looks unfinished (thinking)
MIN_UTTERANCE_SECONDS = 0.5     # ignore tiny noises
MAX_UTTERANCE_SECONDS = 180     # hard limit for one answer
PRE_ROLL_BLOCKS = 5             # keep 0.5 s before speech so the first word is not cut

# answers that are only one of these words are treated as noise and dropped
IGNORE_ALONE = {"uh", "um", "hm", "hmm", "mm", "mhm", "ah", "oh", "the", "a", "huh"}

# live partial text
ENABLE_PARTIALS = False         # live captions use extra compute; turn on only with a GPU
PARTIAL_INTERVAL = 1.0
PARTIAL_MAX_SECONDS = 30        # stop live captions for very long answers

# barge-in (both values are raised automatically if the room is noisy)
BARGE_IN_THRESHOLD = 0.04       # louder than normal speech threshold (ignores echo/noise)
BARGE_IN_BLOCKS = 4             # must stay loud for 0.4 s to count as an interruption

# health
HEARTBEAT_SECONDS = 5
MIC_TIMEOUT_SECONDS = 3

# words that mean "the sentence is not finished yet"
UNFINISHED_WORDS = {
    "and", "so", "but", "or", "because", "then", "um", "uh", "like", "the",
    "a", "an", "to", "of", "with", "that", "which", "if", "as", "also",
    "for", "in", "on", "at", "is", "are", "was", "my", "i", "we",
}


# ------------------------------------------------------------------ helpers
_post_failed_before = False


def post(endpoint, payload):
    """POST JSON to the orchestrator. Never crashes the module if it is offline."""
    global _post_failed_before
    try:
        requests.post(ORCHESTRATOR_URL + endpoint, json=payload, timeout=2)
        _post_failed_before = False
        return True
    except requests.RequestException:
        if not _post_failed_before:
            print(f"[stt] Orchestrator not reachable at {ORCHESTRATOR_URL} "
                  "(module keeps working).")
        _post_failed_before = True
        return False


def send_status(status, message, **extra):
    post(STATUS_ENDPOINT, {"module": MODULE_NAME, "status": status,
                           "message": message, "time": time.time(), **extra})


def rms(block):
    return float(np.sqrt(np.mean(block ** 2))) if len(block) else 0.0


def save_wav(audio, path="last_answer.wav"):
    """Save audio so you can LISTEN to what the model received."""
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(pcm.tobytes())


def load_wav(path):
    """Read a 16-bit PCM wav file as float32 mono at 16 kHz."""
    with wave.open(path, "rb") as f:
        sr, ch, width = f.getframerate(), f.getnchannels(), f.getsampwidth()
        raw = f.readframes(f.getnframes())
    if width != 2:
        raise ValueError("Only 16-bit PCM wav files are supported.")
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    if sr != SAMPLE_RATE:
        g = gcd(sr, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return audio


def prepare_audio(audio):
    """Remove DC offset and normalize loudness. Gives the model a steady level
    whether the person is close to the mic, far away, loud or quiet."""
    audio = audio.astype(np.float32)
    if len(audio) == 0:
        return audio
    audio = audio - np.mean(audio)
    level = rms(audio)
    if level < 1e-6:
        return audio
    audio = audio * min(TARGET_RMS / level, MAX_NORM_GAIN)
    peak = float(np.max(np.abs(audio)))
    if peak > 0.99:                              # scale down instead of clipping
        audio = audio * (0.99 / peak)
    return audio.astype(np.float32)


def list_microphones():
    return [{"id": i, "name": d["name"]}
            for i, d in enumerate(sd.query_devices())
            if d["max_input_channels"] > 0]


def looks_complete(text):
    """Does the sentence sound finished? (used to decide how long to wait)"""
    t = text.strip()
    if not t or t.endswith("...") or t.endswith(","):
        return False
    if MODEL_HAS_PUNCTUATION and t[-1] not in ".?!":
        return False
    words = t.rstrip(".?!").split()
    last = words[-1].lower() if words else ""
    return last not in UNFINISHED_WORDS


def is_filler_only(text):
    cleaned = "".join(c for c in text.lower() if c.isalnum() or c == " ").strip()
    return cleaned in IGNORE_ALONE


# ------------------------------------------------------------------ Parakeet model
_model = None
_model_lock = threading.Lock()      # the model handles one request at a time


def _pick_device():
    if DEVICE != "auto":
        return DEVICE
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def get_model():
    global _model
    if _model is None:
        logging.getLogger("nemo_logger").setLevel(logging.ERROR)   # quiet NeMo logs
        import nemo.collections.asr as nemo_asr
        device = _pick_device()
        print(f"[stt] Loading '{MODEL_NAME}' on {device} "
              "(first run downloads the model once)...")
        model = nemo_asr.models.ASRModel.from_pretrained(model_name=MODEL_NAME)
        model = model.to(device)
        model.eval()
        _model = model
        if device == "cpu":
            print("[stt] WARNING: running on CPU. Expect slow answers and "
                  "possible dropped audio. A CUDA GPU is strongly recommended.")
        try:                                           # warm-up: first call is slow
            _run_model(np.zeros(SAMPLE_RATE, dtype=np.float32))
        except Exception:
            pass
        print("[stt] Model ready.")
    return _model


def _extract_text(out):
    """NeMo returns strings or Hypothesis objects depending on version/model."""
    if isinstance(out, tuple):
        out = out[0]
    if not out:
        return ""
    first = out[0]
    if isinstance(first, (list, tuple)):
        first = first[0]
    return (first.text if hasattr(first, "text") else str(first)).strip()


def _call_transcribe(path):
    # num_workers=0 avoids spawning worker processes on every call (slow on Windows)
    for kwargs in ({"batch_size": 1, "num_workers": 0, "verbose": False},
                   {"batch_size": 1, "num_workers": 0},
                   {"batch_size": 1}):
        try:
            return _model.transcribe([path], **kwargs)
        except TypeError:
            continue
    return _model.transcribe([path])


def _run_model(audio):
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        save_wav(audio, path)
        return _extract_text(_call_transcribe(path))
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def transcribe(audio, prepared=False):
    """float32 16 kHz mono array -> dict(text, timing, pace)."""
    get_model()
    if not prepared:
        audio = prepare_audio(audio)
    start = time.time()
    with _model_lock:
        text = _run_model(audio)
    processing = time.time() - start
    duration = len(audio) / SAMPLE_RATE
    words = len(text.split())
    return {
        "text": text,
        "audio_seconds": round(duration, 2),
        "processing_seconds": round(processing, 2),
        "words": words,
        "words_per_minute": round(words / (duration / 60), 1) if duration else 0,
    }


# ------------------------------------------------------------------ main class
class ContinuousSTT:
    def __init__(self, device=None, on_partial=None, on_final=None, on_barge_in=None):
        """
        on_partial(text, likely_final, turn_id) : live text / "think now" signal
        on_final(result_dict)                   : finished answer
        on_barge_in()                           : person interrupted the AI
        """
        self.device = device
        self.on_partial = on_partial
        self.on_final = on_final
        self.on_barge_in = on_barge_in

        self._audio_q = queue.Queue()               # items are (block, level)
        self._stop = threading.Event()
        self._stream = None
        self._threads = []
        self._running = False

        self._last_audio_time = 0.0
        self._level = 0.0
        self._overflows = 0

        # band-pass filter (high-pass + low-pass); keeps its state between
        # blocks so there are no clicks at the 100 ms block boundaries
        self._sos = butter(FILTER_ORDER, [HIGH_PASS_HZ, LOW_PASS_HZ],
                           btype="bandpass", fs=SAMPLE_RATE, output="sos")
        self._zi = np.zeros((self._sos.shape[0], 2))

        # noise calibration
        self._calibrated = False
        self._calib_until = 0.0
        self._calib_levels = []
        self._speech_thr = SPEECH_THRESHOLD
        self._barge_thr = BARGE_IN_THRESHOLD

        # speaker filter (optional)
        self._encoder = None
        self._voiceprint = None
        if ENABLE_SPEAKER_FILTER:
            from resemblyzer import VoiceEncoder
            self._encoder = VoiceEncoder()

        # barge-in state
        self._ai_speaking = False
        self._loud_run = 0
        self._recent = collections.deque(maxlen=BARGE_IN_BLOCKS + PRE_ROLL_BLOCKS + 2)

        # turn state
        self.turn_id = 1
        self._frames = []
        self._started = False
        self._silent = 0.0
        self._total = 0.0
        self._candidate = None
        self._last_partial_text = ""

    # ---------------------------------------------------------- start / stop
    def start(self):
        if self._running:
            return
        if not list_microphones():
            send_status("error", "No microphone found.")
            raise RuntimeError("No microphone found.")

        send_status("starting", "Loading speech model...")
        get_model()

        # Windows WASAPI devices need auto-convert to accept 16 kHz audio
        extra = None
        try:
            dev = sd.query_devices(self.device, "input")
            if "WASAPI" in sd.query_hostapis(dev["hostapi"])["name"]:
                extra = sd.WasapiSettings(auto_convert=True)
        except Exception:
            pass

        print(f"[stt] Measuring room noise for {CALIBRATION_SECONDS} s - stay quiet...")
        self._calibrated = False
        self._calib_levels = []
        self._calib_until = time.time() + CALIBRATION_SECONDS

        try:
            self._stream = sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                blocksize=int(BLOCK_SECONDS * SAMPLE_RATE),
                device=self.device, callback=self._on_audio,
                extra_settings=extra)
            self._stream.start()                       # mic ON
        except Exception as e:
            send_status("error", f"Could not open microphone: {e}")
            raise

        self._running = True
        self._last_audio_time = time.time()
        atexit.register(self.stop)                     # mic OFF even on a crash

        targets = [self._worker, self._heartbeat]
        if ENABLE_PARTIALS:
            targets.append(self._partial_loop)
        for target in targets:
            t = threading.Thread(target=target, daemon=True)
            t.start()
            self._threads.append(t)

        send_status("ready", "Speech-to-text started, microphone is on.")
        print("[stt] Microphone ON. Listening...")

    def stop(self):
        if not self._running:
            return
        self._running = False
        self._stop.set()
        if self._stream is not None:                   # mic OFF
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        for t in self._threads:
            t.join(timeout=2)
        send_status("stopped", "Speech-to-text stopped, microphone released.")
        print("[stt] Microphone OFF.")

    def run_forever(self):
        signal.signal(signal.SIGTERM, lambda *_: self._stop.set())
        self.start()
        try:
            while not self._stop.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    # ---------------------------------------------------------- speaker filter
    def enroll(self, seconds=ENROLL_SECONDS):
        """Interviewee speaks alone for ~10 s. Call once before the interview."""
        if self._encoder is None:
            raise RuntimeError("Set ENABLE_SPEAKER_FILTER = True first.")
        print(f"[stt] Enrolling: please speak for {seconds} seconds...")
        audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                       channels=1, dtype="float32", device=self.device)
        sd.wait()
        self._voiceprint = self._embed(audio[:, 0])
        print("[stt] Voiceprint saved.")

    def _embed(self, audio):
        from resemblyzer import preprocess_wav
        return self._encoder.embed_utterance(
            preprocess_wav(audio, source_sr=SAMPLE_RATE))

    def is_target_speaker(self, audio):
        if self._encoder is None or self._voiceprint is None:
            return True                         # filter off / not enrolled: accept everyone
        if len(audio) / SAMPLE_RATE < MIN_VERIFY_SECONDS:
            return True                         # too short to judge: let it through
        score = float(np.dot(self._voiceprint, self._embed(audio)))
        print(f"[stt] speaker match: {score:.2f}")
        return score >= SPEAKER_THRESHOLD

    # ---------------------------------------------------------- AI speaking
    def set_ai_speaking(self, speaking: bool):
        """
        Call set_ai_speaking(True) when the avatar starts talking and
        set_ai_speaking(False) when it finishes.
        While True, the mic ignores normal sounds but still watches for an
        interruption (barge-in).
        """
        self._ai_speaking = speaking
        self._loud_run = 0

    # ---------------------------------------------------------- mic callback
    def _finish_calibration(self):
        noise = float(np.median(self._calib_levels)) if self._calib_levels else 0.0
        self._speech_thr = max(SPEECH_THRESHOLD, noise * NOISE_MULTIPLIER)
        self._barge_thr = max(BARGE_IN_THRESHOLD, self._speech_thr * 3)
        self._calibrated = True
        print(f"[stt] Room noise {noise:.4f} -> speech threshold "
              f"{self._speech_thr:.4f}, barge-in threshold {self._barge_thr:.4f}")

    def _on_audio(self, indata, frames, time_info, status):
        """Runs for every 100 ms of mic audio. Must stay very light."""
        if status and status.input_overflow:
            self._overflows += 1

        raw = indata[:, 0].astype(np.float64)
        if ENABLE_FILTER:
            raw, self._zi = sosfilt(self._sos, raw, zi=self._zi)   # band-pass
        else:
            raw = raw - np.mean(raw)
        block = raw.astype(np.float32)                 # what the model will hear
        level = rms(np.clip(block * INPUT_GAIN, -1.0, 1.0))        # used for detection only
        self._last_audio_time = time.time()
        self._level = level

        if not self._calibrated:                       # still measuring room noise
            if time.time() < self._calib_until:
                self._calib_levels.append(level)
                return
            self._finish_calibration()

        item = (block, level)
        self._recent.append(item)

        if self._ai_speaking:
            self._loud_run = self._loud_run + 1 if level >= self._barge_thr else 0
            if self._loud_run >= BARGE_IN_BLOCKS:
                self._ai_speaking = False              # interrupted!
                self._loud_run = 0
                for it in list(self._recent):          # keep the first words
                    self._audio_q.put(it)
                threading.Thread(target=self._fire_barge_in, daemon=True).start()
            return

        self._audio_q.put(item)

    def _fire_barge_in(self):
        print("[stt] >>> BARGE-IN: person interrupted the AI")
        post(EVENT_ENDPOINT, {"module": MODULE_NAME, "event": "barge_in",
                              "turn_id": self.turn_id, "time": time.time()})
        if self.on_barge_in:
            self.on_barge_in()

    # ---------------------------------------------------------- turn logic
    def _reset_turn(self):
        self._frames = []
        self._started = False
        self._silent = 0.0
        self._total = 0.0
        self._candidate = None
        self._last_partial_text = ""

    def _worker(self):
        """Cuts the endless audio into answers (turns)."""
        pre_roll = collections.deque(maxlen=PRE_ROLL_BLOCKS)
        start_run = 0

        while not self._stop.is_set():
            try:
                block, level = self._audio_q.get(timeout=0.5)
            except queue.Empty:
                continue

            loud = level >= self._speech_thr

            # waiting for the person to start speaking
            if not self._started:
                pre_roll.append(block)
                start_run = start_run + 1 if loud else 0
                if start_run >= START_BLOCKS:       # real sound, not a click
                    self._started = True
                    self._frames = list(pre_roll)
                    self._silent = self._total = 0.0
                    self._candidate = None
                    start_run = 0
                continue

            # person is mid-answer
            self._frames.append(block)
            self._total += BLOCK_SECONDS
            if loud:
                self._silent = 0.0
                self._candidate = None          # they kept talking: cancel the early guess
            else:
                self._silent += BLOCK_SECONDS

            too_long = self._total >= MAX_UTTERANCE_SECONDS

            # short pause: transcribe and check if the sentence looks finished
            if self._candidate is None and (self._silent >= SILENCE_SHORT or too_long):
                self._candidate = self._make_candidate()
                if self._candidate is None:     # noise, too short, filler, or another speaker
                    self._reset_turn()
                    pre_roll.clear()
                elif too_long:
                    self._emit_final()
                    pre_roll.clear()
                continue

            # decide whether to end the turn now
            if self._candidate is not None and self._audio_q.empty():
                if self._candidate["complete"] or self._silent >= SILENCE_LONG:
                    self._emit_final()
                    pre_roll.clear()

    def _make_candidate(self):
        audio = np.concatenate(self._frames)
        if len(audio) / SAMPLE_RATE < MIN_UTTERANCE_SECONDS:
            return None
        prepared = prepare_audio(audio)
        if DEBUG_SAVE_WAV:
            save_wav(prepared)                  # exactly what the model hears
        if not self.is_target_speaker(prepared):   # someone else's voice: ignore
            return None
        result = transcribe(prepared, prepared=True)
        if not result["text"] or is_filler_only(result["text"]):
            return None
        result["complete"] = looks_complete(result["text"])
        if result["complete"]:
            # "think early": the orchestrator can start the LLM right now
            self._send_partial(result["text"], likely_final=True)
        return result

    def _emit_final(self):
        result = dict(self._candidate)
        result.pop("complete", None)
        result["turn_id"] = self.turn_id
        print(f"[stt] You said: {result['text']}  ({result['processing_seconds']}s)")
        post(TRANSCRIPT_ENDPOINT, {"module": MODULE_NAME, **result, "time": time.time()})
        if self.on_final:
            self.on_final(result)
        self.turn_id += 1
        self._reset_turn()

    def _send_partial(self, text, likely_final):
        self._last_partial_text = text
        post(PARTIAL_ENDPOINT, {"module": MODULE_NAME, "text": text,
                                "likely_final": likely_final,
                                "turn_id": self.turn_id, "time": time.time()})
        if self.on_partial:
            self.on_partial(text, likely_final, self.turn_id)

    # ---------------------------------------------------------- live captions
    def _partial_loop(self):
        """While the person speaks, transcribe the audio so far every second."""
        while not self._stop.wait(PARTIAL_INTERVAL):
            if not self._started:
                continue
            frames = list(self._frames)
            if not frames:
                continue
            audio = np.concatenate(frames)
            seconds = len(audio) / SAMPLE_RATE
            if seconds < 1.0 or seconds > PARTIAL_MAX_SECONDS:
                continue
            text = transcribe(audio)["text"]
            if text and text != self._last_partial_text and self._started:
                self._send_partial(text, likely_final=False)

    # ---------------------------------------------------------- health
    def _heartbeat(self):
        while not self._stop.is_set():
            if self._overflows:
                print(f"[stt] WARNING: the mic dropped audio {self._overflows}x "
                      "(CPU too busy). Use a GPU or a smaller model, "
                      "and keep ENABLE_PARTIALS off.")
                self._overflows = 0
            if time.time() - self._last_audio_time < MIC_TIMEOUT_SECONDS:
                send_status("working", "Speech-to-text is working properly.",
                            mic_level=round(self._level, 4),
                            ai_speaking=self._ai_speaking)
            else:
                send_status("error", "No audio from the microphone (unplugged, "
                                     "muted or in use by another app).")
            self._stop.wait(HEARTBEAT_SECONDS)


# ------------------------------------------------------------------ main
def run_file_test(path):
    """Transcribe a wav file with the model only (no mic, no filter)."""
    print(f"[test] Reading {path}")
    audio = load_wav(path)
    result = transcribe(audio)
    print(f"[test] Audio: {result['audio_seconds']} s, "
          f"processed in {result['processing_seconds']} s")
    print(f"[test] Text : {result['text']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="transcribe a 16-bit wav file and exit (model test)")
    ap.add_argument("--device", type=int, default=MIC_DEVICE, help="microphone id")
    args = ap.parse_args()

    if args.file:
        run_file_test(args.file)
        raise SystemExit

    print("Microphones found:")
    for m in list_microphones():
        print(f"  [{m['id']}] {m['name']}")

    stt = ContinuousSTT(
        device=args.device,
        on_partial=lambda text, likely, turn: print(
            f"[stt] {'THINK NOW' if likely else 'partial  '}: {text}"),
    )

    # Demo of barge-in: after each answer we pretend the AI speaks for 6 s.
    # Start talking during those 6 s to interrupt it.
    def fake_ai_reply(result):
        def run():
            stt.set_ai_speaking(True)
            print("[demo] AI is speaking for 6 s... try interrupting it!")
            for _ in range(60):
                time.sleep(0.1)
                if not stt._ai_speaking:          # interrupted
                    return
            stt.set_ai_speaking(False)
            print("[demo] AI finished speaking.")
        threading.Thread(target=run, daemon=True).start()

    if DEMO_BARGE_IN:
        stt.on_final = fake_ai_reply

    if ENABLE_SPEAKER_FILTER:
        stt.enroll()        # interviewee speaks alone for ~10 s

    stt.run_forever()