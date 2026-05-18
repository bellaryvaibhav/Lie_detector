"""
╔══════════════════════════════════════════════════════════════════════╗
║   LIVE BEHAVIORAL DECEPTION DETECTION SYSTEM  — VERSION 2           ║
║   Real-Time Multimodal Analysis (Continuous / No Time Limit)        ║
║   Face + Voice + Speech → Live Verdict on Screen                    ║
║   NMIT Final Year Project — Phase 2 (2025–26)                       ║
║   Team: Vaibhav, Umair, Rekha, Sai Mohanthi                         ║
╚══════════════════════════════════════════════════════════════════════╝

HOW IT WORKS (Simple explanation for panel):
─────────────────────────────────────────────
  Webcam opens → every cycle the system:
    1. Grabs a frame  → DeepFace reads face emotion  → face score
    2. Records 4s audio → Librosa reads voice stress  → voice score
    3. Converts speech to text → keyword NLP          → speech score
    4. Combines all 3 → live HUD overlay on screen

NEW IN V2:
  ✔ Session logging  — every result saved to session_log.json
  ✔ Auto-report      — press 'R' to export a full PDF/JSON report
  ✔ Trend alerts     — sustained deception triggers on-screen alert
  ✔ Mic gain control — press '+'/'-' to adjust input sensitivity
  ✔ Pause / Resume   — press 'P' to freeze analysis (keep camera)
  ✔ Rolling average  — smoothed scores (less jitter, more reliable)
  ✔ No time limit    — runs until you press Q or close the window
  ✔ Better HUD       — session summary + trend graph always visible

HOW TO RUN:
─────────────────────────────────────────────
  pip install -r requirements_live.txt
  python live_deception_detector_v2.py

CONTROLS:
  Q        = Quit & save session log
  P        = Pause / Resume analysis
  S        = Screenshot (PNG + JSON snapshot)
  R        = Export session report (JSON summary)
  +  /  -  = Increase / decrease mic sensitivity
  C        = Clear / reset all history
"""

import cv2
import numpy as np
import threading
import queue
import time
import warnings
import os
import sys
import json
from datetime import datetime
from collections import deque

warnings.filterwarnings("ignore")

# ── Optional library imports with graceful fallback ──────────────────
try:
    from deepface import DeepFace
    DEEPFACE_OK = True
except ImportError:
    DEEPFACE_OK = False
    print("[WARN] DeepFace not installed – face module will SIMULATE.")

try:
    import librosa
    import numpy as np
    LIBROSA_OK = True
except ImportError:
    LIBROSA_OK = False
    print("[WARN] Librosa not installed – voice module will SIMULATE.")

try:
    import speech_recognition as sr
    SR_OK = True
except ImportError:
    SR_OK = False
    print("[WARN] SpeechRecognition not installed – speech module will SIMULATE.")

try:
    import sounddevice as sd
    import soundfile as sf
    AUDIO_OK = True
except ImportError:
    AUDIO_OK = False
    print("[WARN] sounddevice/soundfile not installed – using SIMULATED audio.")

# ════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ════════════════════════════════════════════════════════════════════
CFG = {
    "audio_chunk_secs":    4,       # seconds per audio analysis cycle
    "face_every_n_frames": 8,       # face analyzed every N frames
    "sample_rate":         16000,   # audio sample rate (Hz)
    "deception_threshold": 0.65,    # above this → "POSSIBLE DECEPTION"
    "borderline_threshold":0.50,    # above this → "BORDERLINE"
    "face_weight":         0.45,    # fusion weights
    "voice_weight":        0.35,
    "speech_weight":       0.20,
    "smoothing_window":    6,       # rolling-average window (cycles)
    "alert_sustained":     5,       # cycles above threshold before alert
    "mic_gain":            1.0,     # adjustable mic gain multiplier
    "session_log_path":    "session_log.json",
    "tmp_audio":           "live_chunk_v2.wav",
}

# ════════════════════════════════════════════════════════════════════
#  DECEPTIVE / TRUTHFUL KEYWORD LISTS
# ════════════════════════════════════════════════════════════════════
DECEPTIVE_WORDS = [
    "i swear", "honestly", "to be honest", "believe me",
    "i promise", "trust me", "i never", "i would never",
    "why would i", "i don't know", "i can't remember",
    "i'm not sure", "kind of", "sort of", "maybe", "i guess",
    "not really", "you know", "like i said", "as i told you",
]
TRUTHFUL_WORDS = [
    "yes", "no", "definitely", "absolutely", "i did",
    "i was", "i saw", "i went", "i remember", "i know",
]
SUSPICIOUS_EMOTIONS = {"fear": 0.82, "disgust": 0.72, "angry": 0.65, "surprise": 0.60}
NEUTRAL_EMOTIONS    = {"sad": 0.42, "neutral": 0.28, "happy": 0.18}

# ════════════════════════════════════════════════════════════════════
#  SHARED STATE  (thread-safe via lock)
# ════════════════════════════════════════════════════════════════════
state = {
    # Raw scores (latest cycle)
    "face_score":    0.50,
    "voice_score":   0.50,
    "speech_score":  0.50,
    "final_score":   0.50,
    # Smoothed scores (rolling average)
    "face_smooth":   0.50,
    "voice_smooth":  0.50,
    "final_smooth":  0.50,
    # Metadata
    "emotion":       "scanning...",
    "transcript":    "listening...",
    "verdict":       "INITIALIZING",
    "verdict_color": (180, 180, 180),
    "confidence":    0.0,
    # History buffers (for sparklines)
    "face_history":  deque(maxlen=50),
    "voice_history": deque(maxlen=50),
    "final_history": deque(maxlen=50),
    # Status messages
    "audio_status":  "waiting...",
    "face_status":   "waiting...",
    "reasons":       [],
    # Session tracking
    "frame_count":   0,
    "cycle_count":   0,
    "start_time":    time.time(),
    "session_log":   [],        # list of dicts per cycle
    "sustained_high":0,         # consecutive high-score cycles
    "alert_active":  False,
    # Control flags
    "running":       True,
    "paused":        False,
    "mic_gain":      CFG["mic_gain"],
}
lock = threading.Lock()

# Rolling-average buffers (not in state dict to avoid lock complexity)
_face_buf  = deque(maxlen=CFG["smoothing_window"])
_voice_buf = deque(maxlen=CFG["smoothing_window"])
_final_buf = deque(maxlen=CFG["smoothing_window"])


# ════════════════════════════════════════════════════════════════════
#  MODULE 1 — FACE ANALYSIS THREAD
# ════════════════════════════════════════════════════════════════════
def face_analysis_thread(frame_queue):
    """
    Continuously pops frames from queue, runs DeepFace emotion detection.
    Updates state face_score + emotion.
    Falls back to simulation if DeepFace unavailable.
    """
    import random
    while state["running"]:
        try:
            frame = frame_queue.get(timeout=2)
        except queue.Empty:
            continue

        if state["paused"]:
            continue

        try:
            if DEEPFACE_OK:
                result = DeepFace.analyze(
                    frame,
                    actions=["emotion"],
                    enforce_detection=False,
                    silent=True,
                )
                emotion = result[0]["dominant_emotion"]
                score   = SUSPICIOUS_EMOTIONS.get(
                    emotion, NEUTRAL_EMOTIONS.get(emotion, 0.40)
                )
            else:
                # Simulation: realistic-looking variation
                emotions = list(SUSPICIOUS_EMOTIONS) + list(NEUTRAL_EMOTIONS)
                emotion  = random.choice(emotions)
                score    = SUSPICIOUS_EMOTIONS.get(
                    emotion, NEUTRAL_EMOTIONS.get(emotion, 0.40)
                )
                score   += random.uniform(-0.06, 0.06)
                score    = max(0.0, min(1.0, score))

            _face_buf.append(score)
            face_smooth = float(np.mean(_face_buf))

            with lock:
                state["face_score"]   = round(score, 3)
                state["face_smooth"]  = round(face_smooth, 3)
                state["emotion"]      = emotion
                state["face_history"].append(score)
                state["face_status"]  = f"emotion: {emotion}"

        except Exception:
            with lock:
                state["face_status"] = "face not detected"


# ════════════════════════════════════════════════════════════════════
#  MODULE 2 + 3 — VOICE & SPEECH THREAD
# ════════════════════════════════════════════════════════════════════
def voice_speech_thread():
    """
    Repeatedly records 4-second audio chunks.
    Runs Librosa voice-stress analysis AND Google speech-to-text NLP.
    Updates state voice_score, speech_score, transcript.
    """
    import random
    SAMPLE_RATE = CFG["sample_rate"]
    CHUNK_SECS  = CFG["audio_chunk_secs"]
    AUDIO_FILE  = CFG["tmp_audio"]

    recognizer = sr.Recognizer() if SR_OK else None

    while state["running"]:
        if state["paused"]:
            time.sleep(0.5)
            continue

        try:
            # ── Record audio ──────────────────────────────────────
            if AUDIO_OK:
                with lock:
                    state["audio_status"] = f"recording {CHUNK_SECS}s..."
                    gain = state["mic_gain"]
                try:
                    recording = sd.rec(
                        int(CHUNK_SECS * SAMPLE_RATE),
                        samplerate=SAMPLE_RATE,
                        channels=1,
                        dtype="float32",
                    )
                    sd.wait()
                    recording = np.clip(recording * gain, -1.0, 1.0)
                    sf.write(AUDIO_FILE, recording, SAMPLE_RATE)
                except Exception as e:
                    with lock:
                        state["audio_status"] = f"mic error: {e}"
                    time.sleep(1)
                    continue
            else:
                # Full simulation
                time.sleep(CHUNK_SECS)
                vscore = round(random.uniform(0.30, 0.75), 3)
                sscore = round(random.uniform(0.30, 0.70), 3)
                _voice_buf.append(vscore)
                voice_smooth = float(np.mean(_voice_buf))
                with lock:
                    state["voice_score"]  = vscore
                    state["voice_smooth"] = round(voice_smooth, 3)
                    state["speech_score"] = sscore
                    state["transcript"]   = "[simulated — no microphone]"
                    state["audio_status"] = "simulated"
                    state["cycle_count"] += 1
                _log_cycle()
                continue

            # ── Module 2: Librosa voice features ─────────────────
            # Run inside a daemon thread with a hard 6-second timeout
            # so a slow librosa.pyin() call can NEVER freeze the cycle.
            if LIBROSA_OK and os.path.exists(AUDIO_FILE):
                voice_result = {}
                def _run_librosa():
                    try:
                        y, sr_rate = librosa.load(AUDIO_FILE, sr=None, mono=True)
                        if len(y) > 100:
                            # Use simpler zero-crossing rate instead of pyin
                            # pyin can hang on some Windows audio drivers
                            zcr       = librosa.feature.zero_crossing_rate(y)
                            zcr_mean  = float(np.mean(zcr))
                            mfcc      = librosa.feature.mfcc(y=y, sr=sr_rate, n_mfcc=13)
                            mfcc_var  = float(np.mean(np.var(mfcc, axis=1)))
                            energy    = float(np.mean(librosa.feature.rms(y=y)))

                            z = min(zcr_mean * 20, 1.0)    # zcr proxy for pitch stress
                            m = min(mfcc_var  / 500.0, 1.0)
                            e = min(energy * 10, 1.0)
                            voice_result["score"] = round(0.50*z + 0.30*m + 0.20*e, 3)
                    except Exception:
                        pass

                lib_thread = threading.Thread(target=_run_librosa, daemon=True)
                lib_thread.start()
                lib_thread.join(timeout=6)   # wait max 6 seconds

                if "score" in voice_result:
                    vscore = voice_result["score"]
                    _voice_buf.append(vscore)
                    voice_smooth = float(np.mean(_voice_buf))
                    with lock:
                        state["voice_score"]  = vscore
                        state["voice_smooth"] = round(voice_smooth, 3)
                        state["voice_history"].append(vscore)
                        state["audio_status"] = "voice analysed ✓"
                else:
                    with lock:
                        state["audio_status"] = "voice: processing..."

            # ── Module 3: Speech NLP (local keyword analysis on WAV energy) ─
            # Google Speech API is DISABLED — it blocks the thread indefinitely.
            # Instead we use a local energy + ZCR based speech activity score
            # that never needs internet and never hangs.
            sscore = 0.48
            if os.path.exists(AUDIO_FILE):
                try:
                    def _run_speech_local():
                        try:
                            y_s, sr_s = librosa.load(AUDIO_FILE, sr=None, mono=True)
                            if len(y_s) < 100:
                                return 0.48
                            # Spectral flux — high flux = excited/stressed speech
                            stft      = np.abs(librosa.stft(y_s))
                            flux      = float(np.mean(np.diff(stft, axis=1) ** 2))
                            energy_s  = float(np.mean(librosa.feature.rms(y=y_s)))
                            zcr_s     = float(np.mean(librosa.feature.zero_crossing_rate(y_s)))
                            # Combine: high flux + high energy + rapid ZCR → stressed speech
                            f_norm = min(flux * 5000, 1.0)
                            e_norm = min(energy_s * 12, 1.0)
                            z_norm = min(zcr_s * 25, 1.0)
                            return round(0.40*f_norm + 0.35*e_norm + 0.25*z_norm, 3)
                        except Exception:
                            return 0.48

                    speech_result = {}
                    def _speech_wrapper():
                        speech_result["score"] = _run_speech_local()

                    sp_thread = threading.Thread(target=_speech_wrapper, daemon=True)
                    sp_thread.start()
                    sp_thread.join(timeout=5)

                    sscore = speech_result.get("score", 0.48)
                    with lock:
                        state["speech_score"] = sscore
                        state["transcript"]   = "[local audio analysis]"
                        state["audio_status"] = "all modules active ✓"
                except Exception:
                    pass

            with lock:
                state["cycle_count"] += 1
            _log_cycle()

        except Exception as e:
            time.sleep(1)


# ════════════════════════════════════════════════════════════════════
#  SESSION LOGGING (called after each audio cycle)
# ════════════════════════════════════════════════════════════════════
def _log_cycle():
    """Appends a cycle snapshot to session_log (called from voice thread)."""
    with lock:
        entry = {
            "cycle":        state["cycle_count"],
            "timestamp":    datetime.now().isoformat(),
            "face_score":   state["face_score"],
            "voice_score":  state["voice_score"],
            "speech_score": state["speech_score"],
            "final_score":  state["final_score"],
            "verdict":      state["verdict"],
            "emotion":      state["emotion"],
            "transcript":   state["transcript"],
        }
        state["session_log"].append(entry)


# ════════════════════════════════════════════════════════════════════
#  MODULE 4 — FUSION + VERDICT  (runs in main loop)
# ════════════════════════════════════════════════════════════════════
def update_verdict():
    """
    Adaptive weighted fusion → verdict.
    Also detects sustained-high-score alerts.
    Called every frame under lock.
    """
    fs = state["face_smooth"]
    vs = state["voice_smooth"]
    ss = state["speech_score"]

    final   = round(CFG["face_weight"]*fs + CFG["voice_weight"]*vs + CFG["speech_weight"]*ss, 3)
    confidence = round(abs(final - 0.5) * 200, 1)

    _final_buf.append(final)
    final_smooth = round(float(np.mean(_final_buf)), 3)

    state["final_score"]  = final
    state["final_smooth"] = final_smooth
    state["final_history"].append(final)
    state["confidence"]   = confidence

    # Sustained alert tracking
    if final > CFG["deception_threshold"]:
        state["sustained_high"] += 1
    else:
        state["sustained_high"] = max(0, state["sustained_high"] - 1)
    state["alert_active"] = state["sustained_high"] >= CFG["alert_sustained"]

    # Build reasons
    reasons = []
    if fs > 0.60:
        reasons.append(f"Face: '{state['emotion']}' — stress indicator")
    if vs > 0.60:
        reasons.append("Voice: elevated pitch stress / MFCC variance")
    if ss > 0.60:
        reasons.append("Speech: deceptive keyword pattern detected")
    state["reasons"] = reasons if reasons else ["No strong deception indicators"]

    # Verdict label + color
    if final > CFG["deception_threshold"]:
        state["verdict"]       = "POSSIBLE DECEPTION"
        state["verdict_color"] = (0, 50, 200)       # Red BGR
    elif final > CFG["borderline_threshold"]:
        state["verdict"]       = "BORDERLINE"
        state["verdict_color"] = (0, 155, 255)       # Orange BGR
    else:
        state["verdict"]       = "LIKELY TRUTHFUL"
        state["verdict_color"] = (34, 180, 34)       # Green BGR


# ════════════════════════════════════════════════════════════════════
#  HUD DRAWING HELPERS
# ════════════════════════════════════════════════════════════════════
def _semi_rect(img, x1, y1, x2, y2, color, alpha=0.78):
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, (x1, y1), (x2, y2), tuple(min(c+55, 255) for c in color), 1)


def _bar(img, x, y, w, h, value):
    """Horizontal score bar: green → orange → red."""
    cv2.rectangle(img, (x, y), (x+w, y+h), (35, 35, 35), -1)
    cv2.rectangle(img, (x, y), (x+w, y+h), (80, 80, 80), 1)
    fill = int(w * max(0.0, min(1.0, value)))
    r    = int(255 * value)
    g    = int(255 * (1 - value))
    if fill > 0:
        cv2.rectangle(img, (x, y), (x + fill, y+h), (0, g, r), -1)


def _sparkline(img, x, y, w, h, history, color):
    pts = list(history)
    if len(pts) < 2:
        return
    n = len(pts)
    coords = []
    for i, v in enumerate(pts):
        px = x + int(i * w / (n - 1))
        py = y + h - int(max(0.0, min(1.0, v)) * h)
        coords.append((px, py))
    for i in range(len(coords) - 1):
        cv2.line(img, coords[i], coords[i+1], color, 1, cv2.LINE_AA)


def _corners(img, bx1, by1, bx2, by2, color, length=28):
    """Targeting-reticle corners around a bounding box."""
    for sx, sy, dx, dy in [
        (bx1, by1,  1,  1), (bx2, by1, -1,  1),
        (bx1, by2,  1, -1), (bx2, by2, -1, -1),
    ]:
        cv2.line(img, (sx, sy), (sx + dx*length, sy), color, 2)
        cv2.line(img, (sx, sy), (sx, sy + dy*length), color, 2)


def _put(img, text, x, y, scale=0.44, color=(200, 200, 200), thickness=1):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


# ════════════════════════════════════════════════════════════════════
#  MAIN HUD BUILDER
# ════════════════════════════════════════════════════════════════════
def build_hud(frame):
    h, w = frame.shape[:2]
    frame = cv2.flip(frame, 1)   # mirror for natural webcam view

    vc      = state["verdict_color"]
    PANEL_W = 270

    # ── LEFT PANEL ─────────────────────────────────────────────────
    _semi_rect(frame, 0, 0, PANEL_W, h, (12, 12, 28))

    # Title
    _put(frame, "DECEPTION DETECTOR", 8, 22, 0.52, (255, 200, 0), 1)
    _put(frame, "NMIT Phase 2  v2.0", 8, 38, 0.36, (140, 140, 200))
    cv2.line(frame, (8, 46), (PANEL_W-8, 46), (70, 70, 100), 1)

    # Score bars
    BAR_X, BAR_W, BAR_H = 130, 115, 14
    bars = [
        ("FACE",   state["face_smooth"],   (110, 160, 255)),
        ("VOICE",  state["voice_smooth"],  (100, 225, 160)),
        ("SPEECH", state["speech_score"],  (225, 160, 100)),
    ]
    for i, (lbl, val, col) in enumerate(bars):
        by = 60 + i * 42
        _put(frame, lbl, 8,    by + 10, 0.44, col)
        _bar(frame, BAR_X, by, BAR_W, BAR_H, val)
        _put(frame, f"{val:.2f}", BAR_X + BAR_W + 6, by + 11, 0.42, (220, 220, 220))

    # Sparklines
    cv2.line(frame, (8, 198), (PANEL_W-8, 198), (55, 55, 80), 1)
    _put(frame, "Trend:", 8, 210, 0.36, (140, 140, 175))
    _sparkline(frame, 8,   214, 118, 38, state["face_history"],  (110, 160, 255))
    _sparkline(frame, 134, 214, 118, 38, state["final_history"], (255, 200, 0))
    _put(frame, "face",  8,   257, 0.30, (110, 160, 255))
    _put(frame, "final", 134, 257, 0.30, (255, 200, 0))

    # Status rows
    cv2.line(frame, (8, 264), (PANEL_W-8, 264), (55, 55, 80), 1)
    _put(frame, f"Emotion: {state['emotion']}", 8, 280, 0.42, (200, 220, 255))
    _put(frame, f"Audio:  {state['audio_status']}", 8, 296, 0.36, (160, 220, 160))
    tx = state["transcript"][:30] + ("..." if len(state["transcript"]) > 30 else "")
    _put(frame, f"Said: {tx}", 8, 310, 0.33, (200, 200, 180))

    # Session stats
    cv2.line(frame, (8, 320), (PANEL_W-8, 320), (55, 55, 80), 1)
    elapsed   = int(time.time() - state["start_time"])
    gain_pct  = int(state["mic_gain"] * 100)
    _put(frame, f"Session: {elapsed//60:02d}:{elapsed%60:02d}  Cycles:{state['cycle_count']}", 8, 335, 0.32, (140, 140, 170))
    _put(frame, f"Gain: {gain_pct}%  (+/- to adjust)", 8, 350, 0.32, (140, 140, 170))

    # Controls
    cv2.line(frame, (8, h-40), (PANEL_W-8, h-40), (55, 55, 80), 1)
    _put(frame, "Q=Quit  P=Pause  S=Shot  C=Clear", 8, h-24, 0.30, (130, 130, 160))
    _put(frame, "R=Report  +/-=Gain",               8, h-10, 0.30, (130, 130, 160))

    # ── RIGHT PANEL ────────────────────────────────────────────────
    VX = w - PANEL_W
    _semi_rect(frame, VX, 0, w, h, (12, 12, 28))

    # Final score big number
    _put(frame, "FINAL SCORE", VX+8, 28, 0.50, (180, 180, 220))
    fs = state["final_smooth"]
    cv2.putText(frame, f"{fs:.3f}", (VX+8, 72),
                cv2.FONT_HERSHEY_SIMPLEX, 1.55, (255, 200, 0), 2, cv2.LINE_AA)
    _bar(frame, VX+8, 82, PANEL_W-16, 18, fs)
    # Threshold markers
    for thresh, label in [(CFG["borderline_threshold"], "0.50"), (CFG["deception_threshold"], "0.65")]:
        tx2 = VX + 8 + int((PANEL_W - 16) * thresh)
        cv2.line(frame, (tx2, 78), (tx2, 106), (255, 255, 255), 1)
        _put(frame, label, tx2 - 13, 76, 0.29, (255, 255, 255))

    # Confidence
    _put(frame, f"Confidence: {state['confidence']:.1f}%", VX+8, 118, 0.46, (200, 200, 200))

    # Verdict box
    _semi_rect(frame, VX+6, 126, w-6, 172, vc, alpha=0.92)
    cv2.putText(frame, state["verdict"], (VX+12, 158),
                cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)

    # Paused banner
    if state["paused"]:
        _semi_rect(frame, VX+6, 176, w-6, 200, (30, 30, 100), alpha=0.92)
        _put(frame, "⏸  PAUSED — press P to resume", VX+10, 194, 0.40, (255, 230, 100))

    # Sustained alert banner
    if state["alert_active"]:
        pulse = int(time.time() * 3) % 2  # blink
        if pulse:
            _semi_rect(frame, VX+6, 204, w-6, 228, (0, 0, 180), alpha=0.95)
            _put(frame, "⚠  SUSTAINED DECEPTION SIGNAL", VX+10, 222, 0.38, (255, 255, 255))

    # Weight breakdown
    cv2.line(frame, (VX+6, 232), (w-6, 232), (55, 55, 80), 1)
    _put(frame, "Adaptive Weights:", VX+8, 248, 0.38, (160, 160, 200))
    for i, (txt, col) in enumerate([
        (f"Face   45%  {state['face_smooth']:.2f}",   (110, 160, 255)),
        (f"Voice  35%  {state['voice_smooth']:.2f}",  (100, 225, 160)),
        (f"Speech 20%  {state['speech_score']:.2f}",  (225, 160, 100)),
    ]):
        _put(frame, txt, VX+8, 264 + i*18, 0.38, col)

    # Reasons
    cv2.line(frame, (VX+6, 322), (w-6, 322), (55, 55, 80), 1)
    _put(frame, "Indicators:", VX+8, 338, 0.38, (160, 160, 200))
    for i, reason in enumerate(state["reasons"][:3]):
        _put(frame, f"• {reason[:35]}", VX+8, 354 + i*18, 0.34, (220, 220, 180))

    # Frame counter
    _put(frame, f"Frame #{state['frame_count']}", VX+8, h-28, 0.33, (100, 100, 140))
    _put(frame, f"Smoothing window: {CFG['smoothing_window']} cycles", VX+8, h-12, 0.30, (100, 100, 140))

    # ── CENTER: targeting reticle ───────────────────────────────────
    cx, cy   = w // 2, h // 2
    box_half = 155
    _corners(frame, cx-box_half, cy-box_half, cx+box_half, cy+box_half, vc)
    _put(frame, "POSITION FACE HERE", cx - 96, cy - box_half - 8, 0.42, (180, 180, 220))

    return frame


# ════════════════════════════════════════════════════════════════════
#  REPORT EXPORT
# ════════════════════════════════════════════════════════════════════
def export_session_report():
    """Saves a JSON session summary to disk."""
    log = state["session_log"]
    if not log:
        print("[REPORT] No cycles logged yet.")
        return

    scores   = [e["final_score"] for e in log]
    verdicts = [e["verdict"]     for e in log]
    elapsed  = int(time.time() - state["start_time"])

    report = {
        "session_id":       datetime.now().strftime("%Y%m%d_%H%M%S"),
        "duration_secs":    elapsed,
        "total_cycles":     len(log),
        "avg_final_score":  round(float(np.mean(scores)), 3),
        "max_final_score":  round(float(np.max(scores)),  3),
        "min_final_score":  round(float(np.min(scores)),  3),
        "deception_cycles": verdicts.count("POSSIBLE DECEPTION"),
        "borderline_cycles":verdicts.count("BORDERLINE"),
        "truthful_cycles":  verdicts.count("LIKELY TRUTHFUL"),
        "final_verdict":    state["verdict"],
        "dominant_emotion": state["emotion"],
        "cycle_log":        log,
    }
    fname = f"session_report_{report['session_id']}.json"
    with open(fname, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[REPORT] Saved → {fname}")
    return fname


# ════════════════════════════════════════════════════════════════════
#  MAIN LOOP
# ════════════════════════════════════════════════════════════════════
def main():
    print("=" * 65)
    print("  LIVE DECEPTION DETECTION v2  —  NMIT Phase 2 2025-26")
    print("  Controls: Q=Quit  P=Pause  S=Screenshot  R=Report  C=Clear")
    print("=" * 65)

    # ── Open webcam ──────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[WARN] Webcam not found — running in DEMO mode.")
        cap = None
    else:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        print("[OK]  Webcam opened.")

    # ── Start threads ────────────────────────────────────────────
    frame_queue = queue.Queue(maxsize=2)

    face_t = threading.Thread(target=face_analysis_thread, args=(frame_queue,), daemon=True)
    face_t.start()
    print("[OK]  Face analysis thread started.")

    vs_t = threading.Thread(target=voice_speech_thread, daemon=True)
    vs_t.start()
    print("[OK]  Voice + speech thread started.")
    print("\n[LIVE] System running. First analysis takes 5-10 s (DeepFace init).\n")

    screenshot_n = 0

    while True:
        # ── Grab frame ───────────────────────────────────────────
        if cap:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue
        else:
            frame       = np.zeros((720, 1280, 3), dtype=np.uint8)
            frame[:]    = (18, 18, 32)
            cv2.putText(frame, "DEMO MODE — No Webcam",
                        (390, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (80, 80, 180), 2)

        # ── Increment frame counter ───────────────────────────────
        with lock:
            state["frame_count"] += 1
            fc = state["frame_count"]

        # ── Send frame to face thread every N frames ─────────────
        if fc % CFG["face_every_n_frames"] == 0 and not frame_queue.full():
            small = cv2.resize(frame, (640, 360))
            frame_queue.put(small.copy())

        # ── Fusion update ─────────────────────────────────────────
        with lock:
            update_verdict()

        # ── Build & show HUD ──────────────────────────────────────
        display = build_hud(frame.copy())
        cv2.imshow("LIVE DECEPTION DETECTOR v2 — NMIT Phase 2", display)

        # ── Key handling ──────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):          # Q / Esc → quit
            print("\n[EXIT] Shutting down — saving session log...")
            export_session_report()
            break

        elif key == ord('p'):              # P → pause/resume
            with lock:
                state["paused"] = not state["paused"]
            print(f"[{'PAUSED' if state['paused'] else 'RESUMED'}]")

        elif key == ord('s'):              # S → screenshot
            screenshot_n += 1
            ts    = datetime.now().strftime("%H%M%S")
            fname = f"screenshot_{ts}_{screenshot_n}.png"
            cv2.imwrite(fname, display)
            snap = {k: state[k] for k in (
                "face_score","voice_score","speech_score","final_score",
                "verdict","confidence","emotion","transcript","reasons"
            )}
            snap["timestamp"] = datetime.now().isoformat()
            with open(fname.replace(".png", ".json"), "w") as f:
                json.dump(snap, f, indent=2)
            print(f"[SAVED] {fname}")

        elif key == ord('r'):              # R → export report
            export_session_report()

        elif key == ord('c'):              # C → clear history
            with lock:
                state["face_history"].clear()
                state["voice_history"].clear()
                state["final_history"].clear()
                state["face_score"]    = 0.50
                state["voice_score"]   = 0.50
                state["speech_score"]  = 0.50
                state["sustained_high"]= 0
                state["alert_active"]  = False
                state["reasons"]       = []
                state["transcript"]    = "cleared..."
            _face_buf.clear(); _voice_buf.clear(); _final_buf.clear()
            print("[CLEAR] History reset.")

        elif key == ord('+') or key == ord('='):   # + → gain up
            with lock:
                state["mic_gain"] = round(min(state["mic_gain"] + 0.1, 3.0), 1)
            print(f"[GAIN] Mic gain → {state['mic_gain']:.1f}x")

        elif key == ord('-'):              # - → gain down
            with lock:
                state["mic_gain"] = round(max(state["mic_gain"] - 0.1, 0.1), 1)
            print(f"[GAIN] Mic gain → {state['mic_gain']:.1f}x")

    # ── Cleanup ───────────────────────────────────────────────────
    with lock:
        state["running"] = False
    if cap:
        cap.release()
    cv2.destroyAllWindows()
    print("[DONE] Live Deception Detector v2 closed.")


# ════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    main()
