"""
Gesture-to-phrase demo: when a trained hand shape is held steady, the frame shows a phrase for it.

IMPORTANT: this is a CUSTOM vocabulary. The models were trained on 24 letter shapes (A to Y, no J or Z),
and each phrase below is simply assigned to one of those shapes. It is NOT the real sign for that word
in any sign language. Edit PHRASES to change the vocabulary.

Two modes (press M to switch):
  STRICT  : EfficientNet confidence >= 80% AND the hand-keypoint model gives the same letter.
  RELAXED : EfficientNet confidence >= 60% only (easier, but more wrong results).

Keys:  M = switch STRICT/RELAXED | V = voice on/off (needs: pip install pyttsx3) | ESC = quit

Run from the project root, with the yolov8_env environment active:
    python sign_to_phrase.py
"""
import os
import sys
import threading
import time
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from sign_model import SignRecognizer  # noqa: E402

# letter shape -> phrase shown on screen. Choose shapes that look clearly different from each other.
# (A, S, E, M, N and T are all closed-fist variants and are easy to confuse, so avoid mapping several of them.)
PHRASES = {
    "B": "Hello",      # flat open hand
    "V": "Hi",         # two fingers up
    "O": "OK",         # circle
    "X": "Not OK",     # crossed / bent finger
}

STRICT_CONF = 0.80
RELAXED_CONF = 0.60
HOLD_SECONDS = 0.8       # how long the same shape must be held
SHOW_SECONDS = 3.0       # how long a phrase stays on screen
CAM_INDEX = 0

rec = SignRecognizer(ROOT / "outputs")
cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
if not cap.isOpened():
    sys.exit("Could not open the webcam (close Teams/Zoom/browser tabs using it, or set CAM_INDEX = 1)")


def speak(message):
    def run():
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.say(message)
            engine.runAndWait()
        except Exception as e:
            print("Speech not available:", e)
    threading.Thread(target=run, daemon=True).start()


strict, voice = True, True
candidate, since, locked = None, 0.0, None
message, message_time = "", 0.0
shown = ("-", 0.0, None, False)
frame_i = 0

print("Show a shape for the phrases:", {k: v for k, v in PHRASES.items()})
print("Hold a shape for about a second. M switches mode, V toggles voice, ESC quits.")
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_i += 1
        now = time.time()

        if frame_i % 2 == 0:
            res = rec.predict(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            letter, conf = res["top5"][0]
            kp = res["keypoint"]
            confident = (conf >= STRICT_CONF and kp == letter) if strict else (conf >= RELAXED_CONF)
            shown = (letter, conf, kp, confident)

            if confident and letter in PHRASES and letter != locked:
                if letter != candidate:
                    candidate, since = letter, now
                elif now - since >= HOLD_SECONDS:
                    message, message_time = PHRASES[letter], now
                    locked, candidate = letter, None
                    print("Shape", letter, "->", message)
                    if voice:
                        speak(message)
            elif confident and letter == locked:
                candidate = None
            else:
                candidate, locked = None, None

        # ---- display (small readout shows the underlying trained shape, for transparency)
        view = frame.copy()
        letter, conf, kp, confident = shown
        color = (0, 255, 0) if confident else (0, 165, 255)
        cv2.putText(view, f"shape {letter} {conf:.0%}   keypoints: {kp or 'none'}   mode: {'STRICT' if strict else 'RELAXED'}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        if candidate:
            frac = min(1.0, (now - since) / HOLD_SECONDS)
            cv2.rectangle(view, (10, 34), (210, 48), (255, 255, 255), 1)
            cv2.rectangle(view, (10, 34), (10 + int(200 * frac), 48), (0, 255, 0), -1)
        cv2.rectangle(view, (0, 390), (640, 480), (30, 30, 30), -1)
        if message and now - message_time < SHOW_SECONDS:
            cv2.putText(view, message, (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 0), 4)
        else:
            cv2.putText(view, "Show a trained shape: " + ", ".join(PHRASES.values()), (10, 440),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(view, "M mode | V voice " + ("on" if voice else "off") + " | ESC quit", (10, 472),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        cv2.imshow("gesture to phrase", view)

        k = cv2.waitKey(1) & 0xFF
        if k == 27:
            break
        elif k in (ord("m"), ord("M")):
            strict = not strict
            candidate, locked = None, None
        elif k in (ord("v"), ord("V")):
            voice = not voice
except KeyboardInterrupt:
    pass
finally:
    cap.release()
    cv2.destroyAllWindows()
    for lm in getattr(rec, "lm", {}).values():
        try:
            lm.close()
        except Exception:
            pass
    sys.stdout.flush()
    os._exit(0)
