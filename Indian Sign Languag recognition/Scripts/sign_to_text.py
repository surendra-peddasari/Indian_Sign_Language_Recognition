"""
Sign-to-text demo: hold a hand sign steady for about a second and its letter is added to a text line.

Two modes (press M to switch):
  STRICT  : EfficientNet confidence >= 80% AND the hand-keypoint model gives the same letter.
  RELAXED : EfficientNet confidence >= 60% only (easier to type, but more wrong letters).

Letters are English letters (A to Y, no J or Z), not Indian-language words.

Keys:  SPACE = add a space | BACKSPACE = delete last letter | C = clear | S = speak the text
       M = switch STRICT/RELAXED | ESC = quit
Optional speech:  pip install pyttsx3

Run from the project root, with the yolov8_env environment active:
    python sign_to_text.py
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
from sign_model import SignRecognizer  # noqa: E402  (written in Step 10 of the notebook)

STRICT_CONF = 0.80       # EfficientNet confidence needed in STRICT mode
RELAXED_CONF = 0.60      # EfficientNet confidence needed in RELAXED mode
HOLD_SECONDS = 1.0       # how long the same letter must be held
CAM_INDEX = 0            # if the camera does not open, try 1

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
        except Exception as e:                       # speech is optional
            print("Speech not available:", e)
    threading.Thread(target=run, daemon=True).start()


text = ""
strict = True
candidate, since, locked = None, 0.0, None           # letter being held, when it started, letter just added
shown = ("-", 0.0, None, False, "")                  # letter, confidence, keypoint letter, accepted?, top-3 text
frame_i = 0

print("Hold a sign for about 1 second to add its letter. M switches mode. ESC quits.")
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_i += 1
        now = time.time()

        if frame_i % 2 == 0:                         # run the models on every second frame
            res = rec.predict(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            top = res["top5"]
            letter, conf = top[0]
            kp = res["keypoint"]
            if strict:
                confident = conf >= STRICT_CONF and kp == letter
            else:
                confident = conf >= RELAXED_CONF
            shown = (letter, conf, kp, confident, "  ".join(f"{l} {p:.0%}" for l, p in top[:3]))

            if confident and letter != locked:
                if letter != candidate:
                    candidate, since = letter, now
                elif now - since >= HOLD_SECONDS:
                    text += letter
                    locked, candidate = letter, None
                    print("Added", letter, "->", text)
            elif confident:                          # still holding the letter that was just added
                candidate = None
            else:                                    # hand moved away, or the models are unsure
                candidate, locked = None, None

        # ---- display (the frame is not mirrored, so signs look the way the models saw them)
        view = frame.copy()
        letter, conf, kp, confident, top3 = shown
        color = (0, 255, 0) if confident else (0, 165, 255)
        cv2.putText(view, f"{letter}  {conf:.0%}   keypoints: {kp or 'none'}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(view, f"top 3: {top3}", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(view, "mode: " + ("STRICT (80% + keypoints agree)" if strict else "RELAXED (60%)"), (10, 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        if candidate:
            frac = min(1.0, (now - since) / HOLD_SECONDS)
            cv2.rectangle(view, (10, 82), (210, 98), (255, 255, 255), 1)
            cv2.rectangle(view, (10, 82), (10 + int(200 * frac), 98), (0, 255, 0), -1)
        cv2.rectangle(view, (0, 420), (640, 480), (30, 30, 30), -1)
        cv2.putText(view, "Text: " + (text[-40:] or "(empty)"), (10, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(view, "SPACE space | BKSP delete | C clear | S speak | M mode | ESC quit", (10, 472),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        cv2.imshow("sign to text", view)

        k = cv2.waitKey(1) & 0xFF
        if k == 27:
            break
        elif k == 32:
            text += " "
            locked = None
        elif k == 8:
            text = text[:-1]
        elif k in (ord("c"), ord("C")):
            text = ""
        elif k in (ord("s"), ord("S")):
            speak(text.strip() or "nothing to say")
        elif k in (ord("m"), ord("M")):
            strict = not strict
            candidate, locked = None, None
except KeyboardInterrupt:
    pass
finally:
    cap.release()
    cv2.destroyAllWindows()
    for lm in getattr(rec, "lm", {}).values():       # close MediaPipe cleanly (avoids the shutdown traceback)
        try:
            lm.close()
        except Exception:
            pass
    print("Final text:", text)
    sys.stdout.flush()
    os._exit(0)
