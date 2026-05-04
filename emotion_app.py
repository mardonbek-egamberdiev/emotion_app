"""
Real-Time Emotion Detection Desktop App
========================================
Detects faces via webcam, classifies emotion (Sad / Neutral / Happy)
and reacts:
  - Sad     -> shows a random Uzbek joke (latifa)
  - Neutral -> shows a random book recommendation
  - Happy   -> plays a random mp3 from ./music folder

Required libraries:
    pip install opencv-python deepface pygame numpy tf-keras

Run:
    python emotion_app.py
Press 'q' to quit.
"""

import os
import cv2
import time
import random
import threading
import numpy as np

# DeepFace handles emotion recognition (uses a pre-trained CNN under the hood)
from deepface import DeepFace

# pygame is used to play mp3 files cross-platform
import pygame

# ---------------------------------------------------------------------------
# DATA: jokes (Uzbek), books, music folder
# ---------------------------------------------------------------------------

UZBEK_JOKES = [
    "Talaba: Domla, men uxlab qolmadim, ko'zimni dam oldiryapman.",
    "O'qituvchi: Nega kech qolding? Talaba: Uyqumni tugatib keldim.",
    "Do'st: Nega jim yuribsan? Javob: Internetim tugab qoldi.",
    "Ona: O'g'lim, nega ikki olding? Bola: Uchga yetmadi-da, oyijon!",
    "Shifokor: Siz juda ko'p ovqat yeyapsiz. Bemor: Yo'q, men ko'zim bilan yeyman.",
    "Mijoz: Bu osh sovuq! Oshpaz: Yozda issiq edi, shikoyat qilmagansiz.",
    "Domla: Dunyoda eng tez narsa nima? Talaba: Mening stipendiyam — keldi-ketdi.",
    "Erkak xotiniga: Sen farishtasan! Xotin: Demak, qanot yasab beraman, uchib ket.",
    "Bola: Dada, men katta bo'lsam kim bo'laman? Dada: Avval kichikligingni tugat.",
    "Sotuvchi: Bu telefon suvga chidamli. Xaridor: Mayli, choyga botirib ko'ramiz.",
    "O'qituvchi: Vaqt — oltin! Talaba: Demak, men juda boy uxlayapman.",
    "Sayohatchi: Bu shaharda nima mashhur? Mahalliy: Sizdek savol beradiganlar.",
]

BOOK_RECOMMENDATIONS = [
    "Atomic Habits - kichik odatlar orqali katta natijalar",
    "Rich Dad Poor Dad - moliyaviy savodxonlik haqida",
    "The Alchemist - orzu va hayot yo'li haqidagi roman",
    "Sapiens - insoniyat tarixiga qiziqarli nazar",
    "Deep Work - diqqatni jamlab samarali ishlash san'ati",
    "O'tkan kunlar (A. Qodiriy) - o'zbek adabiyotining durdonasi",
    "Mindset (Carol Dweck) - o'sish tafakkurini shakllantirish",
]

# Resolve music folder relative to THIS script's location, not the
# current working directory. This way it works no matter where you run it from.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MUSIC_FOLDER = os.path.join(SCRIPT_DIR, "music")

# Cooldown between reactions (seconds) — avoids rapid switching
ACTION_COOLDOWN = 6.0

# ---------------------------------------------------------------------------
# State to prevent immediate repetition
# ---------------------------------------------------------------------------
state = {
    "last_joke": None,
    "last_book": None,
    "last_song": None,
    "last_action_time": 0.0,
    "current_message": "",
    "music_playing": False,
}

# Initialize pygame mixer for mp3 playback
pygame.mixer.init()

# ---------------------------------------------------------------------------
# Helpers — pick something different from the previous one
# ---------------------------------------------------------------------------
def pick_different(items, last):
    """Return a random item that is not equal to `last` (when possible)."""
    if not items:
        return None
    if len(items) == 1:
        return items[0]
    choice = random.choice(items)
    while choice == last:
        choice = random.choice(items)
    return choice


# ---------------------------------------------------------------------------
# Reaction handlers
# ---------------------------------------------------------------------------
def show_joke():
    joke = pick_different(UZBEK_JOKES, state["last_joke"])
    state["last_joke"] = joke
    state["current_message"] = "LATIFA: " + joke
    print("[SAD] ", joke)


def show_book():
    book = pick_different(BOOK_RECOMMENDATIONS, state["last_book"])
    state["last_book"] = book
    state["current_message"] = "KITOB: " + book
    print("[NEUTRAL] ", book)


def play_music():
    """Play a random audio file from the music folder in a background thread."""
    # Use absolute path so this works no matter the current working directory
    if not os.path.isdir(MUSIC_FOLDER):
        state["current_message"] = "HAPPY :) (music/ folder not found)"
        print(f"[HAPPY] music folder missing at: {MUSIC_FOLDER}")
        print(f"        create it and add audio files, e.g.: {MUSIC_FOLDER}/song.mp3")
        return

    # Accept common audio formats supported by pygame.mixer
    AUDIO_EXTS = (".mp3", ".wav", ".ogg")
    songs = [f for f in os.listdir(MUSIC_FOLDER) if f.lower().endswith(AUDIO_EXTS)]
    if not songs:
        state["current_message"] = "HAPPY :) (no audio files in music/)"
        print(f"[HAPPY] no audio files in: {MUSIC_FOLDER}")
        print(f"        contents: {os.listdir(MUSIC_FOLDER)}")
        return

    song = pick_different(songs, state["last_song"])
    state["last_song"] = song
    path = os.path.join(MUSIC_FOLDER, song)

    def _play():
        try:
            pygame.mixer.music.stop()
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
        except Exception as e:
            print("Music error:", e)

    threading.Thread(target=_play, daemon=True).start()
    state["current_message"] = "MUSIQA: " + song
    print("[HAPPY] playing", song)


# ---------------------------------------------------------------------------
# Map DeepFace's 7 emotions to our 3 buckets
# ---------------------------------------------------------------------------
def map_emotion(raw_emotion: str) -> str:
    raw = raw_emotion.lower()
    if raw in {"happy", "surprise"}:
        return "Happy"
    if raw in {"sad", "angry", "fear", "disgust"}:
        return "Sad"
    return "Neutral"


# ---------------------------------------------------------------------------
# Trigger the appropriate reaction (respecting cooldown)
# ---------------------------------------------------------------------------
def trigger_reaction(emotion: str):
    now = time.time()
    if now - state["last_action_time"] < ACTION_COOLDOWN:
        return  # still cooling down

    state["last_action_time"] = now

    if emotion == "Sad":
        show_joke()
    elif emotion == "Neutral":
        show_book()
    elif emotion == "Happy":
        play_music()


# ---------------------------------------------------------------------------
# Face detection + emotion analysis (runs on a single frame)
# ---------------------------------------------------------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def analyze_frame(frame):
    """
    Detect faces with Haar cascade, then run DeepFace emotion analysis
    on the largest face. Returns (bbox, emotion_label, confidence) or None.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5,
                                          minSize=(80, 80))
    if len(faces) == 0:
        return None

    # Pick the largest face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face_img = frame[y:y + h, x:x + w]

    try:
        result = DeepFace.analyze(
            face_img,
            actions=["emotion"],
            enforce_detection=False,
            silent=True,
        )
        if isinstance(result, list):
            result = result[0]
        raw_emotion = result["dominant_emotion"]
        confidence = float(result["emotion"][raw_emotion])
        label = map_emotion(raw_emotion)
        return (x, y, w, h), label, confidence
    except Exception as e:
        print("DeepFace error:", e)
        return (x, y, w, h), "Neutral", 0.0


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
COLORS = {
    "Happy":   (0, 200, 0),
    "Neutral": (0, 200, 200),
    "Sad":     (0, 0, 220),
}


def draw_overlay(frame, bbox, label, confidence):
    x, y, w, h = bbox
    color = COLORS.get(label, (255, 255, 255))
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    text = f"{label} ({confidence:.1f}%)"
    cv2.putText(frame, text, (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def draw_message(frame, message):
    """Wrap and draw the current reaction message at the bottom of the frame."""
    if not message:
        return
    h, w = frame.shape[:2]
    # Simple word-wrap
    max_chars = max(30, w // 14)
    words = message.split()
    lines, line = [], ""
    for word in words:
        if len(line) + len(word) + 1 <= max_chars:
            line = (line + " " + word).strip()
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)

    pad = 10
    line_h = 26
    box_h = line_h * len(lines) + 2 * pad
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - box_h), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    for i, ln in enumerate(lines):
        cv2.putText(frame, ln, (pad, h - box_h + pad + (i + 1) * line_h - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return

    print("Press 'q' to quit.")
    last_analysis = 0.0
    analysis_interval = 1.0  # analyze ~1x per second (DeepFace is heavy)
    last_result = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)  # mirror for natural feel

        # Throttle DeepFace analysis
        now = time.time()
        if now - last_analysis >= analysis_interval:
            last_analysis = now
            result = analyze_frame(frame)
            if result is not None:
                last_result = result
                _, label, _ = result
                trigger_reaction(label)

        # Always draw the latest result (so the box doesn't flicker)
        if last_result is not None:
            draw_overlay(frame, *last_result)

        draw_message(frame, state["current_message"])
        cv2.putText(frame, "Press 'q' to quit", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Emotion Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.music.stop()


if __name__ == "__main__":
    main()
