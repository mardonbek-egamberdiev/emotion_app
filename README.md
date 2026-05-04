# Real-Time Emotion Detection (Sad / Neutral / Happy)

A Python desktop app that uses your webcam to detect your face and emotion in
real time, then reacts:

| Emotion  | Reaction                                     |
|----------|----------------------------------------------|
| Sad      | Shows a random Uzbek joke (latifa)           |
| Neutral  | Shows a random book recommendation           |
| Happy    | Plays a random `.mp3` from the `music/` folder |

## 1. Install dependencies

```bash
pip install opencv-python deepface pygame numpy tf-keras
```

> On the first run, `DeepFace` downloads a small pre-trained emotion model
> (~5 MB) automatically.

## 2. Add some music

Place one or more `.mp3` files inside the `music/` folder next to
`emotion_app.py`. Without music the "Happy" reaction will simply show a
message instead of playing a song.

## 3. Run

```bash
python emotion_app.py
```

Press **`q`** in the video window to quit.

## Notes

- Detection uses OpenCV's Haar cascade for the face and DeepFace's CNN for
  the emotion. DeepFace's 7 raw emotions are mapped into 3 buckets:
  `happy/surprise -> Happy`, `sad/angry/fear/disgust -> Sad`, otherwise
  `Neutral`.
- A 6-second cooldown prevents rapid switching between jokes/books/songs.
- The same joke / book / song is never picked twice in a row.
- The confidence score from the model is shown next to the bounding box.
