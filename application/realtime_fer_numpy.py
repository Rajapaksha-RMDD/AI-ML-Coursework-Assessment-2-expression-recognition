

import argparse, json, time
from pathlib import Path
from collections import deque

import cv2
import numpy as np

from numpy_cnn import NumpyFERCNN
from hud import draw_face, draw_panel


def preprocess(face_gray, mean, std):
    """Gray crop -> 48x48 -> [0,1] -> normalise with the TRAINING mean/std -> array (48,48)."""
    face = cv2.resize(face_gray, (48, 48), interpolation=cv2.INTER_AREA)
    return (face.astype(np.float32) / 255.0 - mean) / std


MODEL_DIR = Path(__file__).resolve().parent.parent / "model"      


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL_DIR / "final_weights.npz"))
    ap.add_argument("--config", default=str(MODEL_DIR / "final_config.json"))
    ap.add_argument("--camera", type=int, default=0, help="webcam index (try 1 if 0 fails)")
    ap.add_argument("--smooth", type=int, default=5, help="average probabilities over N frames (1 = off)")
    ap.add_argument("--record", default="", help="optional output .mp4 to record the annotated video")
    args = ap.parse_args()

    cfg = json.load(open(args.config))
    classes, mean, std = cfg["classes"], cfg["pix_mean"], cfg["pix_std"]
    model = NumpyFERCNN(args.model)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if face_cascade.empty():
        raise RuntimeError("Could not load the Haar cascade file.")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam {args.camera}. Try --camera 1.")
    writer = None
    if args.record:
        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 20,
                                 (int(cap.get(3)), int(cap.get(4))))

    history = deque(maxlen=max(1, args.smooth))
    t_prev, fps = time.time(), 0.0
    win = "FER2013 real-time expression recognition"

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))

        avg = None
        if len(faces) == 0:
            history.clear()
        else:
            faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)   # largest face first
            for k, box in enumerate(faces):
                if k > 0:
                    draw_face(frame, box, "", 0, primary=False)
                    continue
                x, y, w, h = box
                history.append(model.probs(preprocess(gray[y:y + h, x:x + w], mean, std)))
                avg = np.mean(history, axis=0)
                idx = int(avg.argmax())
                draw_face(frame, box, classes[idx], float(avg[idx]))

        now = time.time(); fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6); t_prev = now
        draw_panel(frame, classes, avg, fps, args.smooth)

        if writer is not None:
            writer.write(frame)
        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            cv2.imwrite(f"screenshot_{int(time.time())}.png", frame)

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
