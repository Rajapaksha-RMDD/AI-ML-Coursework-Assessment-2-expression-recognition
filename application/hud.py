"""On-screen display (HUD) helpers for the webcam window. Drawing only, no model code."""
import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA

# BGR colours per expression
COLOURS = {"angry": (60, 60, 235), "disgust": (60, 160, 60), "fear": (190, 80, 170),
           "happy": (70, 200, 90), "neutral": (190, 190, 190), "sad": (230, 140, 50),
           "surprise": (40, 190, 250)}
PANEL_BG = (28, 28, 30)
TEXT = (240, 240, 240)
MUTED = (150, 150, 155)


def _blend_rect(img, x1, y1, x2, y2, colour, alpha):
    x1, y1 = max(x1, 0), max(y1, 0); x2, y2 = min(x2, img.shape[1]), min(y2, img.shape[0])
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    img[y1:y2, x1:x2] = cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, colour), alpha, 0)


def _brackets(img, x, y, w, h, colour, t=3):
    """Corner brackets instead of a full rectangle."""
    L = max(14, min(w, h) // 5)
    for (cx, cy, dx, dy) in [(x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)]:
        cv2.line(img, (cx, cy), (cx + dx * L, cy), colour, t, AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * L), colour, t, AA)


def draw_face(img, box, label, conf, primary=True):
    x, y, w, h = box
    if not primary:                                   # extra faces: thin grey brackets only
        _brackets(img, x, y, w, h, (140, 140, 140), 1)
        return
    colour = COLOURS.get(label, (255, 255, 255))
    _brackets(img, x, y, w, h, colour)
    text = f"{label.upper()}  {conf * 100:.0f}%"
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.6, 2)
    px1, py2 = x, y - 8
    py1 = py2 - th - 14
    if py1 < 0:                                       # face at the top edge: put the label inside
        py1, py2 = y + 8, y + 8 + th + 14
    _blend_rect(img, px1, py1, px1 + tw + 20, py2, colour, 0.9)
    cv2.putText(img, text, (px1 + 10, py2 - 8), FONT, 0.6, (20, 20, 20), 2, AA)


def draw_panel(img, classes, probs, fps, smooth):
    """Right-hand translucent panel: title, 7 sorted probability bars, FPS."""
    H, W = img.shape[:2]
    pw = 230
    x0 = W - pw
    _blend_rect(img, x0, 0, W, H, PANEL_BG, 0.72)
    cv2.putText(img, "EXPRESSION", (x0 + 16, 34), FONT, 0.6, TEXT, 2, AA)
    cv2.putText(img, "PROBABILITIES", (x0 + 16, 56), FONT, 0.45, MUTED, 1, AA)
    cv2.line(img, (x0 + 16, 68), (W - 16, 68), (70, 70, 74), 1, AA)

    if probs is None:
        cv2.putText(img, "No face detected", (x0 + 16, 110), FONT, 0.55, MUTED, 1, AA)
    else:
        order = np.argsort(probs)[::-1]
        y = 98
        for rank, i in enumerate(order):
            c = classes[i]; p = float(probs[i])
            bold = rank == 0
            cv2.putText(img, c.capitalize(), (x0 + 16, y), FONT, 0.5, TEXT if bold else MUTED, 2 if bold else 1, AA)
            cv2.putText(img, f"{p * 100:.0f}%", (W - 56, y), FONT, 0.5, TEXT if bold else MUTED, 1, AA)
            bx1, bx2, by = x0 + 16, W - 16, y + 8
            cv2.rectangle(img, (bx1, by), (bx2, by + 7), (60, 60, 64), -1)
            cv2.rectangle(img, (bx1, by), (bx1 + int((bx2 - bx1) * p), by + 7),
                          COLOURS.get(c, (255, 255, 255)) if bold else (130, 130, 135), -1)
            y += 46

    cv2.putText(img, f"{fps:.0f} FPS  |  smoothing {smooth}", (x0 + 16, H - 66), FONT, 0.42, MUTED, 1, AA)
    cv2.putText(img, "q quit   s screenshot", (x0 + 16, H - 48), FONT, 0.42, MUTED, 1, AA)
    cv2.putText(img, "Visible expression only,", (x0 + 16, H - 30), FONT, 0.38, MUTED, 1, AA)
    cv2.putText(img, "not emotional state", (x0 + 16, H - 14), FONT, 0.38, MUTED, 1, AA)
