"""Pure-NumPy forward pass of the final FERCNN (no PyTorch needed)."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def conv3x3(x, w, b):
    """x: (C,H,W); w: (O,C,3,3); b: (O,) ; padding 1, stride 1."""
    C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    win = sliding_window_view(xp, (3, 3), axis=(1, 2))          # (C,H,W,3,3)
    cols = win.transpose(1, 2, 0, 3, 4).reshape(H * W, C * 9)   # (H*W, C*9)
    out = cols @ w.reshape(w.shape[0], -1).T + b                # (H*W, O)
    return out.T.reshape(w.shape[0], H, W)


def maxpool2(x):
    C, H, W = x.shape
    return x.reshape(C, H // 2, 2, W // 2, 2).max(axis=(2, 4))


class NumpyFERCNN:
    def __init__(self, npz_path):
        p = np.load(npz_path)
        self.p = {k: p[k].astype(np.float32) for k in p.files}

    def logits(self, img):
        """img: float32 array (48,48), already normalised. Returns 7 logits."""
        p = self.p
        x = img[None, :, :]
        for k in ("features.0", "features.3", "features.6"):
            x = maxpool2(np.maximum(conv3x3(x, p[k + ".weight"], p[k + ".bias"]), 0))
        x = x.reshape(-1)
        x = np.maximum(p["classifier.2.weight"] @ x + p["classifier.2.bias"], 0)
        return p["classifier.5.weight"] @ x + p["classifier.5.bias"]

    def probs(self, img):
        z = self.logits(img); z = z - z.max(); e = np.exp(z)
        return e / e.sum()
