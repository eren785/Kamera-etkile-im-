"""
Gercek trafik verisine gecmeden once, tum egitim hattinin (forward+backward+
optimizasyon) doğru çalıştığını kanıtlamak icin sentetik bir "sayma" veri seti.
Her goruntude rastgele sayida (0-10) dolu daire ("arac") var; etiket = daire sayisi.
"""
import numpy as np


def make_image(size, n_circles, rng):
    img = np.zeros((size, size), dtype=np.float64)
    r = max(2, size // 12)
    placed = []
    attempts = 0
    while len(placed) < n_circles and attempts < n_circles * 20:
        attempts += 1
        cx = rng.integers(r, size - r)
        cy = rng.integers(r, size - r)
        too_close = any((cx - px) ** 2 + (cy - py) ** 2 < (2.2 * r) ** 2 for px, py in placed)
        if too_close:
            continue
        yy, xx = np.ogrid[:size, :size]
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
        img[mask] = 1.0
        placed.append((cx, cy))
    return img, len(placed)


def make_dataset(n_samples, size=32, max_count=10, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, 1, size, size), dtype=np.float64)
    y = np.zeros((n_samples,), dtype=np.float64)
    for i in range(n_samples):
        n = rng.integers(0, max_count + 1)
        img, actual_n = make_image(size, n, rng)
        X[i, 0] = img
        y[i] = actual_n
    return X, y


if __name__ == "__main__":
    X, y = make_dataset(5, size=32)
    print("X shape:", X.shape, "y:", y)
