"""
Sifirdan (NumPy ile) sinir agi katmanlari.
Her katman forward(x) ve backward(grad_out) metotlarina sahiptir.
backward, bir onceki katmana aktarilacak grad_input'u dondurur ve
kendi parametre gradyanlarini (varsa) self.grads icine yazar.
"""
import numpy as np


class Layer:
    def __init__(self):
        self.params = {}
        self.grads = {}
        self._cache = None

    def forward(self, x):
        raise NotImplementedError

    def backward(self, grad_out):
        raise NotImplementedError


class Dense(Layer):
    """Tam bagli (fully connected) katman: y = x @ W + b"""

    def __init__(self, in_features, out_features):
        super().__init__()
        # He baslatma: ReLU ile iyi calisir
        limit = np.sqrt(2.0 / in_features)
        self.params["W"] = np.random.randn(in_features, out_features).astype(np.float64) * limit
        self.params["b"] = np.zeros(out_features, dtype=np.float64)

    def forward(self, x):
        # x: (N, in_features)
        self._cache = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad_out):
        x = self._cache
        self.grads["W"] = x.T @ grad_out
        self.grads["b"] = grad_out.sum(axis=0)
        grad_in = grad_out @ self.params["W"].T
        return grad_in


class ReLU(Layer):
    def forward(self, x):
        self._cache = x
        return np.maximum(0, x)

    def backward(self, grad_out):
        x = self._cache
        return grad_out * (x > 0)


class Sigmoid(Layer):
    def forward(self, x):
        out = 1.0 / (1.0 + np.exp(-x))
        self._cache = out
        return out

    def backward(self, grad_out):
        out = self._cache
        return grad_out * out * (1 - out)


class Flatten(Layer):
    def forward(self, x):
        self._cache = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, grad_out):
        shape = self._cache
        return grad_out.reshape(shape)


def _im2col(x, kh, kw, stride):
    """
    x: (N, C, H, W) -> cols: (N, out_h, out_w, C*kh*kw)
    im2col: her konvolusyon penceresini duz bir vektore cevirir,
    boylece konvolusyonu tek bir matris carpimina indirgeriz (hizli).
    """
    N, C, H, W = x.shape
    out_h = (H - kh) // stride + 1
    out_w = (W - kw) // stride + 1
    cols = np.zeros((N, out_h, out_w, C, kh, kw), dtype=x.dtype)
    for i in range(out_h):
        for j in range(out_w):
            hs, ws = i * stride, j * stride
            cols[:, i, j, :, :, :] = x[:, :, hs:hs + kh, ws:ws + kw]
    return cols.reshape(N, out_h, out_w, C * kh * kw), out_h, out_w


class Conv2D(Layer):
    """2D konvolusyon katmani. x: (N, C_in, H, W) -> y: (N, C_out, out_h, out_w)"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.k = kernel_size
        self.stride = stride
        fan_in = in_channels * kernel_size * kernel_size
        limit = np.sqrt(2.0 / fan_in)
        self.params["W"] = np.random.randn(out_channels, in_channels, kernel_size, kernel_size).astype(np.float64) * limit
        self.params["b"] = np.zeros(out_channels, dtype=np.float64)

    def forward(self, x):
        N, C, H, W = x.shape
        k, s = self.k, self.stride
        cols, out_h, out_w = _im2col(x, k, k, s)  # (N, oh, ow, C*k*k)
        W_flat = self.params["W"].reshape(self.out_channels, -1)  # (C_out, C*k*k)
        # (N, oh, ow, C*k*k) @ (C*k*k, C_out) -> (N, oh, ow, C_out)
        out = cols @ W_flat.T + self.params["b"]
        out = out.transpose(0, 3, 1, 2)  # (N, C_out, oh, ow)
        self._cache = (x.shape, cols)
        return out

    def backward(self, grad_out):
        (N, C, H, W), cols = self._cache
        k, s = self.k, self.stride
        out_h, out_w = grad_out.shape[2], grad_out.shape[3]

        grad_out_flat = grad_out.transpose(0, 2, 3, 1).reshape(-1, self.out_channels)  # (N*oh*ow, C_out)
        cols_flat = cols.reshape(-1, C * k * k)  # (N*oh*ow, C*k*k)

        # Parametre gradyanlari
        self.grads["W"] = (grad_out_flat.T @ cols_flat).reshape(self.params["W"].shape)
        self.grads["b"] = grad_out_flat.sum(axis=0)

        # Girdiye gore gradyan (col2im: ters islem, pencereleri toplayarak geri yay)
        W_flat = self.params["W"].reshape(self.out_channels, -1)  # (C_out, C*k*k)
        grad_cols_flat = grad_out_flat @ W_flat  # (N*oh*ow, C*k*k)
        grad_cols = grad_cols_flat.reshape(N, out_h, out_w, C, k, k)

        grad_x = np.zeros((N, C, H, W), dtype=grad_out.dtype)
        for i in range(out_h):
            for j in range(out_w):
                hs, ws = i * s, j * s
                grad_x[:, :, hs:hs + k, ws:ws + k] += grad_cols[:, i, j, :, :, :]
        return grad_x


class MaxPool2D(Layer):
    def __init__(self, size=2, stride=2):
        super().__init__()
        self.size = size
        self.stride = stride

    def forward(self, x):
        N, C, H, W = x.shape
        s, p = self.stride, self.size
        out_h, out_w = (H - p) // s + 1, (W - p) // s + 1
        out = np.zeros((N, C, out_h, out_w), dtype=x.dtype)
        mask = np.zeros_like(x, dtype=bool)
        for i in range(out_h):
            for j in range(out_w):
                hs, ws = i * s, j * s
                window = x[:, :, hs:hs + p, ws:ws + p]
                m = window.reshape(N, C, -1)
                out[:, :, i, j] = m.max(axis=2)
                idx = m.argmax(axis=2)
                local_mask = np.zeros_like(m, dtype=bool)
                np.put_along_axis(local_mask, idx[:, :, None], True, axis=2)
                mask[:, :, hs:hs + p, ws:ws + p] |= local_mask.reshape(N, C, p, p)
        self._cache = (x.shape, mask)
        return out

    def backward(self, grad_out):
        x_shape, mask = self._cache
        N, C, H, W = x_shape
        s, p = self.stride, self.size
        out_h, out_w = grad_out.shape[2], grad_out.shape[3]
        grad_x = np.zeros(x_shape, dtype=grad_out.dtype)
        for i in range(out_h):
            for j in range(out_w):
                hs, ws = i * s, j * s
                window_mask = mask[:, :, hs:hs + p, ws:ws + p]
                grad_x[:, :, hs:hs + p, ws:ws + p] += window_mask * grad_out[:, :, i:i + 1, j:j + 1]
        return grad_x
