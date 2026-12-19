import numpy as np


class SGDMomentum:
    def __init__(self, layers, lr=0.01, momentum=0.9):
        self.layers = layers
        self.lr = lr
        self.momentum = momentum
        self.velocity = {}
        for idx, layer in enumerate(layers):
            for name in layer.params:
                self.velocity[(idx, name)] = np.zeros_like(layer.params[name])

    def step(self):
        for idx, layer in enumerate(self.layers):
            for name in layer.params:
                g = layer.grads.get(name)
                if g is None:
                    continue
                v = self.velocity[(idx, name)]
                v[:] = self.momentum * v - self.lr * g
                layer.params[name] += v


class Adam:
    def __init__(self, layers, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.layers = layers
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {}
        self.v = {}
        for idx, layer in enumerate(layers):
            for name in layer.params:
                self.m[(idx, name)] = np.zeros_like(layer.params[name])
                self.v[(idx, name)] = np.zeros_like(layer.params[name])

    def step(self):
        self.t += 1
        for idx, layer in enumerate(self.layers):
            for name in layer.params:
                g = layer.grads.get(name)
                if g is None:
                    continue
                key = (idx, name)
                self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * g
                self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (g ** 2)
                m_hat = self.m[key] / (1 - self.beta1 ** self.t)
                v_hat = self.v[key] / (1 - self.beta2 ** self.t)
                layer.params[name] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
