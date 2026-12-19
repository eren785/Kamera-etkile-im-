class Sequential:
    """Katmanlari sirayla zincirleyen basit bir model kabi."""

    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def parameters_and_grads(self):
        for layer in self.layers:
            for name in layer.params:
                yield layer.params[name], layer.grads.get(name)
