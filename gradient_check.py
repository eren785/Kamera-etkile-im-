"""
Sayisal gradyan kontrolu: backward() ile hesaplanan analitik gradyanlari,
kuculuk farklar (finite differences) ile hesaplanan sayisal gradyanlarla
karsilastirir. Aradaki goreli hata ~1e-5'ten kucukse implementasyon dogrudur.
"""
import numpy as np


def numerical_grad(f, x, eps=1e-5):
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + eps
        f_plus = f()
        x[idx] = orig - eps
        f_minus = f()
        x[idx] = orig
        grad[idx] = (f_plus - f_minus) / (2 * eps)
        it.iternext()
    return grad


def relative_error(a, b):
    return np.max(np.abs(a - b) / (np.maximum(1e-8, np.abs(a) + np.abs(b))))


def check_layer(layer, x, name, eps=1e-5):
    """Girdiye (x) ve varsa katman parametrelerine gore gradyanlari kontrol eder."""
    out = layer.forward(x.copy())
    grad_out = np.random.randn(*out.shape)  # rastgele "yukaridan gelen" gradyan

    # Analitik: backward ile
    grad_in_analytic = layer.backward(grad_out)
    param_grads_analytic = {k: v.copy() for k, v in layer.grads.items()}

    def scalar_fn():
        o = layer.forward(x)
        return np.sum(o * grad_out)

    # Sayisal: girdiye gore
    grad_in_numeric = numerical_grad(scalar_fn, x, eps)
    err_in = relative_error(grad_in_analytic, grad_in_numeric)
    print(f"[{name}] girdi gradyani goreli hata: {err_in:.2e}")

    # Sayisal: parametrelere gore
    for pname, pval in layer.params.items():
        grad_p_numeric = numerical_grad(scalar_fn, pval, eps)
        err_p = relative_error(param_grads_analytic[pname], grad_p_numeric)
        print(f"[{name}] '{pname}' parametre gradyani goreli hata: {err_p:.2e}")


if __name__ == "__main__":
    np.random.seed(0)
    from layers import Dense, ReLU, Sigmoid, Conv2D, MaxPool2D, Flatten

    print("--- Dense ---")
    x = np.random.randn(4, 6)
    check_layer(Dense(6, 3), x, "Dense")

    print("\n--- ReLU ---")
    x = np.random.randn(4, 6)
    check_layer(ReLU(), x, "ReLU")

    print("\n--- Sigmoid ---")
    x = np.random.randn(4, 6) * 0.5
    check_layer(Sigmoid(), x, "Sigmoid")

    print("\n--- Conv2D ---")
    x = np.random.randn(2, 3, 8, 8)
    check_layer(Conv2D(3, 4, kernel_size=3, stride=1), x, "Conv2D")

    print("\n--- MaxPool2D ---")
    x = np.random.randn(2, 3, 8, 8)
    check_layer(MaxPool2D(size=2, stride=2), x, "MaxPool2D")

    print("\n--- Flatten ---")
    x = np.random.randn(2, 3, 4, 4)
    check_layer(Flatten(), x, "Flatten")

    print("\nTum kontroller tamamlandi. Hatalar ~1e-5 veya altinda ise implementasyon dogrudur.")
