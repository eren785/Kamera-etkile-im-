import numpy as np


def mse_loss(pred, target):
    """
    pred, target: (N,) ya da (N,1) -- araç sayısı tahmini (regresyon).
    Dondurur: (skaler kayip, grad_pred)
    """
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    diff = pred - target
    loss = np.mean(diff ** 2)
    grad = (2.0 / pred.shape[0]) * diff
    return loss, grad.reshape(-1, 1)
