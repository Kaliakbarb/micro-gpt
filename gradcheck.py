"""Numerical gradient check for every parameter of the hand-written backprop."""
import numpy as np

from model import MicroGPT


def main():
    rng = np.random.default_rng(0)
    model = MicroGPT(vocab=7, block=5, dim=8, seed=3)
    idx = rng.integers(0, 7, (2, 5))
    targets = rng.integers(0, 7, (2, 5))

    loss, cache = model.forward(idx, targets)
    grads = model.backward(cache)

    eps = 1e-5
    worst = 0.0
    for name, param in model.p.items():
        num = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"])
        while not it.finished:
            i = it.multi_index
            old = param[i]
            param[i] = old + eps
            lp, _ = model.forward(idx, targets)
            param[i] = old - eps
            lm, _ = model.forward(idx, targets)
            param[i] = old
            num[i] = (lp - lm) / (2 * eps)
            it.iternext()
        denom = max(np.abs(num).max(), np.abs(grads[name]).max(), 1e-8)
        rel = np.abs(num - grads[name]).max() / denom
        worst = max(worst, rel)
        status = "ok" if rel < 1e-4 else "FAIL"
        print(f"{status:4} {name:6} max rel err {rel:.2e}")
    print(f"\nworst relative error: {worst:.2e}")
    assert worst < 1e-4, "gradient check failed"
    print("gradient check passed")


if __name__ == "__main__":
    main()
