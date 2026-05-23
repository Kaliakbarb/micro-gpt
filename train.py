"""Train micro-gpt as a character-level language model on a corpus of names."""
import numpy as np

from model import MicroGPT

BLOCK = 16
DIM = 48
STEPS = 4000
BATCH = 32
LR = 3e-3


class Adam:
    def __init__(self, params, lr, betas=(0.9, 0.99), eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, betas[0], betas[1], eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            mhat = self.m[k] / (1 - self.b1 ** self.t)
            vhat = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


def load_corpus(path="names.txt"):
    with open(path, encoding="utf-8") as f:
        text = "\n" + f.read().strip().lower() + "\n"
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    return data, chars, stoi


def get_batch(data, rng, batch=BATCH, block=BLOCK):
    ix = rng.integers(0, len(data) - block - 1, batch)
    x = np.stack([data[i:i + block] for i in ix])
    y = np.stack([data[i + 1:i + block + 1] for i in ix])
    return x, y


def sample_names(model, chars, stoi, rng, n=12):
    ids = model.generate([stoi["\n"]], 120, rng, temperature=0.8)
    text = "".join(chars[i] for i in ids)
    names = [w for w in text.split("\n") if 2 < len(w) < 14]
    return names[:n]


def main():
    data, chars, stoi = load_corpus()
    print(f"corpus {len(data)} chars, vocab {len(chars)}")
    model = MicroGPT(vocab=len(chars), block=BLOCK, dim=DIM)
    n_params = sum(v.size for v in model.p.values())
    print(f"model: {n_params:,} parameters")

    opt = Adam(model.p, LR)
    rng = np.random.default_rng(0)

    for step in range(STEPS):
        x, y = get_batch(data, rng)
        loss, cache = model.forward(x, y)
        grads = model.backward(cache)
        opt.step(model.p, grads)
        if step % 400 == 0 or step == STEPS - 1:
            print(f"step {step:4d}  loss {loss:.3f}")

    print("\nsamples:")
    for name in sample_names(model, chars, stoi, rng):
        print(f"  {name}")


if __name__ == "__main__":
    main()
