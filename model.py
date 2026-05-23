"""A one-block GPT (causal self-attention transformer) in pure numpy,
with every gradient derived and implemented by hand.

Forward:
    x = tok_emb[idx] + pos_emb
    x = x + Attn(LN1(x))          # pre-norm residual
    x = x + MLP(LN2(x))           # gelu MLP, 4x expansion
    logits = LNf(x) @ W_out
"""
import math

import numpy as np


def gelu(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def gelu_grad(x):
    t = np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3))
    dt = (1 - t ** 2) * math.sqrt(2 / math.pi) * (1 + 3 * 0.044715 * x ** 2)
    return 0.5 * (1 + t) + 0.5 * x * dt


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def layernorm_forward(x, gamma, beta, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    xhat = (x - mu) / np.sqrt(var + eps)
    return xhat * gamma + beta, (xhat, var, eps)


def layernorm_backward(dout, cache, gamma):
    xhat, var, eps = cache
    D = xhat.shape[-1]
    dgamma = (dout * xhat).sum(axis=tuple(range(dout.ndim - 1)))
    dbeta = dout.sum(axis=tuple(range(dout.ndim - 1)))
    dxhat = dout * gamma
    inv_std = 1.0 / np.sqrt(var + eps)
    dx = inv_std * (dxhat
                    - dxhat.mean(-1, keepdims=True)
                    - xhat * (dxhat * xhat).mean(-1, keepdims=True))
    return dx, dgamma, dbeta


class MicroGPT:
    def __init__(self, vocab, block, dim=48, seed=0):
        rng = np.random.default_rng(seed)
        s = 0.02
        self.vocab, self.block, self.dim = vocab, block, dim
        p = {}
        p["tok"] = rng.normal(0, s, (vocab, dim))
        p["pos"] = rng.normal(0, s, (block, dim))
        for name in ("q", "k", "v", "o"):
            p["W" + name] = rng.normal(0, s, (dim, dim))
        p["ln1g"], p["ln1b"] = np.ones(dim), np.zeros(dim)
        p["ln2g"], p["ln2b"] = np.ones(dim), np.zeros(dim)
        p["lnfg"], p["lnfb"] = np.ones(dim), np.zeros(dim)
        p["W1"], p["b1"] = rng.normal(0, s, (dim, 4 * dim)), np.zeros(4 * dim)
        p["W2"], p["b2"] = rng.normal(0, s, (4 * dim, dim)), np.zeros(dim)
        p["Wout"] = rng.normal(0, s, (dim, vocab))
        self.p = p
        self.mask = np.tril(np.ones((block, block), dtype=bool))

    def forward(self, idx, targets=None):
        """idx: (B, T) ints. Returns loss (if targets) and a cache."""
        p = self.p
        B, T = idx.shape
        D = self.dim
        x0 = p["tok"][idx] + p["pos"][:T]                     # (B,T,D)

        a_in, ln1c = layernorm_forward(x0, p["ln1g"], p["ln1b"])
        q = a_in @ p["Wq"]
        k = a_in @ p["Wk"]
        v = a_in @ p["Wv"]
        att = q @ k.transpose(0, 2, 1) / math.sqrt(D)         # (B,T,T)
        att = np.where(self.mask[:T, :T], att, -1e9)
        A = softmax(att)
        ctx = A @ v                                           # (B,T,D)
        attn_out = ctx @ p["Wo"]
        x1 = x0 + attn_out

        m_in, ln2c = layernorm_forward(x1, p["ln2g"], p["ln2b"])
        pre = m_in @ p["W1"] + p["b1"]
        hid = gelu(pre)
        mlp_out = hid @ p["W2"] + p["b2"]
        x2 = x1 + mlp_out

        xf, lnfc = layernorm_forward(x2, p["lnfg"], p["lnfb"])
        logits = xf @ p["Wout"]                               # (B,T,V)

        cache = dict(idx=idx, x0=x0, a_in=a_in, ln1c=ln1c, q=q, k=k, v=v,
                     A=A, ctx=ctx, x1=x1, m_in=m_in, ln2c=ln2c, pre=pre,
                     hid=hid, x2=x2, xf=xf, lnfc=lnfc, logits=logits)
        if targets is None:
            return logits, cache
        probs = softmax(logits)
        n = B * T
        loss = -np.log(probs[np.arange(B)[:, None], np.arange(T), targets] + 1e-12).mean()
        cache["probs"], cache["targets"] = probs, targets
        return loss, cache

    def backward(self, cache):
        p = self.p
        idx, targets = cache["idx"], cache["targets"]
        B, T = idx.shape
        D = self.dim
        g = {k: np.zeros_like(v) for k, v in p.items()}

        dlogits = cache["probs"].copy()
        dlogits[np.arange(B)[:, None], np.arange(T), targets] -= 1
        dlogits /= B * T

        g["Wout"] = np.einsum("btd,btv->dv", cache["xf"], dlogits)
        dxf = dlogits @ p["Wout"].T
        dx2, g["lnfg"], g["lnfb"] = layernorm_backward(dxf, cache["lnfc"], p["lnfg"])

        # mlp branch
        dmlp = dx2
        g["W2"] = np.einsum("bth,btd->hd", cache["hid"], dmlp)
        g["b2"] = dmlp.sum((0, 1))
        dhid = dmlp @ p["W2"].T
        dpre = dhid * gelu_grad(cache["pre"])
        g["W1"] = np.einsum("btd,bth->dh", cache["m_in"], dpre)
        g["b1"] = dpre.sum((0, 1))
        dm_in = dpre @ p["W1"].T
        dx1, g["ln2g"], g["ln2b"] = layernorm_backward(dm_in, cache["ln2c"], p["ln2g"])
        dx1 += dx2  # residual

        # attention branch
        dattn_out = dx1
        g["Wo"] = np.einsum("btd,bte->de", cache["ctx"], dattn_out)
        dctx = dattn_out @ p["Wo"].T
        dA = dctx @ cache["v"].transpose(0, 2, 1)
        dv = cache["A"].transpose(0, 2, 1) @ dctx
        # softmax backward (rows of A)
        A = cache["A"]
        datt = A * (dA - (dA * A).sum(-1, keepdims=True))
        datt = np.where(self.mask[:T, :T], datt, 0.0)
        datt /= math.sqrt(D)
        dq = datt @ cache["k"]
        dk = datt.transpose(0, 2, 1) @ cache["q"]
        g["Wq"] = np.einsum("btd,bte->de", cache["a_in"], dq)
        g["Wk"] = np.einsum("btd,bte->de", cache["a_in"], dk)
        g["Wv"] = np.einsum("btd,bte->de", cache["a_in"], dv)
        da_in = dq @ p["Wq"].T + dk @ p["Wk"].T + dv @ p["Wv"].T
        dx0, g["ln1g"], g["ln1b"] = layernorm_backward(da_in, cache["ln1c"], p["ln1g"])
        dx0 += dx1  # residual

        # embeddings
        g["pos"][:T] = dx0.sum(0)
        np.add.at(g["tok"], idx, dx0)
        return g

    def generate(self, prompt_ids, n_tokens, rng, temperature=0.8):
        out = list(prompt_ids)
        for _ in range(n_tokens):
            ctx = np.array([out[-self.block:]])
            logits, _ = self.forward(ctx)
            z = logits[0, -1] / temperature
            probs = softmax(z)
            out.append(int(rng.choice(self.vocab, p=probs)))
        return out
