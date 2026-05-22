# micro-gpt

A GPT - causal self-attention transformer with pre-norm residual
blocks, GELU MLP, learned positional embeddings and Adam - in pure
numpy, with **every gradient derived and implemented by hand**, then
verified against numerical differentiation.

    python gradcheck.py   # verify the backprop
    python train.py       # train a char-level LM on names

## Gradient check

Backprop through softmax attention, LayerNorm and GELU is exactly
the kind of code that silently breaks. So the whole thing is
gradient-checked parameter-by-parameter against central differences:

```
ok   Wq     max rel err 7.98e-07
ok   Wk     max rel err 5.70e-07
ok   ln1g   max rel err 4.02e-08
ok   tok    max rel err 1.65e-08
...
worst relative error: 7.98e-07 -> passed
```

## Training

31k parameters, block size 16, dim 48, one transformer block.
Char-level on a corpus of 158 kazakh + english names:

```
step    0  loss 3.227     (ln(25) = 3.22, i.e. uniform)
step  800  loss 0.422
step 3999  loss 0.300

samples: kamila, nazerke, aruzhan, nurislam, amelia, dylan ...
```

The model invents blends like `nurbotagoz` - it learned the
morphology, not just the list.

## What is in the backward pass

- softmax + cross-entropy collapses to `probs - onehot`
- attention backward: through `A @ V`, the masked softmax jacobian
  `A * (dA - sum(dA * A))`, and the `QK^T / sqrt(d)` product
- LayerNorm backward in closed form (no autograd anywhere)
- token-embedding gradient scattered with `np.add.at` (repeated
  indices in a batch must accumulate, not overwrite)
