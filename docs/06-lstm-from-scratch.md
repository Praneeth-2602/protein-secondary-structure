# 06 — From-Scratch NumPy LSTM (the core module, gentle; highest-risk item)

## What it is, in plain English
An **LSTM** (Long Short-Term Memory) is like an RNN with a better memory system. Instead of one hidden state, it has:
- A **cell state** `c` — a long-term memory conveyor belt that flows through the sequence.
- Three **gates** (think of them as valves that open/close):
  - **Forget gate**: decides what to throw away from long-term memory.
  - **Input gate**: decides what new information to store.
  - **Output gate**: decides what to expose as the current output.

This design lets gradients flow through the cell state more easily, so LSTMs remember long-range context much better than vanilla RNNs.

**Your task:** implement an LSTM cell **from scratch in NumPy** (no `nn.LSTM`), including:
1. Forward pass over a sequence.
2. Backward pass through time (BPTT) — computing gradients by hand.
3. A **numerical gradient check**: compare your hand-computed gradients to finite-difference approximations on a tiny example. They should match to about 1e-4 or better.

Then confirm your NumPy LSTM gives the same output as PyTorch's `nn.LSTM` on a tiny input.

## Why it matters
This is the highest-risk item in the project — start it in Week 3. It forces you to understand exactly what happens inside an LSTM (gates, cell state, why gradients flow better). You cannot debug an LSTM you don't understand. Once this works, everything else is easier.

## Expected deliverables (files to create)
Create `src/models/lstm.py`:
- `LSTMCell(input_dim, hidden_dim)` — pure NumPy:
  - `forward(x_t, h_prev, c_prev)` → returns `(h_t, c_t)`
  - `backward(dh_next, dc_next, ...)` → returns gradients w.r.t. inputs and parameters
- `LSTM(input_dim, hidden_dim)` — runs the cell over a sequence, returns all `h_t`
- `numerical_gradient_check(model, x, eps=1e-6)` → prints max absolute difference between analytic and numeric gradients (target < 1e-4)

Create `src/models/lstm_torch.py` (small, for verification only):
- PyTorch `nn.LSTM` wrapper with matching input/output shape

Create `check_lstm.py` (or notebook) that:
- Runs the gradient check and prints the max gradient difference
- Shows NumPy LSTM output matches PyTorch LSTM output on a random tiny sequence (within 1e-5)

## Beginner notes
- The LSTM cell has about 4 weight matrices and 4 bias vectors (one set per gate plus cell candidate). Write one gate at a time.
- BPTT = backpropagation applied to an "unrolled" chain of cells (one copy per time step).
- **Numerical gradient check**: for each parameter `p`, approximate its gradient as `(loss(p+eps) - loss(p-eps)) / (2*eps)`, then compare to your hand-computed gradient. If they match closely, your backprop is correct.

## References
- Andrej Karpathy, "micrograd" — builds backprop from scratch in a tiny framework (excellent for learning how gradients flow): https://github.com/karpathy/micrograd
- Chris Olah, "Understanding LSTM Networks" (the gate intuition, highly recommended): https://colah.github.io/posts/2015-08-Understanding-LSTMs/
- Dive into Deep Learning, "Long Short-Term Memory (LSTM)": https://d2l.ai/chapter_recurrent-modern/lstm.html
- PyTorch `nn.LSTM` (for verification only): https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html
