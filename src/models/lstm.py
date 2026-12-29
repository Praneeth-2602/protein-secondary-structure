"""
From-scratch NumPy LSTM with hand-written BPTT and numerical gradient check.

Implements a single LSTM cell purely in NumPy (no PyTorch LSTM used). This
is the highest-risk module in the project -- start early (Week 3).

An LSTM is like an RNN with a better memory system:
    - Cell state `c`   : long-term memory "conveyor belt" through the sequence
    - Forget gate      : what to throw away from long-term memory
    - Input gate       : what new information to store
    - Output gate      : what to expose as the current output

See docs/06-lstm-from-scratch.md.
"""

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def sigmoid_derivative_from_output(s: np.ndarray) -> np.ndarray:
    """Derivative of sigmoid given its output s = sigmoid(x)."""
    return s * (1.0 - s)


def tanh_derivative_from_output(t: np.ndarray) -> np.ndarray:
    """Derivative of tanh given its output t = tanh(x)."""
    return 1.0 - t ** 2


class LSTMCell:
    """A single LSTM cell implemented purely in NumPy."""

    def __init__(self, input_dim: int, hidden_dim: int):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        scale = 0.1
        rng = np.random.RandomState(0)

        # Forget gate
        self.W_f = scale * rng.randn(hidden_dim, input_dim)
        self.U_f = scale * rng.randn(hidden_dim, hidden_dim)
        self.b_f = np.zeros((hidden_dim, 1))
        # Input gate
        self.W_i = scale * rng.randn(hidden_dim, input_dim)
        self.U_i = scale * rng.randn(hidden_dim, hidden_dim)
        self.b_i = np.zeros((hidden_dim, 1))
        # Cell candidate
        self.W_c = scale * rng.randn(hidden_dim, input_dim)
        self.U_c = scale * rng.randn(hidden_dim, hidden_dim)
        self.b_c = np.zeros((hidden_dim, 1))
        # Output gate
        self.W_o = scale * rng.randn(hidden_dim, input_dim)
        self.U_o = scale * rng.randn(hidden_dim, hidden_dim)
        self.b_o = np.zeros((hidden_dim, 1))

        # Accumulated gradients (zeroed via zero_grads).
        self.grads = {
            "W_f": np.zeros_like(self.W_f),
            "U_f": np.zeros_like(self.U_f),
            "b_f": np.zeros_like(self.b_f),
            "W_i": np.zeros_like(self.W_i),
            "U_i": np.zeros_like(self.U_i),
            "b_i": np.zeros_like(self.b_i),
            "W_c": np.zeros_like(self.W_c),
            "U_c": np.zeros_like(self.U_c),
            "b_c": np.zeros_like(self.b_c),
            "W_o": np.zeros_like(self.W_o),
            "U_o": np.zeros_like(self.U_o),
            "b_o": np.zeros_like(self.b_o),
        }

    def forward(self, x_t: np.ndarray, h_prev: np.ndarray, c_prev: np.ndarray):
        """
        Forward pass for one time step.

        x_t:    (input_dim, 1) input at this step
        h_prev: (hidden_dim, 1) previous hidden state
        c_prev: (hidden_dim, 1) previous cell state

        Returns: (h_t, c_t)
        """
        f_t = sigmoid(self.W_f @ x_t + self.U_f @ h_prev + self.b_f)
        i_t = sigmoid(self.W_i @ x_t + self.U_i @ h_prev + self.b_i)
        o_t = sigmoid(self.W_o @ x_t + self.U_o @ h_prev + self.b_o)
        g_t = np.tanh(self.W_c @ x_t + self.U_c @ h_prev + self.b_c)

        c_t = f_t * c_prev + i_t * g_t
        h_t = o_t * np.tanh(c_t)

        # Cache everything needed for backprop.
        self.cache = dict(
            x_t=x_t,
            h_prev=h_prev,
            c_prev=c_prev,
            f_t=f_t,
            i_t=i_t,
            o_t=o_t,
            g_t=g_t,
            c_t=c_t,
            h_t=h_t,
            tanh_c_t=np.tanh(c_t),
        )
        return h_t, c_t

    def backward(self, dh_next: np.ndarray, dc_next: np.ndarray):
        """
        Backward pass for one time step.

        dh_next: gradient of loss w.r.t. h_t flowing from the next time step
        dc_next: gradient of loss w.r.t. c_t flowing from the next time step

        Returns: (dh_prev, dc_prev)
        """
        c = self.cache
        x_t = c["x_t"]
        h_prev = c["h_prev"]
        c_prev = c["c_prev"]
        f_t = c["f_t"]
        i_t = c["i_t"]
        o_t = c["o_t"]
        g_t = c["g_t"]
        c_t = c["c_t"]
        tanh_c_t = c["tanh_c_t"]

        # Total gradient w.r.t. cell state c_t (from output gate + next step).
        dc_t = dc_next + dh_next * o_t * tanh_derivative_from_output(tanh_c_t)

        # Gradients w.r.t. gates (pre-activation).
        do_raw = (dh_next * tanh_c_t) * sigmoid_derivative_from_output(o_t)
        df_raw = (dc_t * c_prev) * sigmoid_derivative_from_output(f_t)
        di_raw = (dc_t * g_t) * sigmoid_derivative_from_output(i_t)
        dg_raw = (dc_t * i_t) * tanh_derivative_from_output(g_t)

        # Weight gradients.
        self.grads["W_f"] += df_raw @ x_t.T
        self.grads["U_f"] += df_raw @ h_prev.T
        self.grads["b_f"] += df_raw

        self.grads["W_i"] += di_raw @ x_t.T
        self.grads["U_i"] += di_raw @ h_prev.T
        self.grads["b_i"] += di_raw

        self.grads["W_c"] += dg_raw @ x_t.T
        self.grads["U_c"] += dg_raw @ h_prev.T
        self.grads["b_c"] += dg_raw

        self.grads["W_o"] += do_raw @ x_t.T
        self.grads["U_o"] += do_raw @ h_prev.T
        self.grads["b_o"] += do_raw

        # Gradients w.r.t. inputs to pass to the previous time step.
        dh_prev = (
            self.U_f.T @ df_raw
            + self.U_i.T @ di_raw
            + self.U_c.T @ dg_raw
            + self.U_o.T @ do_raw
        )
        dc_prev = dc_t * f_t

        return dh_prev, dc_prev

    def zero_grads(self):
        for k in self.grads:
            self.grads[k].fill(0.0)


class LSTM:
    """Runs the LSTM cell over a full sequence."""

    def __init__(self, input_dim: int, hidden_dim: int):
        self.cell = LSTMCell(input_dim, hidden_dim)

    def forward(self, x_seq: np.ndarray):
        """
        x_seq: (input_dim, T) numpy array
        returns: h_states (hidden_dim, T), c_states (hidden_dim, T)
        """
        T = x_seq.shape[1]
        h = np.zeros((self.cell.hidden_dim, T))
        c = np.zeros((self.cell.hidden_dim, T))
        h_prev = np.zeros((self.cell.hidden_dim, 1))
        c_prev = np.zeros((self.cell.hidden_dim, 1))
        self.caches = []
        for t in range(T):
            x_t = x_seq[:, t : t + 1]
            h_prev, c_prev = self.cell.forward(x_t, h_prev, c_prev)
            self.caches.append(self.cell.cache)
            h[:, t : t + 1] = h_prev
            c[:, t : t + 1] = c_prev
        return h, c

    def backward(self, dh_seq: np.ndarray, dc_final: np.ndarray):
        """
        Backprop through time (BPTT).

        dh_seq:    (hidden_dim, T) gradients w.r.t. each h_t
        dc_final:  (hidden_dim, 1) gradient w.r.t. final c_T
        """
        self.cell.zero_grads()
        T = dh_seq.shape[1]
        dh_next = np.zeros((self.cell.hidden_dim, 1))
        dc_next = dc_final
        for t in reversed(range(T)):
            self.cell.cache = self.caches[t]
            dh_t = dh_seq[:, t : t + 1] + dh_next
            dh_next, dc_next = self.cell.backward(dh_t, dc_next)


def numerical_gradient_check(cell, x_t, h_prev, c_prev, loss_fn, dh_next=None, dc_next=None, eps=1e-6):
    """
    Compare analytic gradients to finite-difference approximations.

    cell:      LSTMCell (after a forward pass)
    x_t, h_prev, c_prev: inputs used in forward
    loss_fn:   function(cell) -> scalar loss (uses cell.cache outputs)
    dh_next, dc_next: upstream gradients dL/dh_t and dL/dc_t
    eps:       finite-difference step

    Returns dict with per-parameter max abs diffs and overall max diff.
    """
    cell.zero_grads()
    h_t, c_t = cell.forward(x_t, h_prev, c_prev)
    if dh_next is None:
        dh_next = np.zeros_like(h_prev)
    if dc_next is None:
        dc_next = np.zeros_like(c_prev)
    cell.backward(dh_next, dc_next)

    diffs = {}
    max_diff = 0.0
    for name in cell.grads:
        param = getattr(cell, name)
        analytic = cell.grads[name].copy()
        numeric = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            old_val = param[idx]
            param[idx] = old_val + eps
            cell.forward(x_t, h_prev, c_prev)
            loss_plus = loss_fn(cell)
            param[idx] = old_val - eps
            cell.forward(x_t, h_prev, c_prev)
            loss_minus = loss_fn(cell)
            param[idx] = old_val
            numeric[idx] = (loss_plus - loss_minus) / (2 * eps)
            it.iternext()
        diff = float(np.max(np.abs(analytic - numeric)))
        diffs[name] = diff
        max_diff = max(max_diff, diff)
        print(f"{name}: max abs diff = {diff:.2e}")
    print(f"Overall max abs diff: {max_diff:.2e}")
    return max_diff
