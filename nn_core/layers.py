"""Explicit forward and backward layer implementations in pure NumPy math."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from .math_ops import col2im, he_init, im2col, softmax, xavier_init


@dataclass
class ParamRef:
    """Reference to a learnable parameter array, its gradient array, and metadata."""

    layer_name: str
    param_name: str
    value: np.ndarray
    grad: np.ndarray


class Layer:
    """Base interface for pure-math neural layers."""

    def __init__(self, name: str) -> None:
        self.name = name

    def parameters(self) -> list[ParamRef]:
        return []

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad.fill(0.0)


class Conv2D(Layer):
    """2D Spatial Convolution implemented explicitly via im2col matrix multiplication.

    Forward:  Y = im2col(X) @ W^T + b
    Backward: dW = dY^T @ cols, db = sum(dY), dX = col2im(dY @ W)
    """

    def __init__(
        self,
        name: str,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(name)
        rng = rng or np.random.default_rng()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        fan_in = in_channels * kernel_size * kernel_size
        self.W = he_init((out_channels, in_channels, kernel_size, kernel_size), fan_in, rng)
        self.b = np.zeros((out_channels,), dtype=np.float64)

        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

        self._cache_x_shape: tuple[int, int, int, int] | None = None
        self._cache_cols: np.ndarray | None = None
        self._cache_out_h: int = 0
        self._cache_out_w: int = 0
        self.last_output: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        cols, out_h, out_w = im2col(
            x,
            self.kernel_size,
            self.kernel_size,
            stride=self.stride,
            padding=self.padding,
        )
        w_col = self.W.reshape(self.out_channels, -1)
        out_2d = cols @ w_col.T + self.b[None, :]
        b_size = x.shape[0]
        out = out_2d.reshape(b_size, out_h, out_w, self.out_channels).transpose(0, 3, 1, 2)

        self._cache_x_shape = x.shape
        self._cache_cols = cols
        self._cache_out_h = out_h
        self._cache_out_w = out_w
        self.last_output = out
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache_x_shape is not None and self._cache_cols is not None
        b_size = self._cache_x_shape[0]
        dout_2d = dout.transpose(0, 2, 3, 1).reshape(
            b_size * self._cache_out_h * self._cache_out_w,
            self.out_channels,
        )
        self.db[...] = np.sum(dout_2d, axis=0)
        d_w_col = dout_2d.T @ self._cache_cols
        self.dW[...] = d_w_col.reshape(self.W.shape)

        w_col = self.W.reshape(self.out_channels, -1)
        d_cols = dout_2d @ w_col
        return col2im(
            d_cols,
            self._cache_x_shape,
            self.kernel_size,
            self.kernel_size,
            stride=self.stride,
            padding=self.padding,
        )

    def parameters(self) -> list[ParamRef]:
        return [
            ParamRef(self.name, "W", self.W, self.dW),
            ParamRef(self.name, "b", self.b, self.db),
        ]


class LeakyReLU(Layer):
    """Non-linear threshold activation: f(z) = z if z > 0 else alpha * z."""

    def __init__(self, name: str, alpha: float = 0.05) -> None:
        super().__init__(name)
        self.alpha = alpha
        self._cache_x: np.ndarray | None = None
        self.last_output: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._cache_x = x
        out = np.where(x > 0.0, x, self.alpha * x)
        self.last_output = out
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache_x is not None
        grad_mask = np.where(self._cache_x > 0.0, 1.0, self.alpha)
        return dout * grad_mask


class MaxPool2D(Layer):
    """Spatial downsampling keeping the maximum signal in each pool_size x pool_size window."""

    def __init__(self, name: str, pool_size: int = 2) -> None:
        super().__init__(name)
        self.pool_size = pool_size
        self._cache_x_shape: tuple[int, int, int, int] | None = None
        self._cache_max_idx: np.ndarray | None = None
        self.last_output: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        b, c, h, w = x.shape
        p = self.pool_size
        if h % p != 0 or w % p != 0:
            raise ValueError(f"MaxPool2D expects dimensions divisible by {p}, got {x.shape}")

        out_h = h // p
        out_w = w // p
        patches = (
            x.reshape(b, c, out_h, p, out_w, p)
            .transpose(0, 1, 2, 4, 3, 5)
            .reshape(b, c, out_h, out_w, p * p)
        )
        max_idx = np.argmax(patches, axis=-1)
        out = np.take_along_axis(patches, max_idx[..., None], axis=-1)[..., 0]

        self._cache_x_shape = x.shape
        self._cache_max_idx = max_idx
        self.last_output = out
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache_x_shape is not None and self._cache_max_idx is not None
        b, c, h, w = self._cache_x_shape
        p = self.pool_size
        out_h = h // p
        out_w = w // p

        d_patches = np.zeros((b, c, out_h, out_w, p * p), dtype=np.float64)
        np.put_along_axis(d_patches, self._cache_max_idx[..., None], dout[..., None], axis=-1)
        dx = (
            d_patches.reshape(b, c, out_h, out_w, p, p)
            .transpose(0, 1, 2, 4, 3, 5)
            .reshape(b, c, h, w)
        )
        return dx


class Flatten(Layer):
    """Collapses 4D spatial feature maps (B, C, H, W) into 2D dense vectors (B, C*H*W)."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._cache_shape: tuple[int, ...] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._cache_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache_shape is not None
        return dout.reshape(self._cache_shape)


class Dense(Layer):
    """Fully connected linear layer: Y = X @ W + b."""

    def __init__(
        self,
        name: str,
        in_dim: int,
        out_dim: int,
        init_type: str = "he",
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(name)
        rng = rng or np.random.default_rng()
        self.in_dim = in_dim
        self.out_dim = out_dim

        if init_type == "he":
            self.W = he_init((in_dim, out_dim), in_dim, rng)
        else:
            self.W = xavier_init((in_dim, out_dim), in_dim, out_dim, rng)
        self.b = np.zeros((out_dim,), dtype=np.float64)

        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._cache_x: np.ndarray | None = None
        self.last_output: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._cache_x = x
        out = x @ self.W + self.b[None, :]
        self.last_output = out
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache_x is not None
        self.db[...] = np.sum(dout, axis=0)
        self.dW[...] = self._cache_x.T @ dout
        return dout @ self.W.T

    def parameters(self) -> list[ParamRef]:
        return [
            ParamRef(self.name, "W", self.W, self.dW),
            ParamRef(self.name, "b", self.b, self.db),
        ]

    def expand_outputs(self, new_out_dim: int, rng: np.random.Generator | None = None) -> None:
        """Grow output dimension (e.g., adding custom object classes) without losing learned weights."""
        if new_out_dim <= self.out_dim:
            return
        rng = rng or np.random.default_rng()
        extra = new_out_dim - self.out_dim
        extra_w = xavier_init((self.in_dim, extra), self.in_dim, new_out_dim, rng)
        extra_b = np.zeros((extra,), dtype=np.float64)
        self.W = np.concatenate([self.W, extra_w], axis=1)
        self.b = np.concatenate([self.b, extra_b], axis=0)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.out_dim = new_out_dim


class RecurrentCaptionHead(Layer):
    """Stage 3 Head 3: Pure-math recurrent sequence generator with BPTT.

    Visual fingerprint initializes memory state h_0 = tanh(fp @ W_vf_init + b_vf_init)
    and supplies visual context W_vf_ctx @ fp at each decoding step alongside the
    one-hot encoded word vector x_t.
    """

    def __init__(
        self,
        name: str,
        fp_dim: int,
        vocab_size: int,
        hidden_dim: int = 64,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(name)
        rng = rng or np.random.default_rng()
        self.fp_dim = fp_dim
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim

        self.W_vf_init = xavier_init((fp_dim, hidden_dim), fp_dim, hidden_dim, rng)
        self.b_vf_init = np.zeros((hidden_dim,), dtype=np.float64)
        self.W_vf_ctx = xavier_init((fp_dim, hidden_dim), fp_dim, hidden_dim, rng)

        self.W_xh = xavier_init((vocab_size, hidden_dim), vocab_size, hidden_dim, rng)
        self.W_hh = xavier_init((hidden_dim, hidden_dim), hidden_dim, hidden_dim, rng)
        self.b_h = np.zeros((hidden_dim,), dtype=np.float64)

        self.W_hy = xavier_init((hidden_dim, vocab_size), hidden_dim, vocab_size, rng)
        self.b_y = np.zeros((vocab_size,), dtype=np.float64)

        self.dW_vf_init = np.zeros_like(self.W_vf_init)
        self.db_vf_init = np.zeros_like(self.b_vf_init)
        self.dW_vf_ctx = np.zeros_like(self.W_vf_ctx)
        self.dW_xh = np.zeros_like(self.W_xh)
        self.dW_hh = np.zeros_like(self.W_hh)
        self.db_h = np.zeros_like(self.b_h)
        self.dW_hy = np.zeros_like(self.W_hy)
        self.db_y = np.zeros_like(self.b_y)

        self._cache: dict[str, Any] = {}

    def forward_teacher_forced(
        self,
        visual_fp: np.ndarray,
        input_ids: np.ndarray,
    ) -> np.ndarray:
        """Run teacher-forced recurrent forward pass over (B, T) token IDs.

        Returns logits of shape (B, T, vocab_size).
        """
        b, seq_len = input_ids.shape
        h_0 = np.tanh(visual_fp @ self.W_vf_init + self.b_vf_init[None, :])
        vis_ctx = visual_fp @ self.W_vf_ctx

        h_states = [h_0]
        x_onehots: list[np.ndarray] = []
        logits_seq = np.empty((b, seq_len, self.vocab_size), dtype=np.float64)

        h_prev = h_0
        for t in range(seq_len):
            x_t = np.zeros((b, self.vocab_size), dtype=np.float64)
            x_t[np.arange(b), input_ids[:, t]] = 1.0
            x_onehots.append(x_t)

            pre_h = x_t @ self.W_xh + h_prev @ self.W_hh + vis_ctx + self.b_h[None, :]
            h_t = np.tanh(pre_h)
            logits_t = h_t @ self.W_hy + self.b_y[None, :]
            logits_seq[:, t, :] = logits_t

            h_states.append(h_t)
            h_prev = h_t

        self._cache = {
            "visual_fp": visual_fp,
            "h_states": h_states,
            "x_onehots": x_onehots,
            "seq_len": seq_len,
        }
        return logits_seq

    def backward(self, d_logits_seq: np.ndarray) -> np.ndarray:
        """Backpropagation Through Time (BPTT) returning dL/d_visual_fp."""
        visual_fp: np.ndarray = self._cache["visual_fp"]
        h_states: list[np.ndarray] = self._cache["h_states"]
        x_onehots: list[np.ndarray] = self._cache["x_onehots"]
        seq_len: int = self._cache["seq_len"]
        b = visual_fp.shape[0]

        self.dW_vf_init.fill(0.0)
        self.db_vf_init.fill(0.0)
        self.dW_vf_ctx.fill(0.0)
        self.dW_xh.fill(0.0)
        self.dW_hh.fill(0.0)
        self.db_h.fill(0.0)
        self.dW_hy.fill(0.0)
        self.db_y.fill(0.0)

        dh_next = np.zeros((b, self.hidden_dim), dtype=np.float64)
        d_vis_ctx = np.zeros((b, self.hidden_dim), dtype=np.float64)

        for t in range(seq_len - 1, -1, -1):
            d_logits_t = d_logits_seq[:, t, :]
            h_t = h_states[t + 1]
            h_prev = h_states[t]
            x_t = x_onehots[t]

            self.dW_hy += h_t.T @ d_logits_t
            self.db_y += np.sum(d_logits_t, axis=0)

            dh = d_logits_t @ self.W_hy.T + dh_next
            d_pre_h = dh * (1.0 - h_t * h_t)

            self.dW_xh += x_t.T @ d_pre_h
            self.dW_hh += h_prev.T @ d_pre_h
            self.db_h += np.sum(d_pre_h, axis=0)
            d_vis_ctx += d_pre_h

            dh_next = d_pre_h @ self.W_hh.T

        # Backprop through h_0 = tanh(visual_fp @ W_vf_init + b_vf_init)
        h_0 = h_states[0]
        d_pre_h0 = dh_next * (1.0 - h_0 * h_0)
        self.dW_vf_init[...] = visual_fp.T @ d_pre_h0
        self.db_vf_init[...] = np.sum(d_pre_h0, axis=0)
        d_fp_init = d_pre_h0 @ self.W_vf_init.T

        # Backprop through vis_ctx = visual_fp @ W_vf_ctx
        self.dW_vf_ctx[...] = visual_fp.T @ d_vis_ctx
        d_fp_ctx = d_vis_ctx @ self.W_vf_ctx.T

        return d_fp_init + d_fp_ctx

    def generate(
        self,
        visual_fp: np.ndarray,
        start_id: int,
        end_id: int,
        max_len: int = 16,
    ) -> list[dict[str, Any]]:
        """Autoregressively decode a caption for a single visual fingerprint (1, fp_dim)."""
        if visual_fp.ndim == 1:
            visual_fp = visual_fp[None, :]

        h_t = np.tanh(visual_fp @ self.W_vf_init + self.b_vf_init[None, :])
        vis_ctx = visual_fp @ self.W_vf_ctx

        cur_token = start_id
        steps: list[dict[str, Any]] = []

        for step_idx in range(max_len):
            x_t = np.zeros((1, self.vocab_size), dtype=np.float64)
            x_t[0, cur_token] = 1.0

            pre_h = x_t @ self.W_xh + h_t @ self.W_hh + vis_ctx + self.b_h[None, :]
            h_t = np.tanh(pre_h)
            logits_t = h_t @ self.W_hy + self.b_y[None, :]
            probs_t = softmax(logits_t, axis=-1)[0]

            next_id = int(np.argmax(probs_t))
            confidence = float(probs_t[next_id])

            top_indices = np.argsort(probs_t)[::-1][:3]
            steps.append(
                {
                    "step": step_idx + 1,
                    "input_id": cur_token,
                    "predicted_id": next_id,
                    "confidence": confidence,
                    "top_candidates": [
                        {"id": int(idx), "prob": float(probs_t[idx])} for idx in top_indices
                    ],
                }
            )
            cur_token = next_id
            if next_id == end_id:
                break

        return steps

    def parameters(self) -> list[ParamRef]:
        return [
            ParamRef(self.name, "W_vf_init", self.W_vf_init, self.dW_vf_init),
            ParamRef(self.name, "b_vf_init", self.b_vf_init, self.db_vf_init),
            ParamRef(self.name, "W_vf_ctx", self.W_vf_ctx, self.dW_vf_ctx),
            ParamRef(self.name, "W_xh", self.W_xh, self.dW_xh),
            ParamRef(self.name, "W_hh", self.W_hh, self.dW_hh),
            ParamRef(self.name, "b_h", self.b_h, self.db_h),
            ParamRef(self.name, "W_hy", self.W_hy, self.dW_hy),
            ParamRef(self.name, "b_y", self.b_y, self.db_y),
        ]

    def expand_vocab(self, new_vocab_size: int, rng: np.random.Generator | None = None) -> None:
        """Grow vocabulary size dynamically when user introduces custom class words."""
        if new_vocab_size <= self.vocab_size:
            return
        rng = rng or np.random.default_rng()
        extra = new_vocab_size - self.vocab_size

        extra_xh = xavier_init((extra, self.hidden_dim), new_vocab_size, self.hidden_dim, rng)
        extra_hy = xavier_init((self.hidden_dim, extra), self.hidden_dim, new_vocab_size, rng)
        extra_by = np.zeros((extra,), dtype=np.float64)

        self.W_xh = np.concatenate([self.W_xh, extra_xh], axis=0)
        self.W_hy = np.concatenate([self.W_hy, extra_hy], axis=1)
        self.b_y = np.concatenate([self.b_y, extra_by], axis=0)

        self.dW_xh = np.zeros_like(self.W_xh)
        self.dW_hy = np.zeros_like(self.W_hy)
        self.db_y = np.zeros_like(self.b_y)
        self.vocab_size = new_vocab_size
