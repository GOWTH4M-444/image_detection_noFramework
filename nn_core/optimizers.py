"""Pure-math gradient descent optimizers and learning rate annealing schedules."""

from __future__ import annotations

import math
import numpy as np

from .layers import ParamRef


class Optimizer:
    """Base optimizer updating parameter tensors using computed gradients."""

    def __init__(self, lr: float = 0.01, weight_decay: float = 0.0) -> None:
        self.lr = lr
        self.weight_decay = weight_decay

    def step(self, params: list[ParamRef]) -> None:
        raise NotImplementedError

    def reset_state(self) -> None:
        pass

    def _apply_weight_decay(self, p: ParamRef) -> None:
        if self.weight_decay > 0.0 and p.param_name.startswith("W"):
            p.value -= self.lr * self.weight_decay * p.value


class SGD(Optimizer):
    """Vanilla Gradient Descent: theta <- theta - lr * grad."""

    def step(self, params: list[ParamRef]) -> None:
        for p in params:
            self._apply_weight_decay(p)
            p.value -= self.lr * p.grad


class SGDMomentum(Optimizer):
    """Gradient Descent with Classical Momentum: v <- mu*v + grad; theta <- theta - lr*v."""

    def __init__(self, lr: float = 0.02, momentum: float = 0.9, weight_decay: float = 0.0) -> None:
        super().__init__(lr, weight_decay=weight_decay)
        self.momentum = momentum
        self._velocities: dict[int, np.ndarray] = {}

    def step(self, params: list[ParamRef]) -> None:
        for p in params:
            key = id(p.value)
            if key not in self._velocities or self._velocities[key].shape != p.value.shape:
                self._velocities[key] = np.zeros_like(p.value)
            self._apply_weight_decay(p)
            v = self._velocities[key]
            v[...] = self.momentum * v + p.grad
            p.value -= self.lr * v

    def reset_state(self) -> None:
        self._velocities.clear()


class Adam(Optimizer):
    """Adaptive Moment Estimation (Adam) implemented from first principles."""

    def __init__(
        self,
        lr: float = 0.003,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
    ) -> None:
        super().__init__(lr, weight_decay=weight_decay)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self._m: dict[int, np.ndarray] = {}
        self._v: dict[int, np.ndarray] = {}

    def step(self, params: list[ParamRef]) -> None:
        self.t += 1
        b1_corr = 1.0 - (self.beta1 ** self.t)
        b2_corr = 1.0 - (self.beta2 ** self.t)

        for p in params:
            key = id(p.value)
            if key not in self._m or self._m[key].shape != p.value.shape:
                self._m[key] = np.zeros_like(p.value)
                self._v[key] = np.zeros_like(p.value)

            self._apply_weight_decay(p)
            m = self._m[key]
            v = self._v[key]
            g = p.grad

            m[...] = self.beta1 * m + (1.0 - self.beta1) * g
            v[...] = self.beta2 * v + (1.0 - self.beta2) * (g * g)

            m_hat = m / b1_corr
            v_hat = v / b2_corr

            p.value -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def reset_state(self) -> None:
        self.t = 0
        self._m.clear()
        self._v.clear()


def compute_annealed_lr(
    base_lr: float,
    epoch: int,
    total_epochs: int,
    schedule: str = "cosine",
    min_lr_ratio: float = 0.05,
) -> float:
    """Stage 5 Learning Rate Annealing: gradually shrink step size over training."""
    if total_epochs <= 1:
        return base_lr

    progress = min(max(epoch / float(total_epochs - 1), 0.0), 1.0)
    min_lr = base_lr * min_lr_ratio

    if schedule == "cosine":
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (base_lr - min_lr) * cosine_decay
    if schedule == "step":
        drops = int(progress / 0.30)
        return max(min_lr, base_lr * (0.5 ** drops))
    if schedule == "linear":
        return base_lr - (base_lr - min_lr) * progress
    return base_lr
