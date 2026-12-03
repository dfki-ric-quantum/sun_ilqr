from abc import ABC
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax import grad, hessian, jacfwd

from src.utils.qmath import iso_to_matrix
from src.utils.utils_pytree import PyTreeMixin


@dataclass(frozen=True)
class _StateSlice:
    n_dim_iso: int
    to_matrix: bool  # g_d: iso vector -> matrix (QuantumModelBase.vector_to_state)

    def __call__(self, x):
        v = x[0 : self.n_dim_iso]
        return iso_to_matrix(v, self.n_dim_iso) if self.to_matrix else v


@dataclass(frozen=True)
class _OmegaSlice:
    n_dim_iso: int
    n_w: int

    def __call__(self, x):
        return x[self.n_dim_iso : self.n_dim_iso + self.n_w]


class CostBase(PyTreeMixin, ABC):
    _leaf_fields = ("Qu_r", "Qx_r", "Qx_f", "Gu_r", "Gx_r", "Gx_f")
    _aux_fields = ("n_u", "n_x", "n_w", "name", "state_running")

    def __init__(self, Qu_r, Qx_r, Qx_f, Gu_r, Gx_f, model=None, name="base"):
        self.n_w = 0
        self.name = name
        self.n_u = model.n_u
        self.n_x = model.n_x

        self.Qu_r = jnp.eye(self.n_u) * Qu_r
        self.Qx_r = jnp.eye(self.n_x) * Qx_r
        self.Qx_f = jnp.eye(self.n_x) * Qx_f
        self.Gu_r = jnp.ones(self.n_u) * Gu_r
        self.Gx_r = Gx_f
        self.Gx_f = Gx_f

        self.state_running = bool(np.any(np.asarray(Qx_r) != 0))

    def _quadratic_cost(self, x: jnp.ndarray, Q: jnp.ndarray) -> jnp.ndarray:
        return 0.5 * x.T @ Q @ x

    def running_x_zero(self) -> bool:
        """True if l_x, l_xx and l_ux of the running cost are identically zero
        (static; iLQR then neither stacks nor adds them)."""
        return False

    def _quadratic_grad_hess(
        self, x: jnp.ndarray, Q: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        return Q @ x, Q

    def _second_order_final_cost_approximation(
        self, x: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        v_x = grad(self.final_cost, argnums=0)(x)
        v_xx = hessian(self.final_cost, argnums=0)(x)
        return v_x, v_xx

    def _second_order_running_cost_approximation(
        self, x: jnp.ndarray, u: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        l_x = grad(self.running_cost, argnums=0)(x, u)
        l_u = grad(self.running_cost, argnums=1)(x, u)
        l_xx = hessian(self.running_cost, argnums=0)(x, u)
        l_uu = hessian(self.running_cost, argnums=1)(x, u)
        l_ux = jacfwd(jacfwd(self.running_cost, argnums=1), argnums=0)(x, u)
        return l_x, l_u, l_ux, l_xx, l_uu


class TermBasedCost(CostBase):
    def _state_diff(self, x: jnp.ndarray, G: jnp.ndarray) -> jnp.ndarray:
        raise NotImplementedError()

    def _Euc_diff(self, u: jnp.ndarray, G: jnp.ndarray) -> jnp.ndarray:
        return u - G

    def running_x_zero(self) -> bool:
        return not self.state_running  # Qx_r = 0, l_ux always 0

    def _final_term(self, x: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        return self._state_diff(x, self.Gx_f), self.Qx_f

    def _running_state_term(self, x: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        return self._state_diff(x, self.Gx_r), self.Qx_r

    def _running_control_term(self, u: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        return self._Euc_diff(u, self.Gu_r), self.Qu_r

    def final_cost(self, x: jnp.ndarray) -> jnp.ndarray:
        return self._quadratic_cost(*self._final_term(x))

    def running_cost(self, x: jnp.ndarray, u: jnp.ndarray) -> jnp.ndarray:
        control = self._quadratic_cost(*self._running_control_term(u))
        if not self.state_running:  # Qx_r = 0: the state term is exactly 0
            return control
        return self._quadratic_cost(*self._running_state_term(x)) + control

    def _second_order_final_cost_approximation(
        self, x: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        return self._quadratic_grad_hess(*self._final_term(x))

    def _second_order_running_cost_approximation(
        self, x: jnp.ndarray, u: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        if self.state_running:
            l_x, l_xx = self._quadratic_grad_hess(*self._running_state_term(x))
        else:  # Qx_r = 0
            l_x, l_xx = jnp.zeros(self.n_x), self.Qx_r
        l_u, l_uu = self._quadratic_grad_hess(*self._running_control_term(u))
        l_ux = jnp.zeros((self.n_u, self.n_x))
        return l_x, l_u, l_ux, l_xx, l_uu


class DerivativeCost:
    state_to_matrix = False

    def running_x_zero(self) -> bool:
        return False  # w terms in the running cost

    def _init_derivative_channel(self, model, Qw_r, Qw_f, Gw_f):
        self.n_w = model.n_w
        self.Qw_r = jnp.eye(self.n_w) * Qw_r
        self.Qw_f = jnp.eye(self.n_w) * Qw_f
        self.Gw_r = jnp.ones(self.n_w) * Gw_f
        self.Gw_f = jnp.ones(self.n_w) * Gw_f

        self.state_fn = _StateSlice(model.n_dim_iso, self.state_to_matrix)
        self.omega_fn = _OmegaSlice(model.n_dim_iso, model.n_w)

    def _final_omega_term(self, w: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        return self._Euc_diff(w, self.Gw_f), self.Qw_f

    def _running_omega_term(self, w: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        return self._Euc_diff(w, self.Gw_r), self.Qw_r

    def final_cost(self, x: jnp.ndarray) -> jnp.ndarray:
        state, w = self.state_fn(x), self.omega_fn(x)
        return super().final_cost(state) + self._quadratic_cost(
            *self._final_omega_term(w)
        )

    def running_cost(self, x: jnp.ndarray, u: jnp.ndarray) -> jnp.ndarray:
        state, w = self.state_fn(x), self.omega_fn(x)
        return super().running_cost(state, u) + self._quadratic_cost(
            *self._running_omega_term(w)
        )

    def _second_order_final_cost_approximation(
        self, x: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        state, w = self.state_fn(x), self.omega_fn(x)
        fc_x_state, fc_xx_state = super()._second_order_final_cost_approximation(state)
        fc_x_w, fc_xx_w = self._quadratic_grad_hess(*self._final_omega_term(w))

        fc_x = jnp.concatenate((fc_x_state, fc_x_w))
        fc_xx = jnp.zeros((self.n_x + self.n_w, self.n_x + self.n_w))
        fc_xx = fc_xx.at[: self.n_x, : self.n_x].set(fc_xx_state)
        fc_xx = fc_xx.at[self.n_x :, self.n_x :].set(fc_xx_w)
        return fc_x, fc_xx

    def _second_order_running_cost_approximation(
        self, x: jnp.ndarray, u: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        state, w = self.state_fn(x), self.omega_fn(x)
        l_x_state, l_u, _, l_xx_state, l_uu = (
            super()._second_order_running_cost_approximation(state, u)
        )
        l_x_w, l_xx_w = self._quadratic_grad_hess(*self._running_omega_term(w))

        l_x = jnp.concatenate((l_x_state, l_x_w))
        l_xx = jnp.zeros((self.n_x + self.n_w, self.n_x + self.n_w))
        l_xx = l_xx.at[: self.n_x, : self.n_x].set(l_xx_state)
        l_xx = l_xx.at[self.n_x :, self.n_x :].set(l_xx_w)
        l_ux = jnp.zeros((self.n_u, self.n_x + self.n_w))
        return l_x, l_u, l_ux, l_xx, l_uu
