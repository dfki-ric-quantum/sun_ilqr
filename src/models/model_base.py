from abc import ABC

import jax
import jax.numpy as jnp
from jax import jacfwd
from jax.scipy.linalg import expm as expm_jax

from src.utils.qmath import (
    iso_to_matrix,
    matrix_to_iso,
)
from src.utils.utils_pytree import PyTreeMixin


class ModelBase(PyTreeMixin, ABC):
    _aux_fields = (
        "dt",
        "n_x",
        "n_w",
        "n_u",
        "time_direction",
        "name",
    )

    def __init__(
        self,
        dt: float,
        time_direction: str,
        name: str,
    ):
        self.dt: float = dt
        self.n_x: int = 0
        self.n_w: int = 0
        self.n_u: int = 0
        self.time_direction: str = time_direction
        self.name: str = name

    def dyn(self, x, u):
        raise NotImplementedError()

    def state_to_vector(self, x, x_g=None):
        return jnp.array([x[0, 0], x[1, 1]])

    def convert_x0(self, x_0, x_g=None):
        return self.state_to_vector(x_0, x_g)

    def state(self, x):
        return x

    def delta_x(self, x, x_new):
        return x_new - x

    def linearize_dynamics(
        self, x: jnp.ndarray, u: jnp.ndarray, u_ref: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Jacobians f_x, f_u of one step of the dynamics (autodiff)."""
        f_x = jacfwd(self.dyn, argnums=0)(x, u, u_ref)
        f_u = jacfwd(self.dyn, argnums=1)(x, u, u_ref)
        return f_x, f_u

    def frame_unavailable(self):
        "Reason why the Riccati frame cannot be used or None."
        return "model without frame"

    def frame_block(self) -> bool:
        """True: block frame diag(Psi^U_k, I) of the derivative models."""
        return False

    def frame_derivatives(self, x_traj, u_traj):
        """f_u (or the coupling B) in the frame and W_k."""
        raise NotImplementedError()

    def frame_rotate(self, v, W):
        """Vectors into the frame."""
        raise NotImplementedError()

    def frame_to_state(self, K_frame, W):
        """Gains from the frame back to the state coordinates."""
        raise NotImplementedError()

    def _post_unflatten(self):
        pass  # hook of PyTreeMixin, nothing to restore here


class DerivativeModel:
    def omega(self, x):
        return x[self.n_dim_iso : self.n_dim_iso + self.n_w]

    def convert_x0(self, U_0, x_g=None):
        return jnp.concatenate((self.state_to_vector(U_0, x_g), jnp.zeros(self.n_w)))

    def dyn_w(self, w, u):
        return w + self.dt * u

    def dyn_total(self, x, u, u_ref=None):
        """U_{k+1} = dyn_U(U_k, w_k) and w_{k+1} = dyn_w(w_k, u_k)."""
        U = self.vector_to_state(x[: self.n_dim_iso])
        w = self.omega(x)
        state_kp1 = self.state_to_vector(self.dyn_U(U, w, w))
        return jnp.concatenate((state_kp1, self.dyn_w(w, u)))

    def linearize_dynamics(self, x, u, u_ref):
        """Block f_x = [[A, B], [0, I]], f_u = [[0], [dt I]] from the parent's analytic linearization at w."""
        w = self.omega(x)
        dyn_U_dU, dyn_U_dw = super().linearize_dynamics(x[: self.n_dim_iso], w, w)

        f_x = jnp.zeros((self.n_x + self.n_w, self.n_x + self.n_w))
        f_x = f_x.at[0 : self.n_x, 0 : self.n_x].set(dyn_U_dU)
        f_x = f_x.at[0 : self.n_x, self.n_x : self.n_x + self.n_w].set(dyn_U_dw)
        f_x = f_x.at[self.n_x : self.n_x + self.n_w, 0 : self.n_x].set(
            jnp.zeros((self.n_w, self.n_x))
        )
        f_x = f_x.at[
            self.n_x : self.n_x + self.n_w, self.n_x : self.n_x + self.n_w
        ].set(jnp.identity(self.n_w))

        f_u = jnp.zeros((self.n_x + self.n_w, self.n_u))
        f_u = f_u.at[0 : self.n_x, 0 : self.n_u].set(jnp.zeros((self.n_x, self.n_u)))
        f_u = f_u.at[self.n_x : self.n_x + self.n_w, 0 : self.n_u].set(
            jnp.identity(self.n_u) * self.dt
        )
        return f_x, f_u

    def delta_x(self, x_k, x_k_new):
        state_k, state_k_new = self.state(x_k), self.state(x_k_new)
        eta = super().delta_x(state_k, state_k_new)

        w_k, w_k_new = self.omega(x_k), self.omega(x_k_new)
        xi = w_k_new - w_k

        return jnp.concatenate((eta, xi))

    def frame_block(self) -> bool:
        """Block frame Psi_k = diag(Psi^U_k, I)"""
        return True

    def frame_derivatives(self, x_traj, u_traj):
        """Coupling B~_k = Psi^U_{k+1} B_k (N, n_x, n_w)
        of the frame dynamics f~_x = [[I, B~_k], [0, I]] and
        W_k (N, d, d). U_k and B_k = d(U block)/dw (f_u of the parent model)
        depend on the amplitudes w_k = omega(x_k), not on the input u = dw/dt:
        the parent's frame derivatives at the U part of x_k and at w_k."""
        return super().frame_derivatives(
            x_traj[:, : self.n_dim_iso], jax.vmap(self.omega)(x_traj)
        )

    def frame_f_u(self) -> jnp.ndarray:
        """f_u = [[0], [dt I]] (n_x + n_w, n_u).
        Without a U block it is the same in the frame."""
        return jnp.concatenate(
            (jnp.zeros((self.n_x, self.n_u)), self.dt * jnp.identity(self.n_u))
        )

    def frame_to_state(self, K_frame, W):
        """K_k = K~_k Psi_k:
        the parent's map on the U columns, the w columns unchanged.
        K_frame (N, n_u, n_x + n_w)."""
        K_U = super().frame_to_state(K_frame[..., : self.n_x], W)
        return jnp.concatenate((K_U, K_frame[..., self.n_x :]), axis=-1)

    def frame_rotate(self, v, W):
        """The parent's frame_rotate on the U part of v (N, n_x + n_w),
        the w part unchanged."""
        v_U = super().frame_rotate(v[:, : self.n_x], W)
        return jnp.concatenate((v_U, v[:, self.n_x :]), axis=-1)

    def _init_derivative_channel(self):
        self.n_w = self.n_u
        self.dyn = self.dyn_total

    def _post_unflatten(self):
        super()._post_unflatten()
        self._init_derivative_channel()


class QuantumModelBase(ModelBase):
    _leaf_fields = ("operator_basis", "H0", "Hd")
    _aux_fields = (
        "n_qubits",
        "n_levels",
        "rabi0",
        "alpha0",
        "alpha1",
        "j01",
        "Delta_10",
        "model_type",
        "dense",
        "n_dim",
        "n_dim_iso",
        "u_labels",
    )

    def __init__(
        self,
        dt: float,
        n_qubits: int,
        n_levels: int,
        rabi0: float,
        alpha0: float,
        alpha1: float,
        j01: float,
        model_type: str,
        time_direction: str,
        name: str = "quantum_model",
        hilbertspace=None,
        dense: bool = False,
    ):
        super().__init__(
            dt,
            time_direction,
            name,
        )
        self.n_qubits = n_qubits
        self.n_levels = n_levels
        self.rabi0 = rabi0
        self.alpha0 = alpha0
        self.alpha1 = alpha1
        self.j01 = j01
        self.Delta_10 = 4.8151 - 4.7219

        self.model_type = model_type
        self.dense = dense

        self.n_dim = hilbertspace.n_dim
        self.n_dim_iso = hilbertspace.n_dim_iso
        self.operator_basis = hilbertspace.operator_basis

        self.control_basis, u_labels = hilbertspace.get_control_config(model_type)
        self.u_labels = tuple(u_labels)

        self.n_x = hilbertspace.n_dim_special_group
        self.n_u = len(self.control_basis)

        self.H0 = jnp.zeros_like(self.operator_basis[0])

        if self.model_type == "ryd":
            self.H0 = jnp.zeros_like(self.operator_basis[0])
            for H0_i in hilbertspace.operator_basis_0_ryd:
                self.H0 += 1.0 * H0_i

        elif self.model_type == "ibm":
            if self.n_qubits == 1 and self.n_levels == 2:
                self.H0 = jnp.zeros_like(self.operator_basis[0])
            elif self.n_qubits == 1 and self.n_levels == 3:
                self.H0 = jnp.pi * self.alpha0 * hilbertspace.quad
            elif self.n_qubits == 2 and self.n_levels == 2:
                self.H0 = (
                    2.0
                    * jnp.pi
                    * (
                        self.Delta_10 * hilbertspace.IN
                        + self.j01 * (hilbertspace.AdA + hilbertspace.AAd)
                    )
                )
            elif self.n_qubits == 2 and self.n_levels == 3:
                self.H0 = 2.0 * jnp.pi * (
                    self.Delta_10 * hilbertspace.IN
                    + self.j01 * (hilbertspace.AdA + hilbertspace.AAd)
                ) + jnp.pi * (
                    self.alpha0 * hilbertspace.QI + self.alpha1 * hilbertspace.IQ
                )
            else:
                raise ValueError(
                    f"H0 not defined for ibm model with n_qubits {self.n_qubits} and n_levels {self.n_levels}"
                )

        self.Hd_factor = jnp.pi * self.rabi0
        self.Hd_vec = self.Hd_factor * jnp.ones(self.n_u)

        self.Hd = jnp.einsum("ijk, i -> ijk", self.control_basis, self.Hd_vec)

    def state_to_vector(self, x, x_g=None):
        return matrix_to_iso(x, self.n_dim_iso)

    def vector_to_state(self, x, x_g=None):
        return iso_to_matrix(x, self.n_dim_iso)

    def dyn_U(self, U_k, u_k, u_ref):
        H = self.H0 + jnp.einsum("ijk, i -> jk", self.Hd, u_k)
        exp_xi = expm_jax(1.0j * self.dt * H)
        if self.time_direction == "backward":
            U_kp1 = U_k @ exp_xi  ## classical order
        else:
            U_kp1 = exp_xi @ U_k  ## quantum order
        return U_kp1

    def _post_unflatten(self):
        super()._post_unflatten()
        self.hilbertspace = None
        self.Hd_factor = jnp.pi * self.rabi0
        self.Hd_vec = self.Hd_factor * jnp.ones(self.n_u)
