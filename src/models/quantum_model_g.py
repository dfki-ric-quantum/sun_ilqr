import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm as jax_expm
from jax.tree_util import register_pytree_node_class

from src.models.model_base import DerivativeModel, QuantumModelBase
from src.utils.qmath import (
    Ad_U_m_dense,
    Ad_U_m_ggm,
    Ad_U_m_pauli,
    dexp_mats,
    fidelity,
    ggm_coords,
    ggm_mats,
    ggm_structure,
    iso_v_jax,
    pauli_coords,
    pauli_mats,
    pauli_structure,
)
from src.utils.qmath import eta_g as eta_g_fn


@register_pytree_node_class
class QModelg(QuantumModelBase):
    _leaf_fields = ("control_coords", "control_mats", "pauli", "ggm")

    def __init__(
        self,
        dt,
        n_qubits,
        n_levels,
        rabi0,
        alpha0: float = 0.0,
        alpha1: float = -0.3097,
        j01: float = 0.0020,
        model_type="2-local",
        time_direction="forward",
        name="quantum_model_g",
        hilbertspace=None,
        dense=False,
    ):
        super().__init__(
            dt,
            n_qubits,
            n_levels,
            rabi0,
            alpha0,
            alpha1,
            j01,
            model_type,
            time_direction,
            name,
            hilbertspace,
            dense,
        )

        self.dyn = self.dyn_U

        self.control_coords = jnp.stack(
            [iso_v_jax(b, self.operator_basis) for b in self.control_basis], axis=1
        )

        self.control_mats = jnp.einsum(
            "kab,kj->jab", self.operator_basis, self.control_coords
        )

        self.pauli = pauli_structure(self.operator_basis)

        self.ggm = (
            None if self.pauli is not None else ggm_structure(self.operator_basis)
        )

        if self.pauli is None and self.ggm is None:
            raise ValueError("operator basis is neither Pauli strings nor GGM")

    def coords(self, Y: jnp.ndarray) -> jnp.ndarray:
        """Basis coordinates: Dense, Pauli, or GGM."""
        if self.dense:
            return (
                jnp.real(jnp.einsum("kab,jba->kj", self.operator_basis, Y))
                / Y.shape[-1]
            )
        if self.pauli is not None:
            return pauli_coords(Y, *self.pauli)
        return ggm_coords(Y, self.ggm)

    def mats(self, C: jnp.ndarray) -> jnp.ndarray:
        """Inverse of coords: M_j = sum_c C[c, j] B_c (n, d, d) of coordinate
        columns C (n_x, n), Pauli or GGM basis (frame_to_state)."""
        if self.dense:
            return jnp.einsum("cj,cab->jab", C, self.operator_basis)
        if self.pauli is not None:
            return pauli_mats(C, *self.pauli)
        return ggm_mats(C, self.ggm)

    def convert_x0(self, U_0: jnp.ndarray, U_g: jnp.ndarray) -> jnp.ndarray:
        return jnp.array(U_0).astype(jnp.complex128)

    def eta_g(self, U_ref: jnp.ndarray, U_new: jnp.ndarray) -> jnp.ndarray:
        return eta_g_fn(U_ref, U_new)

    def delta_x(self, x: jnp.ndarray, x_new: jnp.ndarray) -> jnp.ndarray:
        eta = self.eta_g(x, x_new)
        return self.coords(eta[None])[:, 0]

    def infidelity(self, x_N: jnp.ndarray, x_g: jnp.ndarray) -> jnp.ndarray:
        return 1 - fidelity(self.state(x_N), x_g)

    def linearize_dynamics(
        self, x: jnp.ndarray, u: jnp.ndarray, u_ref: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        return self._linearize_dynamics_analytical(x, u, u_ref)

    def _linearize_dynamics_analytical(
        self, x: jnp.ndarray, u: jnp.ndarray, u_ref: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:

        H = self.H0 + jnp.einsum("ijk, i -> jk", self.Hd, u)
        U = jax_expm(-1j * self.dt * H)

        if self.dense:
            f_x = Ad_U_m_dense(U, self.operator_basis)
        elif self.pauli is not None:
            f_x = Ad_U_m_pauli(U, *self.pauli)
        else:
            f_x = Ad_U_m_ggm(U, self.ggm)

        f_u = (
            self.dt
            * self.Hd_factor
            * self.coords(dexp_mats(self.dt * H, self.control_mats))
        )

        return f_x, f_u

    def frame_unavailable(self):
        """Reason why the Riccati frame cannot be used or None."""
        if self.n_x != self.operator_basis.shape[0]:
            return "state is not the algebra coordinates only"
        return None

    def frame_derivatives(self, x_traj, u_traj):
        """f_u in the Riccati frame:
        f_x = Ad_{U_k} is orthogonal and Ad_A Ad_B = Ad_{AB},
        so with W_N = I, W_k = W_{k+1} U_k:
        f_x_frame = Id and f_u_frame[k] = Ad_{W_{k+1}} f_u[k]
        (the dexp matrices conjugated with W_{k+1}, then projected.
        x_traj not needed.
        Returns f_u_frame (N, n_x, n_u) and W (N, d, d) for frame_to_state."""
        n_u = self.control_mats.shape[0]

        def step(u):
            H = self.H0 + jnp.einsum("ijk, i -> jk", self.Hd, u)
            return jax_expm(-1j * self.dt * H), dexp_mats(
                self.dt * H, self.control_mats
            )

        U, Y = jax.lax.map(step, u_traj)
        # W_next[k] = W_{k+1} = U_{N-1} ... U_{k+1} (I for the last step)
        _, W_next = jax.lax.scan(
            lambda W, U_k: (W @ U_k, W),
            jnp.identity(U.shape[-1], dtype=U.dtype),
            U,
            reverse=True,
        )
        Y = W_next[:, None] @ Y @ jnp.swapaxes(W_next, -1, -2).conj()[:, None]
        n_steps, d = Y.shape[0], Y.shape[-1]
        f_u = self.coords(Y.reshape(n_steps * n_u, d, d))
        f_u = self.dt * self.Hd_factor * f_u.reshape(-1, n_steps, n_u)
        return jnp.transpose(f_u, (1, 0, 2)), W_next @ U

    def frame_rotate(self, v, W):
        """State-coordinate vectors into the frame,
        v~_k = Psi_k v_k = Ad_{W_k} v_k.
        v (N, n_x), W (N, d, d) from frame_derivatives; O(N d^3)."""
        M = self.mats(v.T)
        return self.coords(W @ M @ jnp.swapaxes(W, -1, -2).conj()).T

    def frame_to_state(self, K_frame, W):
        """Gains from the frame back to the state coordinates:
        K_k = K_frame_k Psi_k, i.e. each row r -> Ad_{W_k^H} r (Psi orthogonal).
        K_frame (N, n_u, n_x), W (N, d, d) from frame_derivatives."""
        n_steps, n_u, n_x = K_frame.shape
        M = self.mats(K_frame.reshape(n_steps * n_u, n_x).T)
        M = M.reshape(n_steps, n_u, *M.shape[1:])
        M = jnp.swapaxes(W, -1, -2).conj()[:, None] @ M @ W[:, None]
        K = self.coords(M.reshape(n_steps * n_u, *M.shape[2:]))
        return jnp.transpose(K.reshape(n_x, n_steps, n_u), (1, 2, 0))

    def _post_unflatten(self):
        super()._post_unflatten()
        self.dyn = self.dyn_U


@register_pytree_node_class
class QModelgD(DerivativeModel, QModelg):
    def __init__(
        self,
        dt,
        n_qubits,
        n_levels,
        rabi0,
        alpha0: float = 0.0,
        alpha1: float = -0.3097,
        j01: float = 0.0020,
        model_type="2-local",
        time_direction="forward",
        name="quantum_model_g_d",
        hilbertspace=None,
        dense=False,
    ):
        super().__init__(
            dt,
            n_qubits,
            n_levels,
            rabi0,
            alpha0,
            alpha1,
            j01,
            model_type,
            time_direction,
            name,
            hilbertspace,
            dense,
        )
        self._init_derivative_channel()

    def state(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.vector_to_state(x[0 : self.n_dim_iso])
