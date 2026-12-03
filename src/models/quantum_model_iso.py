import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm as jax_expm
from jax.tree_util import register_pytree_node_class

from src.models.model_base import DerivativeModel, QuantumModelBase
from src.utils.qmath import dexpm_mats, fidelity


@register_pytree_node_class
class QModelISO(QuantumModelBase):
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
        name="quantum_model_iso",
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
        self.n_x = self.n_dim_iso

        self.dyn = self.dyn_iso

    def convert_x0(self, x_0: jnp.ndarray, x_g: jnp.ndarray = None):
        return self.state_to_vector(x_0, x_g)

    def infidelity(self, x_N: jnp.ndarray, x_g: jnp.ndarray) -> jnp.ndarray:
        U_N = self.vector_to_state(self.state(x_N))
        U_g = self.state(x_g)
        return 1 - fidelity(U_N, U_g)

    def dyn_iso(
        self, x: jnp.ndarray, u: jnp.ndarray, u_ref: jnp.ndarray = None
    ) -> jnp.ndarray:
        U = self.vector_to_state(x)
        U_kp1 = self.dyn_U(U, u, u_ref)
        x_kp1 = self.state_to_vector(U_kp1)
        return x_kp1

    def linearize_dynamics(
        self, x: jnp.ndarray, u: jnp.ndarray, u_ref: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """f_x, f_u of dyn_iso without autodiff.

        iso is always forward: U_kp1 = E U_k with E = expm(i dt H) is linear in U_k:
        with E = P + i Q and the iso vector [Re U, Im U] (row-major),
        f_x = [[P x I, -Q x I], [Q x I, P x I]].
        f_u: dE/du_j from the eigendecomposition dt H = V lam V^H (Daleckii-Krein),
        V [(V^H C_j V) * G] V^H with C_j = i dt Hd_j and
        G_ab = e^{i lam_b} phi(i (lam_a - lam_b)), phi(z) = (e^z - 1) / z.
        """
        return self._linearize_dynamics_analytical(x, u, u_ref)

    def _linearize_dynamics_analytical(
        self, x: jnp.ndarray, u: jnp.ndarray, u_ref: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """f_x = R(E), E = expm(i dt H) (left multiplication by E on the iso
        vector), and f_u (n_x, n_u)."""
        d = self.n_dim
        h = d * d
        U = (x[:h] + 1j * x[h:]).reshape(d, d)  # iso_to_matrix
        X = self.dt * (self.H0 + jnp.einsum("ijk, i -> jk", self.Hd, u))
        E = jax_expm(1.0j * X)  # as dyn_U
        dU = dexpm_mats(X, 1j * self.dt * self.Hd) @ U[None]
        f_u = jnp.concatenate(
            (jnp.real(dU).reshape(-1, h), jnp.imag(dU).reshape(-1, h)), axis=1
        ).T
        P, Q = jnp.real(E), jnp.imag(E)
        I = jnp.identity(self.n_dim)
        A, B = jnp.kron(P, I), jnp.kron(Q, I)
        f_x = jnp.block([[A, -B], [B, A]])
        return f_x, f_u

    def frame_unavailable(self):
        """Reason why the Riccati frame cannot be used or None."""
        if self.time_direction != "forward":
            return "iso frame only for forward time direction"
        return None

    def frame_derivatives(self, x_traj, u_traj):
        """f_u in the Riccati frame with E_k for U_k:
        f_x = R(E_k) (left multiplication by E_k on the iso vector)
        is orthogonal and R(A) R(B) = R(AB),
        so with W_N = I, W_k = W_{k+1} E_k the frame is Psi_k = R(W_k):
        f_u_frame[k] = R(W_{k+1}) f_u[k] = iso(W_{k+1} dE_j U_k).
        Returns f_u_frame (N, n_x, n_u) and W (N, d, d) for frame_to_state."""
        d = self.n_dim
        h = d * d

        def step(xu):
            x, u = xu
            X = self.dt * (self.H0 + jnp.einsum("ijk, i -> jk", self.Hd, u))
            U = (x[:h] + 1j * x[h:]).reshape(d, d)
            return jax_expm(1.0j * X), dexpm_mats(X, 1j * self.dt * self.Hd) @ U[None]

        E, dU = jax.lax.map(step, (x_traj, u_traj))
        # W_next[k] = W_{k+1} = E_{N-1} ... E_{k+1} (I for the last step)
        _, W_next = jax.lax.scan(
            lambda W, E_k: (W @ E_k, W), jnp.identity(d, dtype=E.dtype), E, reverse=True
        )
        dU = W_next[:, None] @ dU  # (N, n_u, d, d)
        f_u = jnp.concatenate(
            (
                jnp.real(dU).reshape(*dU.shape[:2], h),
                jnp.imag(dU).reshape(*dU.shape[:2], h),
            ),
            axis=-1,
        )
        return jnp.swapaxes(f_u, 1, 2), W_next @ E

    def frame_rotate(self, v, W):
        """Iso vectors into the frame, v~_k = Psi_k v_k = iso(W_k mat(v_k))
        v (N, n_x), W (N, d, d) from frame_derivatives."""
        d = self.n_dim
        h = d * d
        M = W @ (v[:, :h] + 1j * v[:, h:]).reshape(-1, d, d)
        return jnp.concatenate(
            (jnp.real(M).reshape(-1, h), jnp.imag(M).reshape(-1, h)), axis=-1
        )

    def frame_to_state(self, K_frame, W):
        """Gains from the frame back to the iso coordinates:
        K_k = K_frame_k Psi_k, each row r -> R(W_k)^T r = iso(W_k^H mat(r)) (R orthogonal).
        K_frame (N, n_u, n_x), W (N, d, d) from frame_derivatives."""
        d = self.n_dim
        h = d * d
        M = (K_frame[..., :h] + 1j * K_frame[..., h:]).reshape(*K_frame.shape[:2], d, d)
        M = jnp.swapaxes(W, -1, -2).conj()[:, None] @ M
        return jnp.concatenate(
            (
                jnp.real(M).reshape(*M.shape[:2], h),
                jnp.imag(M).reshape(*M.shape[:2], h),
            ),
            axis=-1,
        )

    def _post_unflatten(self):
        super()._post_unflatten()
        self.n_x = self.n_dim_iso
        self.dyn = self.dyn_iso


@register_pytree_node_class
class QModelISOD(DerivativeModel, QModelISO):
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
        name="quantum_model_iso_d",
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
        return x[0 : self.n_dim_iso]
