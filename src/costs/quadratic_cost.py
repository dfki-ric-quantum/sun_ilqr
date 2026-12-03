from dataclasses import dataclass

from jax import numpy as jnp
from jax.tree_util import register_pytree_node_class

from src.costs.cost_base import DerivativeCost, TermBasedCost
from src.utils.qmath import eta_g as eta_g_fn
from src.utils.qmath import iso_v_jax, matrix_to_iso


@dataclass(frozen=True)
class _MatrixToIso:
    """QuantumModelBase.state_to_vector as a static field."""

    n_dim_iso: int

    def __call__(self, x, x_g=None):
        return matrix_to_iso(x, self.n_dim_iso)


@register_pytree_node_class
class QuadraticCost(TermBasedCost):
    _aux_fields = ("state_to_vector_fn",)

    def __init__(self, Qu_r, Qx_r, Qx_f, Gu_r, Gx_f, model=None, name="qudratic"):
        super().__init__(Qu_r, Qx_r, Qx_f, Gu_r, Gx_f, model, name)
        self.state_to_vector_fn = _MatrixToIso(model.n_dim_iso)

    def _state_diff(self, x: jnp.ndarray, G: jnp.ndarray) -> jnp.ndarray:
        return x - self.state_to_vector_fn(G)


@register_pytree_node_class
class QuadraticCostD(DerivativeCost, QuadraticCost):
    _leaf_fields = ("Qw_r", "Qw_f", "Gw_r", "Gw_f")
    _aux_fields = ("state_fn", "omega_fn")

    def __init__(
        self,
        Qu_r,
        Qw_r,
        Qx_r,
        Qw_f,
        Qx_f,
        Gu_r,
        Gw_f,
        Gx_f,
        model=None,
        name="qudratic_d",
    ):
        super().__init__(Qu_r, Qx_r, Qx_f, Gu_r, Gx_f, model, name)
        self._init_derivative_channel(model, Qw_r, Qw_f, Gw_f)


@register_pytree_node_class
class QuadraticCostPhaseInv(QuadraticCost):
    """QuadraticCost independent of the global phase:
    the target is aligned to the phase of the current U,
    G_theta = e^{i theta} G with theta = arg tr(G^H U).
    The cost is then min_phi 1/2 Q ||U - e^{i phi} G||^2 = Q (d - |tr(G^H U)|) (Q = c I),
    the gradient Q (x - vec G_theta) is exact
    (theta is optimal, so its derivative drops out)
    and the Hessian Q is the Gauss-Newton one
    (the curvature along the global phase, where the cost is flat, is not removed).
    Every e^{i phi} G has cost 0; with det U fixed by the dynamics (det U_T = e^{i T tr H0})
    the plain QuadraticCost had a floor 2d(1 - cos phi*) at the reachable gate
    e^{i phi*} G. For tr(G^H U) = 0 (e.g. U = I, G = iX) theta = 0, the plain cost."""

    def _state_diff(self, x: jnp.ndarray, G: jnp.ndarray) -> jnp.ndarray:
        g = self.state_to_vector_fn(G)  # [Re G, Im G], as x
        h = g.shape[0] // 2
        re = g[:h] @ x[:h] + g[h:] @ x[h:]  # tr(G^H U) from the iso vectors
        im = g[:h] @ x[h:] - g[h:] @ x[:h]
        r = jnp.sqrt(re**2 + im**2)
        ok = r > 1e-12
        a = jnp.where(ok, re / jnp.where(ok, r, 1.0), 1.0)  # e^{i theta} = a + i b
        b = jnp.where(ok, im / jnp.where(ok, r, 1.0), 0.0)
        g_theta = jnp.concatenate((a * g[:h] - b * g[h:], a * g[h:] + b * g[:h]))
        return x - g_theta


@register_pytree_node_class
class QuadraticCostPhaseInvD(DerivativeCost, QuadraticCostPhaseInv):
    """QuadraticCostD with the phase-independent state term of
    QuadraticCostPhaseInv (cost "quadratic_phase_inv_d")."""

    _leaf_fields = ("Qw_r", "Qw_f", "Gw_r", "Gw_f")
    _aux_fields = ("state_fn", "omega_fn")

    def __init__(
        self,
        Qu_r,
        Qw_r,
        Qx_r,
        Qw_f,
        Qx_f,
        Gu_r,
        Gw_f,
        Gx_f,
        model=None,
        name="quadratic_phase_inv_d",
    ):
        super().__init__(Qu_r, Qx_r, Qx_f, Gu_r, Gx_f, model, name)
        self._init_derivative_channel(model, Qw_r, Qw_f, Gw_f)


@register_pytree_node_class
class QuadraticCostg(TermBasedCost):
    _leaf_fields = ("operator_basis",)
    _aux_fields = ("eta_g_fn",)

    def __init__(
        self,
        Qu_r,
        Qx_r,
        Qx_f,
        Gu_r,
        Gx_f,
        model=None,
        name="qudratic_g",
    ):
        super().__init__(Qu_r, Qx_r, Qx_f, Gu_r, Gx_f, model, name)
        self.operator_basis = model.operator_basis
        self.eta_g_fn = eta_g_fn

    def _state_diff(self, x: jnp.ndarray, G: jnp.ndarray) -> jnp.ndarray:
        return -iso_v_jax(self.eta_g_fn(x, G), self.operator_basis)


@register_pytree_node_class
class QuadraticCostgD(DerivativeCost, QuadraticCostg):
    state_to_matrix = True
    _leaf_fields = ("Qw_r", "Qw_f", "Gw_r", "Gw_f", "operator_basis")
    _aux_fields = ("state_fn", "omega_fn")

    def __init__(
        self,
        Qu_r,
        Qw_r,
        Qx_r,
        Qw_f,
        Qx_f,
        Gu_r,
        Gw_f,
        Gx_f,
        model=None,
        name="qudratic_g_d",
    ):
        super().__init__(Qu_r, Qx_r, Qx_f, Gu_r, Gx_f, model, name)
        self._init_derivative_channel(model, Qw_r, Qw_f, Gw_f)
