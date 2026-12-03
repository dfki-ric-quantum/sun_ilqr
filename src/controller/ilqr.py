import ctypes

import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_pytree_node_class

from src.controller.controller_base import ControllerBase, Trajectory
from src.utils.utils_pytree import PyTreeMixin


def glibc_controls(n_ctrls, u_labels, u_0, time_direction, derivative=True):
    """Initial controls of the C++ code.
    Control order: (XI, YI, IX, IY) for 2 qubits, (X, Y) for 1 qubit.
    The Y drives are negated because of exp(+i dt H) convention,
    so the same physical pulse has mirrored Y amplitudes (see gates xz_conj, ixl3_conj).
    """
    cpp_orders = (["X_0", "Y_0", "X_1", "Y_1"], ["X", "Y"])
    cpp_order = next((o for o in cpp_orders if sorted(o) == sorted(u_labels)), None)
    if cpp_order is None:
        raise NotImplementedError(
            f"glibc controls only for IBM 1 and 2 qubits, not {u_labels}"
        )
    libc = ctypes.CDLL("libc.so.6")
    libc.srand(1)
    rand_max = 2147483647
    u_cpp = (
        np.array(
            [
                [2.0 * libc.rand() / rand_max - 1.0 for _ in cpp_order]
                for _ in range(n_ctrls)
            ]
        )
        * u_0
    )
    u = np.stack(
        [
            u_cpp[:, cpp_order.index(label)] * (-1.0 if label.startswith("Y") else 1.0)
            for label in u_labels
        ],
        axis=1,
    )
    if time_direction == "backward":
        # For _d models (derivative=True, u = dw/dt) also negate,
        # a derivative changes sign under time reversal.
        u = u[::-1]
        if derivative:
            u = -u
    return jnp.asarray(u)


def value_hessian_update(V_xx, Q_ux, K, Q_uu):
    """V_xx + Q_ux^T K + K^T Q_ux + K^T Q_uu K as one rank-2 n_u update
    V_xx + L M L^T with L = [Q_ux^T, K^T] (n_x x 2 n_u), M = [[0, I], [I, Q_uu]]:
    one product and one pass over V_xx instead of three."""
    n_u = K.shape[0]
    L = jnp.concatenate((Q_ux.T, K.T), axis=1)
    Z, I = jnp.zeros((n_u, n_u)), jnp.eye(n_u)
    M = jnp.block([[Z, I], [I, Q_uu]])
    return V_xx + (L @ M) @ L.T


@jax.jit
def quu_invertible(matrix: jnp.ndarray, min_lambda: float = 1e-5) -> jnp.ndarray:
    # symmetric Q_uu (symmetrised by the sweeps): use eigvalsh
    min_eig = jnp.min(jnp.abs(jnp.linalg.eigvalsh(matrix)))
    return jnp.logical_not(min_eig < min_lambda)


@jax.jit
def print_iter(count_, running_cost, final_cost, rho, alpha, infid):
    jax.debug.print(
        "{:02d}: ({:.3E}/{:.3E}), {:.3E}, {:.3E}, {:.3E}",
        count_,
        running_cost,
        final_cost,
        rho,
        alpha,
        infid,
    )


@register_pytree_node_class
class iLQR(PyTreeMixin, ControllerBase):
    _leaf_fields = ("model", "cost", "key", "start_gate", "end_gate", "x0")
    _aux_fields = (
        "N",
        "N_ctrls",
        "max_iter",
        "max_iter_inverse",
        "max_iter_linesearch",
        "break_infid",
        "verbose",
        "time_direction",
        "alpha_default",
        "alpha_change",
        "rho_default",
        "rho_min",
        "rho_max",
        "rho_increase",
        "rho_decrease",
        "state_regu",
        "small_value_Quu",
        "norm_cost_accept_min",
        "rho_schedule",
        "rho_init",
        "rho_init_tau",
        "riccati_frame",
        "frame_block",
        "running_x_zero",
    )

    def __init__(
        self,
        model,
        cost,
        N,
        max_iter,
        max_iter_inverse,
        max_iter_linesearch,
        start_gate,
        end_gate,
        break_infid=1e-16,
        time_direction="forward",
        ddp=False,
        verbose=0,
        debug=None,
        seed=0,
        rho_schedule="alpha",
        state_regu=True,
        rho_init="default",
        rho_init_tau=1e-3,  # textbook LM value (Madsen, Nielsen, Tingleff)
        riccati_frame=False,
    ):
        super().__init__(N)
        self.model = model
        self.cost = cost
        if ddp:
            raise NotImplementedError(
                "ddp=True (second-order dynamics, DDP) is not implemented"
            )
        if debug not in (None, "None"):
            raise NotImplementedError(f"debug={debug!r} is not implemented")
        self.alpha_default = 1.0
        self.alpha_change = 0.5
        self.rho_default = 1e-9
        self.rho_min = 1e-16
        self.rho_max = 1e16
        self.rho_increase = 10.0
        self.rho_decrease = 0.1

        # True: regularise the next state, Q_uu + rho f_u^T f_u and Q_ux +
        # rho f_u^T f_x (Tassa 2012).
        # False: Q_uu + rho I (Levenberg-Marquardt),
        self.state_regu = state_regu

        # Start value of rho.
        # "default": rho_default.
        # "lm": tau * max diag(Q_uu) of the start trajectory
        # (Levenberg-Marquardt start value, tau = 1e-3:
        self.rho_init = rho_init
        self.rho_init_tau = rho_init_tau

        self.frame_block = bool(model.frame_block())
        # True: Riccati frame, if _frame_conditions hold
        # otherwise the standard sweep
        self.riccati_frame = riccati_frame and self._frame_conditions()

        # l_x, l_xx, l_ux identically zero (Qx_r = 0): not stacked in
        self.running_x_zero = bool(getattr(cost, "running_x_zero", lambda: False)())

        self.small_value_Quu = 1e-9
        self.N_ctrls = int(N) - 1
        self.max_iter = max_iter
        self.max_iter_inverse = max_iter_inverse
        self.max_iter_linesearch = max_iter_linesearch
        self.norm_cost_accept_min = 0.1

        # "alpha": rho from the accepted step size
        # "nielsen": Levenberg-Marquardt with Nielsen's continuous rho update
        if rho_schedule not in ("alpha", "nielsen"):
            raise ValueError(
                f"rho_schedule={rho_schedule!r}, expected 'alpha' or 'nielsen'"
            )
        self.rho_schedule = rho_schedule
        self.break_infid = break_infid
        self.verbose = verbose
        self.start_gate = start_gate
        self.end_gate = end_gate
        self.x0 = None
        self.time_direction = time_direction

        self.key = jax.random.key(seed)

        if self.verbose > 0:
            print("time_direction:", self.time_direction)
            print(
                "U_start det: ", jnp.linalg.det(self.start_gate), "\n", self.start_gate
            )
            print("U_goal det: ", jnp.linalg.det(self.cost.Gx_f), "\n", self.cost.Gx_f)

    def get_starting_trajectory(self, u_type, u_0, x_0):

        if u_type == "const":
            u0_traj = jnp.full((self.N_ctrls, self.model.n_u), u_0, dtype=float)

        elif u_type == "rnd_id":
            # Identical to geope's start for the same seed
            keys = jax.random.split(self.key, self.N_ctrls)
            u0_traj = jnp.stack(
                [
                    jax.random.uniform(
                        k, shape=(self.model.n_u,), minval=-u_0, maxval=u_0
                    )
                    for k in keys
                ]
            )
            if self.model.time_direction == "backward":
                u0_traj = u0_traj[::-1]
                if self.model.n_w > 0:
                    u0_traj = -u0_traj

        elif u_type == "glibc":
            # Start amplitudes from C++ code
            u0_traj = glibc_controls(
                self.N_ctrls,
                self.model.u_labels,
                u_0,
                self.model.time_direction,
                self.model.n_w > 0,
            )

        else:
            raise ValueError(
                f"get_starting_controls not implemented in u_type {u_type}."
            )

        self.x0 = self.model.convert_x0(self.start_gate, self.end_gate)

        xNone_traj = jnp.asarray([self.x0] * self.N)
        none_traj = Trajectory(xNone_traj, u0_traj, 0.0, 0.0)

        KNone_traj = jnp.zeros(
            (self.N_ctrls, self.model.n_u, self.model.n_x + self.model.n_w)
        )
        kNone_traj = jnp.zeros((self.N_ctrls, self.model.n_u))
        Q_u_None_traj = jnp.zeros((self.N_ctrls, self.model.n_u))
        Q_uu_None_traj = jnp.zeros((self.N_ctrls, self.model.n_u, self.model.n_u))

        return self._initial_rollout(
            none_traj, KNone_traj, kNone_traj, Q_u_None_traj, Q_uu_None_traj
        )

    def _frame_conditions(self):
        """The Riccati frame is exact if f_x is orthogonal
        (model method frame_unavailable:
        Lie with a Pauli basis and state = algebra coordinates, or iso forward without w channel),
        the running state cost is c I, term-based cost with Qx_r = c I, c = 0 included.
        l_ux = 0: l_xx = c I is the same in every orthonormal frame, only l_x is rotated,
        and Q_uu + rho I (no state_regu).
        Riccati frame (derivative models): the same for the U block,
        the w and u terms and state_regu are unchanged by the frame."""
        reasons = []
        if self.model.frame_unavailable() is not None:
            reasons.append(self.model.frame_unavailable())
        Qx_r = getattr(self.cost, "Qx_r", None)
        if Qx_r is None or not hasattr(self.cost, "_running_state_term"):
            reasons.append("cost not term-based")
        elif not np.allclose(
            np.asarray(Qx_r), np.asarray(Qx_r)[0, 0] * np.eye(len(Qx_r))
        ):
            reasons.append("Qx_r not c I")
        if self.state_regu and not self.frame_block:
            reasons.append("state_regu")
        if reasons:
            print("riccati_frame not used (" + ", ".join(reasons) + "): standard sweep")
        return not reasons

    def _lm_rho_0(self, lin):
        # one Riccati sweep at rho = 0 on the linearisation of the start trajectory.
        # Called in iterative_compute's first iteration, so linearize is compiled once
        _, _, _, Q_uu_traj, _ = self.backward(lin, 0.0)
        diag = jnp.diagonal(Q_uu_traj, axis1=-2, axis2=-1)
        return self.rho_init_tau * jnp.max(diag)

    @jax.jit
    def _initial_rollout(self, none_traj, K_traj, k_traj, Q_u_traj, Q_uu_traj):
        # jitted, so the rollout of the start pulse is compiled once per configuration
        return self.evolve(
            none_traj, K_traj, k_traj, Q_u_traj, Q_uu_traj, self.alpha_default
        )

    def evolve(
        self,
        traj,
        K_traj,
        k_traj,
        Q_u_traj,
        Q_uu_traj,
        alpha,
    ):
        def scan_func(val, val_input):
            new_x_j, new_u_j, l_jm1, delta_V_jm1 = val
            x_j, u_j, K_j, k_j, Q_u_j, Q_uu_j = val_input
            k_delta = alpha * k_j
            delta_x_j = self.model.delta_x(x_j, new_x_j)
            K_delta = K_j @ delta_x_j
            delta_u_j = k_delta + K_delta
            if self.verbose == 2:
                jax.debug.print("k_delta {}\n{}", jnp.shape(k_delta), k_delta)
                jax.debug.print("K_delta {}\n{}", jnp.shape(K_delta), K_delta)

            new_u_j = u_j + delta_u_j
            new_x_jp1 = self.model.dyn(new_x_j, new_u_j, u_j)

            l_j = self.cost.running_cost(new_x_j, new_u_j)

            # https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=6386025
            # Eq. (12b)
            delta_V_j = alpha * k_j.T @ Q_u_j + alpha**2 / 2.0 * k_j.T @ Q_uu_j @ k_j

            if self.verbose >= 3:
                jax.debug.print("------------------------")
                jax.debug.print("u_j: {}", u_j)
                jax.debug.print("x_j: {}", x_j)
                jax.debug.print("delta_x_k: {}", self.model.delta_x(x_j, new_x_j))
                jax.debug.print("new_u_j: {}", new_u_j)
                jax.debug.print("new_x_jp1: {}", new_x_jp1)

            return (new_x_jp1, new_u_j, l_j + l_jm1, delta_V_j + delta_V_jm1), (
                new_x_jp1,
                new_u_j,
            )

        x_traj = traj.x_traj
        u_traj = traj.u_traj

        (last_x, _, last_l, last_delta_V), (new_x_traj, new_u_traj) = jax.lax.scan(
            scan_func,
            (self.x0, u_traj[0], 0.0, 0.0),
            (x_traj[:-1], u_traj, K_traj, k_traj, Q_u_traj, Q_uu_traj),
        )
        new_x_traj = jnp.concatenate([jnp.array([self.x0]), new_x_traj])

        V = self.cost.final_cost(last_x)

        return Trajectory(new_x_traj, new_u_traj, last_l, V), last_delta_V

    def decrease_rho(self, rho):
        return jnp.maximum(rho * self.rho_decrease, self.rho_min)

    def increase_rho(self, rho):
        return jnp.minimum(rho * self.rho_increase, self.rho_max)

    def regu_rho(self, rho, alpha):
        rho_small_alpha = jnp.where(alpha < 1e-2, self.increase_rho(rho), rho)
        return jnp.where(alpha >= 0.5, self.decrease_rho(rho), rho_small_alpha)

    def accept_step(self, new_traj, old_total_cost, delta_V):
        new_cost = new_traj.running_cost + new_traj.final_cost
        cost_diff = new_cost - old_total_cost
        is_not_finite = ~jnp.isfinite(new_cost)

        bool_cond = delta_V <= 0.0

        def true_case(delta_V):
            return cost_diff >= self.norm_cost_accept_min * delta_V

        def false_case(delta_V):
            # delta_V > 0: predicted increase, always reject
            return jnp.asarray(True)

        cond = jax.lax.cond(bool_cond, true_case, false_case, operand=delta_V)

        return cond | is_not_finite

    def linesearch(self, traj, K_traj, k_traj, Q_u_traj, Q_uu_traj, start=0):
        """Backtracking over alpha as fallback."""

        def body_func(val):
            line_count, _, alpha, delta_V_ = val
            new_alpha_ = self.alpha_change**line_count

            new_traj_, delta_V_ = self.evolve(
                traj,
                K_traj,
                k_traj,
                Q_u_traj,
                Q_uu_traj,
                new_alpha_,
            )

            return line_count + 1, new_traj_, new_alpha_, delta_V_

        def cond_func(val):
            line_count, new_traj, alpha, delta_V = val
            cond = (self.accept_step(new_traj, old_total_cost, delta_V)) & (
                line_count < start + self.max_iter_linesearch
            )
            return cond

        old_total_cost = traj.running_cost + traj.final_cost
        line_count, new_traj, new_alpha, delta_V_ = jax.lax.while_loop(
            cond_func,
            body_func,
            (start, traj, self.alpha_default, 0.0),
        )
        return new_traj, new_alpha, line_count - start

    def ratio_step(self, traj, rho, lin):
        """One iteration with the rho schedule "nielsen"
        (Nielsen 1999, IMM-REP-1999-05, Madsen, Nielsen, Tingleff 2004, Eq. 2.21).

        Raise rho (by nu = 2, doubled per further raise)
        while the full step (alpha = 1) fails the acceptance test,
        Accept the full step and set rho *= max(1/3, 1 - (2 r - 1)^3) with r = actual/predicted.
        If even the largest rho fails, fall back to the line search and regu_rho.
        Unlike the alpha schedule, a bad Newton direction is replaced by a more
        regularised one instead of only being shortened.
        """
        old_total_cost = traj.running_cost + traj.final_cost

        def full_step(rho_try):
            K_traj, k_traj, Q_u_traj, Q_uu_traj, bw_succes, new_rho = (
                self.backward_pass(lin, rho_try)
            )
            cand, delta_V = self.evolve(traj, K_traj, k_traj, Q_u_traj, Q_uu_traj, 1.0)
            full_ok = jnp.logical_not(self.accept_step(cand, old_total_cost, delta_V))
            return K_traj, k_traj, Q_u_traj, Q_uu_traj, new_rho, cand, delta_V, full_ok

        def cond_func(val):
            n_raise, nu, (*_, new_rho, cand, delta_V, full_ok) = val
            return (
                (n_raise < self.max_iter_inverse - 1)
                & jnp.logical_not(full_ok)
                & (new_rho < self.rho_max)
            )

        def body_func(val):
            n_raise, nu, (*_, new_rho, cand, delta_V, full_ok) = val
            rho_try = jnp.minimum(new_rho * nu, self.rho_max)
            return n_raise + 1, 2.0 * nu, full_step(rho_try)

        nu_0 = jnp.asarray(2.0, dtype=jnp.float64)
        (
            n_raise,
            _,
            (K_traj, k_traj, Q_u_traj, Q_uu_traj, new_rho, cand, delta_V, full_ok),
        ) = jax.lax.while_loop(cond_func, body_func, (0, nu_0, full_step(rho)))

        def accept_full(_):
            ratio = (cand.running_cost + cand.final_cost - old_total_cost) / delta_V
            factor = jnp.maximum(1.0 / 3.0, 1.0 - (2.0 * ratio - 1.0) ** 3)
            next_rho = jnp.where(
                delta_V < 0.0, jnp.maximum(new_rho * factor, self.rho_min), new_rho
            )
            return (
                cand,
                jnp.asarray(1.0, dtype=jnp.float64),
                jnp.asarray(1, dtype=jnp.int64),
                jnp.asarray(next_rho, dtype=jnp.float64),
            )

        def fallback(_):
            # start = 1: alpha = 1 with these gains already failed in full_step
            new_traj, alpha, line_count = self.linesearch(
                traj, K_traj, k_traj, Q_u_traj, Q_uu_traj, start=1
            )
            return (
                new_traj,
                jnp.asarray(alpha, dtype=jnp.float64),
                jnp.asarray(line_count, dtype=jnp.int64),
                jnp.asarray(self.regu_rho(new_rho, alpha), dtype=jnp.float64),
            )

        new_traj, alpha, line_count, next_rho = jax.lax.cond(
            full_ok, accept_full, fallback, None
        )
        return new_traj, alpha, line_count, new_rho, next_rho

    def linearize(self, traj):
        """Derivatives of dynamics and cost along traj.
        They do not depend on rho, so backward_pass and ratio_step compute them once per iteration
        and repeat only the Riccati sweep in backward when rho is raised."""
        x_traj, u_traj = traj.x_traj, traj.u_traj

        V = self.cost.final_cost(x_traj[-1])
        V_x, V_xx = self.cost._second_order_final_cost_approximation(x_traj[-1])

        if self.riccati_frame:
            f_u, W = self.model.frame_derivatives(x_traj[:-1], u_traj)
            l_x, l_u, l_ux, l_xx, l_uu = jax.lax.map(
                lambda xu: self.cost._second_order_running_cost_approximation(*xu),
                (x_traj[:-1], u_traj),
            )
            if self.cost.state_running:
                l_x = self.model.frame_rotate(l_x, W)
            if not self.frame_block:
                l_x = l_x if self.cost.state_running else None
                l_ux, l_xx = None, None
            return (V_x, V_xx), (f_u, (l_x, l_u, l_ux, l_xx, l_uu)), W

        if self.verbose == 2:
            jax.debug.print("x\n{}", x_traj[-1])
            jax.debug.print("V {}", V)
            jax.debug.print("V_x\n{}", V_x)
            # jax.debug.print("V_xx\n{}", V_xx)

        def lin_func(input_val):
            x_k, u_k = input_val
            f_x, f_u = self.model.linearize_dynamics(x_k, u_k, u_k)

            l_x, l_u, l_ux, l_xx, l_uu = (
                self.cost._second_order_running_cost_approximation(x_k, u_k)
            )
            if self.running_x_zero:  # zeros (n_x x n_x l_xx): not stacked
                l_x, l_ux, l_xx = None, None, None
            return (f_x, f_u), (l_x, l_u, l_ux, l_xx, l_uu)

        return (V_x, V_xx), jax.lax.map(lin_func, (x_traj[:-1], u_traj)), None

    def _q_terms_standard(self, V_x, V_xx, f, l):
        f_x, f_u = f
        l_x, l_u, l_ux, l_xx, l_uu = l

        if self.verbose == 3:  # 3
            jax.debug.print("l_x {}", l_x)
            jax.debug.print("l_u {}", l_u)
            jax.debug.print("l_xx {}", l_xx)
            jax.debug.print("l_uu {}", l_uu)
            jax.debug.print("l_ux {}", l_ux)
            jax.debug.print("f_x {}", f_x)
            jax.debug.print("f_u {}", f_u)

        Q_u = l_u + f_u.T @ V_x
        Q_uu = l_uu + f_u.T @ V_xx @ f_u
        Q_x = f_x.T @ V_x
        Q_xx = f_x.T @ V_xx @ f_x
        Q_ux = f_u.T @ V_xx @ f_x

        if not self.running_x_zero:
            Q_x, Q_xx, Q_ux = l_x + Q_x, l_xx + Q_xx, l_ux + Q_ux

        return Q_x, Q_u, Q_xx, Q_uu, Q_ux, (f_u.T @ f_x, f_u.T @ f_u)

    def _q_terms_frame(self, V_x, V_xx, f_u, l):
        """Riccati frame Psi_k
        (Lie: Ad_{W_k}, iso: left multiplication by W_k),
        under _frame_conditions."""
        l_x, l_u, _, _, l_uu = l

        Q_u = l_u + f_u.T @ V_x
        Q_ux = (V_xx @ f_u).T  # f~_u^T V~ (V~ symmetric)
        Q_uu = l_uu + Q_ux @ f_u
        if l_x is None:
            return V_x, Q_u, V_xx, Q_uu, Q_ux, None
        # Q_x, Q_xx: + l~_x, + c I for a running state cost
        c = self.cost.Qx_r[0, 0]
        Q_xx = V_xx.at[jnp.diag_indices(V_xx.shape[0])].add(c)

        return V_x + l_x, Q_u, Q_xx, Q_uu, Q_ux, None

    def _q_terms_frame_block(self, V_x, V_xx, B, l):
        """Riccati sweep in the block frame Psi_k = diag(Ad_{W_k}, I)
        of the derivative models, state [U coordinates (n_x), w (n_w)]."""
        l_x, l_u, l_ux, l_xx, l_uu = l
        f_u = self.model.frame_f_u()
        n_x = B.shape[0]
        VF = V_xx.at[:, n_x:].add(V_xx[:, :n_x] @ B)  # V~ f~_x

        Q_x = l_x + V_x.at[n_x:].add(B.T @ V_x[:n_x])  # f~_x^T V~_x
        Q_xx = l_xx + VF.at[n_x:].add(B.T @ VF[:n_x])  # f~_x^T V~ f~_x
        Q_ux = l_ux + f_u.T @ VF
        Q_u = l_u + f_u.T @ V_x
        Q_uu = l_uu + f_u.T @ V_xx @ f_u

        # f~_u^T f~_x = f_u^T + [0, f_u[U]^T B~]
        fuT_fx = f_u.T.at[:, n_x:].add(f_u[:n_x].T @ B)

        return Q_x, Q_u, Q_xx, Q_uu, Q_ux, (fuT_fx, f_u.T @ f_u)

    def backward(self, lin, rho):
        """Riccati sweep on the derivatives from linearize."""
        (V_x, V_xx), steps, W = lin
        if self.riccati_frame and self.frame_block:
            q_terms = self._q_terms_frame_block
        elif self.riccati_frame:
            q_terms = self._q_terms_frame
        else:
            q_terms = self._q_terms_standard

        def scan_func(val, step):
            V_x, V_xx = val
            Q_x, Q_u, Q_xx, Q_uu, Q_ux, regu = q_terms(V_x, V_xx, *step)

            if self.state_regu:
                fuT_fx, fuT_fu = regu
                Q_ux_reg = Q_ux + rho * fuT_fx
                Q_uu_reg = Q_uu + rho * fuT_fu
            else:
                Q_ux_reg = Q_ux
                Q_uu_reg = Q_uu + rho * jnp.eye(self.model.n_u)

            # symmetric up to rounding
            Q_uu_reg = 0.5 * (Q_uu_reg + Q_uu_reg.T)
            bw_succes = quu_invertible(Q_uu_reg, min_lambda=self.small_value_Quu)

            if self.verbose == 4:
                jax.debug.print("Q_uu {}", Q_uu_reg)
                jax.debug.print("Eig {}", jnp.linalg.eig(Q_uu_reg))

            if self.verbose >= 4:  # 3
                jax.debug.print("Q_x{}", Q_x)
                jax.debug.print("Q_u{}", Q_u)
                jax.debug.print("Q_xx{}", Q_xx)
                jax.debug.print("Q_uu{}", Q_uu)
                jax.debug.print("Q_ux_reg{}", Q_ux_reg)

            Q_uu_inv = jnp.linalg.inv(Q_uu_reg)
            k = -Q_uu_inv @ Q_u
            K = -Q_uu_inv @ Q_ux_reg

            if self.verbose == 3:
                jax.debug.print("k {}", k)
                jax.debug.print("K {}", K)

            # Value update with the unregularised Q_uu, Q_ux (Tassa et al. 2012, Eq. 11).
            # rho only shapes K and k.
            V_x_next = Q_x + Q_ux.T @ k + K.T @ Q_u + K.T @ Q_uu @ k
            V_xx_next = value_hessian_update(Q_xx, Q_ux, K, Q_uu)

            # Keep V_xx symmetric: rounding leaves a small antisymmetric part.
            V_xx_next = 0.5 * (V_xx_next + V_xx_next.T)

            return (V_x_next, V_xx_next), (K, k, Q_u, Q_uu_reg, bw_succes)

        _, (K_traj, k_traj, Q_u_traj, Q_uu_traj, bw_succes) = jax.lax.scan(
            scan_func, (V_x, V_xx), jax.tree_util.tree_map(lambda a: a[::-1], steps)
        )
        K_traj = K_traj[::-1]
        if W is not None:
            K_traj = self.model.frame_to_state(K_traj, W)
        return (
            K_traj,
            k_traj[::-1],
            Q_u_traj[::-1],
            Q_uu_traj[::-1],
            (bw_succes == True).all(),
        )

    def backward_pass(self, lin, rho):

        def body_func(val):
            inv_count, _, _, _, _, _, rho = val

            new_rho = self.increase_rho(rho)

            K_traj, k_traj, Q_u_traj, Q_uu_traj, bw_succes = self.backward(lin, new_rho)

            return (
                inv_count + 1,
                K_traj,
                k_traj,
                Q_u_traj,
                Q_uu_traj,
                bw_succes,
                new_rho,
            )

        def cond_func(val):
            inv_count, _, _, _, _, bw_succes, _ = val
            cond = jnp.logical_not(bw_succes) & (  # true if it was not successful
                inv_count < self.max_iter_inverse
            )
            return cond

        K_traj, k_traj, Q_u_traj, Q_uu_traj, bw_succes = self.backward(lin, rho)

        inv_count, K_traj, k_traj, Q_u_traj, Q_uu_traj, bw_succes, new_rho = (
            jax.lax.while_loop(
                cond_func,
                body_func,
                (1, K_traj, k_traj, Q_u_traj, Q_uu_traj, bw_succes, rho),
            )
        )
        return K_traj, k_traj, Q_u_traj, Q_uu_traj, bw_succes, new_rho

    def _stalled(self, rho, line_count):
        return (rho == self.rho_max) & (line_count == self.max_iter_linesearch)

    @jax.jit
    def iterative_compute(
        self,
        traj: Trajectory,
        infids: float,
        rho_0: float,
    ) -> Trajectory:

        def body_func(val):
            (
                count_,
                traj_,
                infids_,
                rho_,
                _,
                (best_traj_, best_infid_, best_count_),
            ) = val

            lin = self.linearize(traj_)  # rho-independent, once per iteration
            if self.rho_init == "lm":  # start value from the first linearisation
                rho_ = jax.lax.cond(
                    count_ == 0, lambda: self._lm_rho_0(lin), lambda: rho_
                )

            if self.rho_schedule == "nielsen":
                new_traj, last_alpha, line_count, new_rho, next_rho = self.ratio_step(
                    traj_, rho_, lin
                )
            else:
                K_traj, k_traj, Q_u_traj, Q_uu_traj, _, new_rho = self.backward_pass(
                    lin, rho_
                )

                new_traj, last_alpha, line_count = self.linesearch(
                    traj_, K_traj, k_traj, Q_u_traj, Q_uu_traj
                )

            def keep_old(traj):
                if self.verbose > 1:
                    jax.debug.print("min alpha reached. No traj update.")
                return traj

            def take_new(traj):
                return new_traj

            new_traj = jax.lax.cond(
                line_count == self.max_iter_linesearch, keep_old, take_new, traj_
            )
            new_count = count_ + 1

            new_infid = self.model.infidelity(new_traj.x_traj[-1], self.cost.Gx_f)
            infids_ = infids_.at[new_count].set(new_infid)

            if self.verbose >= 1:
                print_iter(
                    new_count,
                    new_traj.running_cost,
                    new_traj.final_cost,
                    new_rho,
                    last_alpha,
                    new_infid,
                )

            if self.rho_schedule == "nielsen":
                new_new_rho = next_rho
            else:
                new_new_rho = self.regu_rho(new_rho, last_alpha)

            if self.verbose == 3:
                jax.debug.print("x_traj \n {}", new_traj.x_traj)

            # Keep the best iteration (lowest infidelity) besides the last one.
            is_better = new_infid < best_infid_
            best_traj_ = jax.tree_util.tree_map(
                lambda new, old: jnp.where(is_better, new, old), new_traj, best_traj_
            )
            best_infid_ = jnp.where(is_better, new_infid, best_infid_)
            best_count_ = jnp.where(is_better, new_count, best_count_)

            return (
                new_count,
                new_traj,
                infids_,
                new_new_rho,
                line_count,
                (best_traj_, best_infid_, best_count_),
            )

        def cond_func(val):
            count_, _, infids_, rho_, line_count_, _ = val
            return (
                (count_ < self.max_iter)
                & jnp.logical_not(self._stalled(rho_, line_count_))
                & (infids_[count_] > self.break_infid)
            )

        ### main loop
        best0 = (traj, infids[0], 0)
        (
            count,
            new_traj,
            new_infids,
            new_rho,
            line_count,
            (best_traj, best_infid, best_count),
        ) = jax.lax.while_loop(
            cond_func,
            body_func,
            (0, traj, infids, rho_0, 0, best0),
        )

        return count, new_traj, new_infids, best_traj, best_infid, best_count

    def run(self, traj: Trajectory) -> Trajectory:
        infid = self.model.infidelity(traj.x_traj[-1], self.cost.Gx_f)
        infids = jnp.zeros(self.max_iter + 1)  # start point + max_iter iterations
        infids = infids.at[0].set(infid)

        if self.verbose >= 1:
            jax.debug.print(" I    run       final        rho        alpha      infid")
            print_iter(
                0,
                traj.running_cost,
                traj.final_cost,
                self.rho_default,
                self.alpha_default,
                infids[0],
            )
        # with rho_init "lm" replaced in the first iteration (iterative_compute)
        rho_0 = jnp.asarray(self.rho_default, dtype=jnp.float64)
        count, new_traj, new_infids, best_traj, best_infid, best_count = (
            jax.lax.stop_gradient(self.iterative_compute(traj, infids, rho_0))
        )

        # Best iteration (lowest infidelity); the returned trajectory stays the
        # last iterate, so callers are unchanged.
        self.best_traj = best_traj
        self.best_infid = best_infid
        self.best_count = best_count

        return count, new_traj, new_infids
