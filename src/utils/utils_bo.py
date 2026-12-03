import copy

import jax.numpy as jnp
from bayes_opt import BayesianOptimization, acquisition
from sklearn.gaussian_process.kernels import Matern

from src.utils.utils_main import main_function


def score_kwargs(bo_config, config):
    """Pulse-score arguments of a BO config and a run config.
    Call before prepare_configfile / main_function, which replace the gate name COST["Gx_f"] by its matrix."""
    rot_ref = bo_config.get("rot_ref")
    if isinstance(rot_ref, dict):
        rot_ref = rot_ref[config.COST["Gx_f"]]
    return dict(
        dt=config.MODEL["dt"],
        rabi0=config.MODEL.get("rabi0"),
        weights=tuple(bo_config.get("cost_weights", (0.25, 0.25))),
        rot_ref=rot_ref,
        backward=config.SOLVER.get("time_direction") == "backward",
    )


def pulse_score(
    F,
    u_traj,
    dt,
    rot_ref,
    rabi0=None,
    weights=(0.25, 0.25),
    F_floor=1e-16,
    backward=False,
):
    """Score of cost_type "infid-rot-rough", maximised:
    -log10(F / F_floor) - a log10(max(1, N_rot / rot_ref)) - b log10(R / R_sin), (a, b) = weights.
    F: end infidelity. From the controls u = dw/dt of a derivative (_d) model:
    w_0 = 0, w_{k+1} = w_k + dt u_k, N_rot = sum_d int |w_d| dt / A (number of
    pi rotations), rot_ref the near-minimal rotation number of the case,
    roughness R = sum (u_{k+1} - u_k)^2 / dt (~ int (d^2 w / dt^2)^2).
    References: half-sine pi pulse of area A = 1 / (2 rabi0) over
    T = n_steps dt, R_sin = pi^6 A^2 / (8 T^5) (near the lower bound
    120 A^2 / T^5); it only shifts the score by a constant per configuration;
    without rabi0, A = 1. backward models store u reversed and negated:
    converted to physical time (u_phys = -u[::-1]) before w."""
    u = jnp.asarray(u_traj).reshape(len(u_traj), -1)
    if backward:
        u = -u[::-1]
    w = jnp.concatenate([jnp.zeros((1, u.shape[1])), dt * jnp.cumsum(u, axis=0)])
    T = u.shape[0] * dt
    A = 1.0 if rabi0 is None else 1.0 / (2.0 * rabi0)
    R = jnp.sum(jnp.diff(u, axis=0) ** 2) / dt
    R_sin = jnp.pi**6 * A**2 / (8 * T**5)
    F = jnp.maximum(F, F_floor)
    a, b = weights
    N_rot = dt * jnp.sum(jnp.abs(w)) / A
    return (
        -jnp.log10(F / F_floor)
        - a * jnp.log10(jnp.maximum(1.0, N_rot / rot_ref))
        - b * jnp.log10(jnp.maximum(R, 1e-300) / R_sin)
    )


def bo_individual_cost(
    infids,
    cost_type,
    break_infid=None,
    max_iter=None,
    u_traj=None,
    dt=None,
    rabi0=None,
    weights=(0.25, 0.25),
    rot_ref=None,
    backward=False,
):
    """BO score of one run (maximised); NaN counts as infidelity 1."""
    v = jnp.where(jnp.isnan(infids), 1.0, jnp.asarray(infids))

    if cost_type == "infid-rot-rough":
        # end infidelity, rotations and roughness of the final pulse, see pulse_score
        if rot_ref is None:
            raise ValueError(
                'cost_type "infid-rot-rough" needs rot_ref in the BO config'
            )
        return pulse_score(
            v[-1], u_traj, dt, rot_ref, rabi0, weights, backward=backward
        )

    if cost_type == "log-sum-thr":
        # Decades above the run's threshold break_infid, summed over the start
        # (entry 0) and the iterations, negated because BO maximises. A run
        # stops counting once it reaches the threshold, so solving faster
        # scores higher, and a run stalled above it loses its distance every
        # iteration. A run that ends above the threshold before max_iter
        # keeps its last value up to max_iter instead of being rewarded for stopping.
        n = None if max_iter is None else max_iter + 1  # start + max_iter
        if n is not None and 0 < len(v) < n and v[-1] > break_infid:
            v = jnp.concatenate([v, jnp.full(n - len(v), v[-1])])
        return -jnp.sum(jnp.log10(jnp.maximum(v, break_infid) / break_infid))

    raise ValueError(f"cost_type {cost_type} not defined in bo_individual_cost.")


def gp_kernel(bo_config, n_params):
    """Anisotropic Matern kernel: one length scale per parameter, fitted by
    sklearn (maximum likelihood), so axes of different widths or relevance need
    no normalisation. Options of the BO config:
    "length_scale_min": "spacing": lower bound per axis = window width /
        evals^(1 / n_params), the mean spacing of the evaluations; narrower
        structure is not resolved by them anyway (without it the fit can
        collapse to isolated spikes, e.g. Lie s axis 1e-5 on grid 96814).
    No learned noise (WhiteKernel): bayes_opt's save_state cannot store a sum
    kernel (JSON), and on the grid data it had no effect."""
    widths = [hi - lo for _, lo, hi in bo_config["params"]]
    if bo_config.get("length_scale_min") == "spacing":
        mins = [w / bo_config["max_iter"] ** (1 / n_params) for w in widths]
    else:
        mins = [1e-5] * n_params  # sklearn's default lower bound
    return Matern(
        length_scale=[max(1.0, m) for m in mins],
        length_scale_bounds=[(m, 1e5) for m in mins],
        nu=2.5,
    )


def create_optimizer(org_config, bo_config, hilbertspace=None, *, score_kw):
    cost_type = bo_config["cost_type"]
    n_params = len(bo_config["params"])
    # How the seeds of one evaluation are combined: median (default) or mean
    combine = jnp.mean if bo_config.get("aggregate", "median") == "mean" else jnp.median
    cost_orgs = []
    for param in bo_config["params"]:
        try:
            cost_orgs.append(org_config.COST[param[0]])
        except:
            try:
                cost_orgs.append(org_config.INIT[param[0]])
            except:
                raise ValueError(
                    "Parameter", param[0], "not found in create_optimizer."
                )

    def objective_by_name(**params):
        # Any parameters by name, as main.py applies the BO result:
        # COST or INIT key, config value * 10^x
        # (e.g. bo_2params_logsumthr_ns25: Qx_f and u_0).
        config = copy.deepcopy(org_config)
        for (key, *_), base in zip(bo_config["params"], cost_orgs):
            section = config.COST if key in config.COST else config.INIT
            section[key] = base * 10 ** params[key]

        bo_costs = jnp.zeros(bo_config["n_seeds"])
        for s in range(bo_config["n_seeds"]):
            if bo_config["seeds_val_type"] == "same":
                config.SOLVER["seed"] = (s + 1) * 2**4
            else:
                config.SOLVER["seed"] = (s + 1) * 3**4

            final_count, final_traj, infids, ilqr, model, cost, time_dict = (
                main_function(config, hilbertspace)
            )
            bo_costs = bo_costs.at[s].set(
                bo_individual_cost(
                    infids,
                    cost_type,
                    break_infid=config.SOLVER["break_infid"],
                    max_iter=config.SOLVER["max_iter"],
                    u_traj=final_traj.u_traj,
                    **score_kw,
                )
            )

        return float(combine(bo_costs))

    acquisition_function = acquisition.UpperConfidenceBound(
        kappa=bo_config["kappa"]
    )  # default 2.576

    bo_params = {}
    params_range_shorten_all = []
    for param in bo_config["params"]:
        bo_params[param[0]] = (param[1], param[2])
        params_range_shorten = jnp.array([param[1], 0, param[2]])
        params_range_shorten_all.append(params_range_shorten)

    # params_range_shorten for probes only useful for n_params == 2
    if n_params != 2:
        raise ValueError("BO with two parameters only, got", bo_config["params"])
    objective = objective_by_name
    probes = [
        (a, b) for a in params_range_shorten_all[0] for b in params_range_shorten_all[1]
    ]
    optimizer = BayesianOptimization(
        f=objective,
        pbounds=bo_params,
        acquisition_function=acquisition_function,
        random_state=bo_config["bo_seed"],
        verbose=bo_config["verbose"],
    )

    optimizer.set_gp_params(alpha=bo_config["alpha"])  # default: 1e-6
    if bo_config.get("kernel") == "anisotropic":
        optimizer.set_gp_params(kernel=gp_kernel(bo_config, n_params))

    for p in range(bo_config["probe_values"]):
        optimizer.probe(
            params=probes[p],
            lazy=True,
        )

    return optimizer
