import copy
import resource
import time

import jax
import jax.numpy as jnp

from src.controller.ilqr import iLQR
from src.costs.quadratic_cost import (
    QuadraticCost,
    QuadraticCostD,
    QuadraticCostg,
    QuadraticCostgD,
    QuadraticCostPhaseInv,
    QuadraticCostPhaseInvD,
)
from src.models.quantum_model_g import QModelg, QModelgD
from src.models.quantum_model_iso import QModelISO, QModelISOD
from src.utils.hilbertspace import Hilbertspace

# Tracing, lowering and compiling durations reported by JAX (0 on a cache
# hit), summed between resets; registered once per process.
_COMPILE_EVENTS = (
    "/jax/core/compile/jaxpr_trace_duration",
    "/jax/core/compile/jaxpr_to_mlir_module_duration",
    "/jax/core/compile/backend_compile_duration",
)
_compile_intervals = []  # (start, end); nested jit traces lie inside outer ones
_window_start = [0.0]  # intervals are clipped to [reset, now]


def _compile_listener(event, duration, **kwargs):
    if event in _COMPILE_EVENTS:
        end = time.perf_counter()
        _compile_intervals.append((end - duration, end))


jax.monitoring.register_event_duration_secs_listener(_compile_listener)


def _compile_seconds_since_reset():
    """Length of the union of the compile intervals (nested ones counted once)."""
    total, cur_start, cur_end = 0.0, None, None
    now = time.perf_counter()
    clipped = [
        (max(start, _window_start[0]), min(end, now))
        for start, end in _compile_intervals
    ]
    for start, end in sorted(c for c in clipped if c[1] > c[0]):
        if cur_end is None or start > cur_end:
            if cur_end is not None:
                total += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    if cur_end is not None:
        total += cur_end - cur_start
    return total


from src.settings import run_folder
from src.utils.quantum_gates import get_gate


def prepare_configfile(
    original_config,
    config_bo_name="",
    run_id=None,
    build_hilbertspace=True,  # False: only config and paths (plotting)
):
    config = copy.deepcopy(original_config)
    hilbertspace = None
    try:
        time_direction = config.SOLVER["time_direction"]
    except KeyError:
        time_direction = "forward"
        config.SOLVER["time_direction"] = time_direction

    config.MODEL["time_direction"] = time_direction

    gate_key = config.COST["Gx_f"]
    gate = get_gate(gate_key)
    config.MODEL["n_qubits"] = gate.n_qubits
    config.MODEL["n_levels"] = gate.n_levels

    if build_hilbertspace:
        hilbertspace = Hilbertspace(config.MODEL["n_qubits"], config.MODEL["n_levels"])

    Id = jnp.identity(gate.n_levels**gate.n_qubits)

    config.INIT["x_0"] = Id
    config.SOLVER["start_gate"] = config.INIT["x_0"]
    config.COST["Gx_f"] = gate.matrix
    config.SOLVER["end_gate"] = config.COST["Gx_f"]

    ql_str = str(config.MODEL["n_qubits"]) + "q" + str(config.MODEL["n_levels"]) + "l"
    run_name = (
        ql_str
        + "_"
        + gate.name
        + "_"
        + config.MODEL["model_type"]
        + "_"
        + config.SAVE["run_name"]
    )

    model = config.MODEL["model_type"].replace("-", "")
    config.SAVE["path"] = run_folder(
        gate_key, model, config.SAVE["run_name"], config_bo_name, run_id
    )
    config.SAVE["run_name"] = run_name

    return config, hilbertspace


def prepare_model_cost(
    config,
    hilbertspace=None,
):

    if "quantum_iso" == config.MODEL["name"]:
        model = QModelISO(**config.MODEL, hilbertspace=hilbertspace)
    elif "quantum_iso_d" == config.MODEL["name"]:
        model = QModelISOD(**config.MODEL, hilbertspace=hilbertspace)
    elif "quantum_g" == config.MODEL["name"]:
        model = QModelg(**config.MODEL, hilbertspace=hilbertspace)
    elif "quantum_g_d" == config.MODEL["name"]:
        model = QModelgD(**config.MODEL, hilbertspace=hilbertspace)
    else:
        raise ValueError("Main not defined for model: {}.".format(config.MODEL["name"]))

    config.COST["model"] = model
    cost_args = config.COST

    if "quadratic" == config.COST["name"]:
        cost = QuadraticCost(**cost_args)
    elif "quadratic_d" == config.COST["name"]:
        cost = QuadraticCostD(**cost_args)
    elif "quadratic_phase_inv" == config.COST["name"]:  # iso
        cost = QuadraticCostPhaseInv(**cost_args)
    elif "quadratic_phase_inv_d" == config.COST["name"]:
        cost = QuadraticCostPhaseInvD(**cost_args)
    elif "quadratic_g" == config.COST["name"]:
        cost = QuadraticCostg(**cost_args)
    elif "quadratic_g_d" == config.COST["name"]:
        cost = QuadraticCostgD(**cost_args)
    else:
        raise ValueError("Main not defined for cost: {}.".format(config.COST["name"]))

    return model, cost


def main_function(config, hilbertspace):

    # Preparation
    start_time_prep = time.perf_counter()
    model, cost = prepare_model_cost(config, hilbertspace)
    end_time_prep = time.perf_counter()
    total_prep_time = end_time_prep - start_time_prep

    # Initialization
    start_time_init = time.perf_counter()
    ilqr = iLQR(model, cost, **config.SOLVER)
    start_traj, _ = ilqr.get_starting_trajectory(**config.INIT)
    end_time_init = time.perf_counter()
    total_init_time = end_time_init - start_time_init

    ### All routine
    _compile_intervals.clear()
    _window_start[0] = time.perf_counter()
    start_time_run = time.perf_counter()

    final_count, final_traj, infids = ilqr.run(start_traj)

    # wait for the result (infids[: final_count + 1]
    jax.block_until_ready((final_count, final_traj, infids))
    end_time_run = time.perf_counter()
    total_run_time = end_time_run - start_time_run
    compile_seconds = _compile_seconds_since_reset()

    time_dict = {
        "prep_time": total_prep_time,
        "init_time": total_init_time,
        "run_time": total_run_time,  # compile_time + exec_time
        "compile_time": compile_seconds,  # tracing + compiling, 0 if cached
        "exec_time": total_run_time - compile_seconds,
        "n_iter": int(final_count),
    }

    infids = infids[: final_count + 1]
    time_dict["data_time"] = time.perf_counter() - end_time_run
    # peak memory of the process so far
    time_dict["peak_rss_gb"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    )

    return final_count, final_traj, infids, ilqr, model, cost, time_dict


def run_seed(config, hilbertspace, seed):
    """Run main_function for a single seed and time the whole call."""
    config.SOLVER["seed"] = seed
    start_time_main = time.perf_counter()
    final_count, final_traj, infids, ilqr, model, cost, time_dict = main_function(
        config, hilbertspace
    )
    end_time_main = time.perf_counter()
    total_main_time = end_time_main - start_time_main
    time_dict["main_time"] = total_main_time
    # setup + compile + exec + data, all measured,
    # cover main_time up to the call overhead
    time_dict["setup_time"] = time_dict["prep_time"] + time_dict["init_time"]
    return (
        final_count,
        final_traj,
        infids,
        ilqr,
        model,
        cost,
        time_dict,
        total_main_time,
    )
