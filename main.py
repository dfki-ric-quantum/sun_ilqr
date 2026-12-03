import argparse

# import sys
import os
import time

import jax

jax.config.update("jax_enable_x64", True)
### For more detailed debugging
# jax.config.update("jax_disable_jit", True)

import jax.numpy as jnp
import numpy as np

from configs.loader import load_config
from src.settings import add_settings_args, config_from_args, plain_settings
from src.utils.utils_bo import bo_individual_cost, create_optimizer, score_kwargs
from src.utils.utils_data import environment_info, store_data, write_validation
from src.utils.utils_main import prepare_configfile, run_seed


def parse_args():
    parser = argparse.ArgumentParser(description="iLQR")
    parser.add_argument("-b", type=str, required=True, dest="config_bo_name")
    add_settings_args(parser)
    parser.add_argument(
        "-r",
        type=int,
        required=False,
        dest="run_id",
        nargs="?",
        default="0",
    )
    parser.add_argument("--skip-bo", action="store_true", dest="skip_bo")

    return parser, parser.parse_args()


def main():
    parser, args = parse_args()
    config_bo_name = args.config_bo_name
    run_id = str(args.run_id)

    config_bo = load_config(config_bo_name, config_path="configs.bo.")

    # Create config from default values,
    # overwritten by the config file (-c or --from) and the -- args
    org_config = config_from_args(args, parser)

    # before prepare_configfile, which replaces the gate name COST["Gx_f"] by its matrix
    score_kw = score_kwargs(config_bo.OPTIMIZER, org_config)

    config, hilbertspace = prepare_configfile(org_config, config_bo_name, run_id)

    if config_bo.OPTIMIZER["verbose"] > 1:
        print(config.SAVE["run_name"], " in ", config.SAVE["path"])
    try:
        n_probe = config_bo.OPTIMIZER["probe_values"]
    except KeyError:
        n_probe = 0

    if args.skip_bo:
        # validation only, with the config's values
        if config_bo.OPTIMIZER["verbose"] >= 1:
            print("Skip Baysian optimization (--skip-bo): config values.")
    else:
        skip = False
        ### check if same config has an optimization file
        if os.path.isfile(
            config.SAVE["path"] + config.SAVE["run_name"] + "_optimizer_state.json"
        ):
            if config_bo.OPTIMIZER["verbose"] >= 1:
                print("Baysian optimization file loaded from", run_id)

            ### Load Baysian optimization
            optimizer_loaded = create_optimizer(
                config,
                config_bo.OPTIMIZER,
                hilbertspace=hilbertspace,
                score_kw=score_kw,
            )
            optimizer_loaded.load_state(
                config.SAVE["path"] + config.SAVE["run_name"] + "_optimizer_state.json"
            )
            skip = True
            optimizer = optimizer_loaded
            if config_bo.OPTIMIZER["verbose"] >= 1:
                print("Skip Baysian optimization.")
                print(
                    "Use optimal parameters: ",
                    optimizer.max["target"],
                    "\n",
                    optimizer.max["params"],
                )
        else:
            if config_bo.OPTIMIZER["verbose"] >= 1:
                print("Do Baysian optimization")
            optimizer = create_optimizer(
                config,
                config_bo.OPTIMIZER,
                hilbertspace,
                score_kw=score_kw,
            )

        if not (skip):
            ### Do Baysian optimization

            optimizer.maximize(
                init_points=config_bo.OPTIMIZER["rnd_init_points"],
                n_iter=config_bo.OPTIMIZER["max_iter"]
                - config_bo.OPTIMIZER["rnd_init_points"]
                - n_probe,
            )
            if config_bo.OPTIMIZER["verbose"] > 1:
                print(
                    "Optimal parameters: ",
                    optimizer.max["target"],
                    "\n",
                    optimizer.max["params"],
                )

            os.makedirs(config.SAVE["path"], exist_ok=True)
            optimizer.save_state(
                config.SAVE["path"] + config.SAVE["run_name"] + "_optimizer_state.json"
            )

        for key in optimizer.max["params"].keys():
            try:
                cost_org = config.COST[key]
                config.COST[key] = cost_org * 10 ** optimizer.max["params"][key]
            except:
                try:
                    cost_org = config.INIT[key]
                    config.INIT[key] = cost_org * 10 ** optimizer.max["params"][key]
                except:
                    raise ValueError("Key not found in test part.")

    ### Do runs with best parameters
    # The validation compiles new,
    # so its first seed records the setup + compile time
    jax.clear_caches()
    # machine and software of the timed validation runs
    environment = environment_info()
    nb_seeds = config_bo.OPTIMIZER["n_seeds_val"]
    seeds = [(i + 1) * 2**4 for i in range(nb_seeds)]
    seed_infids = []
    seed_us = []  # final controls
    seed_time_dicts = []
    store_times = []  # storing and bookkeeping after each run (not in pickles)
    start_time = time.perf_counter()
    for seed in seeds:
        (
            final_count,
            final_traj,
            infids,
            ilqr,
            model,
            cost,
            time_dict,
            total_main_time,
        ) = run_seed(config, hilbertspace, seed)
        start_store = time.perf_counter()
        infids = np.asarray(infids)
        if config_bo.OPTIMIZER["verbose"] >= 1:
            # measured parts (setup + compile + exec + data) / main_time, ~1 up to the call overhead
            measured = (
                time_dict["setup_time"] + time_dict["run_time"] + time_dict["data_time"]
            )
            print(f"Time explained: {measured / total_main_time:.4f}")
        print(
            "{:06d}: {:.5E}, {}, {:.3E} [s]".format(
                config.SOLVER["seed"], infids[-1], final_count, total_main_time
            )
        )

        x_axis = jnp.arange(0, config.SOLVER["N"]) * config.MODEL["dt"]
        envelops = {"time": x_axis, "controls": final_traj.u_traj}
        steps = {"count": final_count, "infids": infids}
        # Best iteration besides the last one ("envelops").
        best = {
            "count": ilqr.best_count,
            "infid": ilqr.best_infid,
            "controls": ilqr.best_traj.u_traj,
        }
        data_dict = {
            "envelops": envelops,
            "steps": steps,
            "time_dict": time_dict,
            "best": best,
        }
        store_data(
            data_dict=data_dict,
            data_name="time_controls",
            save_dict=config.SAVE,
            seed=config.SOLVER["seed"],
            verbose=0,
        )
        seed_infids.append(infids)
        seed_us.append(final_traj.u_traj)
        seed_time_dicts.append(time_dict)
        store_times.append(time.perf_counter() - start_store)

    end_time = time.perf_counter()
    bo_objectives = [
        bo_individual_cost(
            infids,
            config_bo.OPTIMIZER["cost_type"],
            break_infid=config.SOLVER["break_infid"],
            max_iter=config.SOLVER["max_iter"],
            u_traj=u_s,
            **score_kw,
        )
        for infids, u_s in zip(seed_infids, seed_us)
    ]
    combine = (
        jnp.mean
        if config_bo.OPTIMIZER.get("aggregate", "median") == "mean"
        else jnp.median
    )

    total_time = end_time - start_time
    if config_bo.OPTIMIZER["verbose"] >= 1:
        print("bo:", combine(jnp.asarray(bo_objectives)))

    sum_main = float(sum(td["main_time"] for td in seed_time_dicts))
    sum_exec = float(sum(td["exec_time"] for td in seed_time_dicts))
    sum_iter = int(sum(td["n_iter"] for td in seed_time_dicts))
    sum_store = float(sum(store_times))
    summary = {
        "n_seeds": len(seeds),
        "total_time": total_time,
        "sum_main_time": sum_main,
        "sum_setup_time": float(sum(td["setup_time"] for td in seed_time_dicts)),
        "sum_compile_time": float(sum(td["compile_time"] for td in seed_time_dicts)),
        "sum_exec_time": sum_exec,
        "sum_data_time": float(sum(td["data_time"] for td in seed_time_dicts)),
        "sum_store_time": sum_store,
        "sum_n_iter": sum_iter,
        "exec_time_per_iter": sum_exec / sum_iter if sum_iter else None,
        # peak memory of one evaluation (max RSS of the process over its seeds)
        "peak_rss_gb": float(max(td["peak_rss_gb"] for td in seed_time_dicts)),
        "unaccounted_time": total_time
        - sum(
            float(sum(td[k] for td in seed_time_dicts))
            for k in ("setup_time", "compile_time", "exec_time", "data_time")
        )
        - sum_store,
    }
    write_validation(
        config.SAVE["path"],
        config.SAVE["run_name"],
        environment,
        summary,
        plain_settings(config, org_config),
    )


if __name__ == "__main__":
    main()
