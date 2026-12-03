# 1D BO on a log scale
CONFIG = dict(
    OPTIMIZER={
        "n_seeds": 25,
        "kappa": 5.0,
        "alpha": 2e-2,
        "threshold": None,
        "cost_type": "log-sum-thr",
        "aggregate": "mean",
        "probe_values": 3,
        "rnd_init_points": 5,
        "evals": 50,
        "bo_seed": 1,
        "n_seeds_val": 25,
        "seeds_val_type": "same",
    },
    # Exponent windows per method (Config field, lower, upper)
    PARAMS={
    	# GEOPE step size
        "geope": [("max_step_size", -1.0, 1.0)],
        # GRAPE-Adam learning rate
        "adam": [("learning_rate", -2.0, 1.0)],
        # GRAPE-L-BFGS memory
        "lbfgs": [("memory", 0.0, 2.0)],
    },
)
