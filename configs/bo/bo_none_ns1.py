# No BO: validation only with the run config's values on one seed
CONFIG = dict(
    OPTIMIZER={
        "threshold": None,
        "cost_type": "log-sum-thr",
        "aggregate": "mean",
        "verbose": 2,
        "n_seeds_val": 1,
        "seeds_val_type": "same",
    },
)
