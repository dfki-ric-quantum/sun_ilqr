# No BO: validation only with the run config's values on 25 seed
CONFIG = dict(
    OPTIMIZER={
        "threshold": None,
        "cost_type": "log-sum-thr",
        "aggregate": "mean",
        "verbose": 2,
        "n_seeds_val": 25,
        "seeds_val_type": "same",
    },
)
