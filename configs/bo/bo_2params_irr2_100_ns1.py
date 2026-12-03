# BO score "infid-rot-rough" (utils_bo.pulse_score)
CONFIG = dict(
    OPTIMIZER={
        "n_seeds": 1,
        "kappa": 5.0,
        "alpha": 2e-2,
        "threshold": None,
        "cost_type": "infid-rot-rough",
        "cost_weights": (2.0, 0.25),
        "rot_ref": {"ix_conj": 1.0, "ixl3_conj": 1.0, "xz_conj": 30.0, "xzl3_conj": 30.0},
        "aggregate": "median",
        "params": [("Qu_r", -5.0, 5.0), ("Qw_r", -5.0, 5.0)],
        "probe_values": 9,
        "kernel": "anisotropic",
        "length_scale_min": "spacing",
        "rnd_init_points": 5,
        "max_iter": 100,
        "bo_seed": 1,
        "verbose": 2,
        "n_seeds_val": 1,
        "seeds_val_type": "same",
    },
)
