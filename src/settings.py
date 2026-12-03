import argparse
import copy
import glob
import json
import os
from dataclasses import asdict, dataclass, fields

from configs.loader import ConfWrapper, default_save, load_config


@dataclass
class SolverSettings:
    N: int = None  # time points (time steps + 1)
    max_iter: int = 50  # maximum iLQR iterations
    time_direction: str = None  # from the method: backward for Lie iLQR
    max_iter_inverse: int = 10
    max_iter_linesearch: int = 10  # fallback line-search only
    break_infid: float = 1e-9  # stop if infidelity is reached
    rho_schedule: str = "nielsen"  # or "alpha"
    state_regu: bool = False
    rho_init: str = "lm"
    riccati_frame: bool = True  # for faster computation
    verbose: int = 0


@dataclass
class ModelSettings:
    dt: float = 1.0
    rabi0: float = 0.318309886183791
    dense: bool = False  # Lie: f_x = Ad_U and projections without Pauli/GGM structure


@dataclass
class InitSettings:
    u_type: str = "rnd_id"  # or "glibc", "const"
    u_0: float = 2.0
    x_0: str = "identity"


@dataclass
class CostSettings:
    name: str = None  # from the method
    Qu_r: float = 1e-4
    Qx_r: float = 0.0
    Qx_f: float = 1e11  # r = Qu_r/Qx_f = 1e-15
    Gu_r: float = 0.0


SECTIONS = {
    "SOLVER": SolverSettings,
    "MODEL": ModelSettings,
    "INIT": InitSettings,
    "COST": CostSettings,
}

# --method: model, cost and time direction
METHODS = {
    "g": ("quantum_g", "quadratic_g", "backward"),
    "iso": ("quantum_iso", "quadratic_phase_inv", "forward"),
    "g_d": ("quantum_g_d", "quadratic_g_d", "backward"),
    "iso_d": ("quantum_iso_d", "quadratic_phase_inv_d", "forward"),
}

# --model: model_type of the Hamiltonian; the results folder is --model
MODELS = {"ryd": "ryd", "2local": "2-local", "ibm": "ibm"}

# --model: defaults that differ from the dataclasses
MODEL_DEFAULTS = {
    "2local": {"SOLVER": {"break_infid": 5e-15}},
    "ryd": {"SOLVER": {"break_infid": 1e-9}},
}


def option(section, field):
    """--<field> with - for _; the cost's name is --cost-name."""
    name = (
        "cost-name" if (section, field) == ("COST", "name") else field.replace("_", "-")
    )
    return "--" + name


def add_settings_args(parser):
    """--gate, --model, --method, -c, -p and one option per settings field"""
    parser.add_argument("--gate", dest="gate")
    parser.add_argument("--model", dest="model", choices=sorted(MODELS))
    parser.add_argument("--method", dest="method", choices=sorted(METHODS))
    parser.add_argument("-c", dest="config_name", help="optional config file")
    parser.add_argument("-p", dest="config_path", default="configs.")
    parser.add_argument(
        "--from", dest="config_from", help="run folder: use its stored config"
    )
    for section, settings in SECTIONS.items():
        group = parser.add_argument_group(section)
        for f in fields(settings):
            kwargs = {"dest": f"{section}__{f.name}", "default": argparse.SUPPRESS}
            if f.type in ("bool", bool):
                kwargs["action"] = argparse.BooleanOptionalAction
            else:
                kwargs["type"] = {"int": int, "float": float, "str": str}.get(
                    f.type, f.type
                )
            group.add_argument(option(section, f.name), **kwargs)


def make_config(gate=None, model=None, method=None, file_config=None, overrides=()):
    """The settings as a config (SOLVER, MODEL, INIT, COST, SAVE).
    file_config overrides."""
    config = {section: asdict(settings()) for section, settings in SECTIONS.items()}
    if method is not None:
        (
            config["MODEL"]["name"],
            config["COST"]["name"],
            config["SOLVER"]["time_direction"],
        ) = METHODS[method]
    if model is not None:
        config["MODEL"]["model_type"] = MODELS[model]
        for section, values in MODEL_DEFAULTS.get(model, {}).items():
            config[section].update(values)
    if gate is not None:
        config["COST"]["Gx_f"] = gate
    for section, values in (file_config or {}).items():
        config.setdefault(section, {}).update(values)
    for section, field, value in overrides:
        config[section][field] = value
    return ConfWrapper(**default_save(config))


def config_from_args(args, parser):
    """Config of a run from add_settings_args, with gate replacing --gate; -c or --from (a run
    folder) give the base config, the other options override it."""
    file_config = None
    if args.config_name is not None:
        file_config = load_config(args.config_name, args.config_path).__dict__
    if args.config_from is not None:
        file_config = run_config(
            os.path.join(args.config_from, ""), None, None, None
        ).__dict__
    overrides = [
        (*key.split("__"), value) for key, value in vars(args).items() if "__" in key
    ]
    config = make_config(args.gate, args.model, args.method, file_config, overrides)
    missing = [
        option
        for option, value in (
            ("--gate", config.COST.get("Gx_f")),
            ("--model", config.MODEL.get("model_type")),
            ("--method", config.MODEL.get("name")),
            ("--N", config.SOLVER.get("N")),
        )
        if value is None
    ]
    if missing:
        parser.error("missing (or in a config file with -c): " + ", ".join(missing))
    return config


def plain_settings(config, org_config):
    """The final values of a run for the _validation.json: numbers and strings
    of config (incl. BO results), and what prepare_configfile replaced by
    matrices or result paths as given (org_config)."""
    plain = {}
    for section in ("SOLVER", "MODEL", "INIT", "COST", "SAVE"):
        org = getattr(org_config, section)
        now = getattr(config, section)
        plain[section] = {
            key: now[key]
            if section != "SAVE"
            and isinstance(now.get(key), (int, float, str, bool, type(None)))
            else org[key]
            for key in org
        }
    return plain


def run_folder(gate, model, method, bo, run):
    """Result folder."""
    from src.utils.quantum_gates import get_gate

    g = get_gate(gate)
    return (
        f"./results/{model}/{g.n_qubits}q{g.n_levels}l/{g.name}/{MODELS[model]}/"
        f"{bo}/{method}/{run}/"
    )


def run_config(folder, gate, model, method):
    """The config a run stored in its folder. defaults for runs that have none."""
    files = glob.glob(folder + "*_validation.json")
    if files:
        stored = json.load(open(files[0])).get("config")
        if stored is not None:
            return ConfWrapper(**copy.deepcopy(stored))
    return make_config(gate, model, method)
