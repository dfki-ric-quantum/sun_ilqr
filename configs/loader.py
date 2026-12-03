import importlib


class ConfWrapper:
    def __init__(self, **config):
        self.__dict__.update(config)


def default_save(config):
    """SAVE run_name if the config does not set it: the model name without
    quantum_ (g, iso, g_d, iso_d), the method folder. BO configs have no MODEL and no SAVE."""
    model = config.get("MODEL", {})
    if not model.get("name") or not model.get("model_type"):
        return config
    save = dict(config.get("SAVE", {}))
    if "run_name" not in save:
        save["run_name"] = config["MODEL"]["name"].removeprefix("quantum_")
    return {**config, "SAVE": save}


def load_config(config_name, config_path="configs."):
    try:
        config = importlib.import_module(config_path + config_name)
    except ImportError:
        raise ValueError(f"No such config {config_path + config_name}")

    return ConfWrapper(**default_save(config.CONFIG))

