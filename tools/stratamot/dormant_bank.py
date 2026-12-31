"""Map YAML and CLI options onto the L3 dormant identity bank."""
import argparse
from inspect import signature

from models.stratamot.dual_memory import DualTimescaleIdentityBank


_CONFIG_SUFFIX = {
    "max_dormant_age": "MAX_AGE",
    "max_dormant_size": "MAX_SIZE",
    "dormant_age_mult": "AGE_MULT",
}
_CLI_NAME = {"use_roi_reid": "use-roi-reid-for-dormant"}
_DEFAULTS = {
    name: param.default
    for name, param in signature(DualTimescaleIdentityBank).parameters.items()
}
_DEFAULTS["dormant_age_mult"] = 0.0


def add_dormant_arguments(parser):
    parser.add_argument("--dormant", dest="dormant_enabled", action=argparse.BooleanOptionalAction, default=None)
    for name, default in _DEFAULTS.items():
        option = "--" + _CLI_NAME.get(name, name.replace("_", "-"))
        kwargs = {"dest": name, "default": None}
        if isinstance(default, bool):
            kwargs["action"] = argparse.BooleanOptionalAction
        else:
            kwargs["type"] = type(default)
        if name == "dual_ema_mode":
            kwargs["choices"] = ("off", "max", "mean")
        elif name == "fusion_mode":
            kwargs["choices"] = ("weighted", "zscore")
        parser.add_argument(option, **kwargs)


def resolve_dormant_parameters(config, args=None):
    parameters = {}
    for name, default in _DEFAULTS.items():
        key = "DORMANT_" + _CONFIG_SUFFIX.get(name, name.upper())
        value = getattr(args, name, None)
        value = config.get(key, default) if value is None else value
        parameters[name] = type(default)(value)
    multiplier = parameters["dormant_age_mult"]
    if multiplier > 0:
        parameters["max_dormant_age"] = round(multiplier * int(config.get("MISS_TOLERANCE", 30)))
    parameters["dual_ema_mode"] = parameters["dual_ema_mode"].lower()
    parameters["fusion_mode"] = parameters["fusion_mode"].lower()
    return parameters


def build_dormant_bank(config, args=None):
    """Build L3 bank consistently across eval.py and evaluate.py; missing DORMANT_ENABLED defaults to False."""
    cli_enabled = getattr(args, "dormant_enabled", None) if args is not None else None
    if cli_enabled is False:
        return None
    if cli_enabled is None:
        cfg_enabled = bool(config.get("DORMANT_ENABLED", False))
        if not cfg_enabled:
            has_cli_override = (
                args is not None
                and any(getattr(args, name, None) is not None for name in _DEFAULTS)
            )
            if not has_cli_override:
                return None
    parameters = resolve_dormant_parameters(config, args)
    parameters.pop("dormant_age_mult")
    return DualTimescaleIdentityBank(**parameters)


def dormant_cli_overrides(args):
    flags = []
    cli_enabled = getattr(args, "dormant_enabled", None)
    if cli_enabled is not None:
        flags.append("--dormant" if cli_enabled else "--no-dormant")
    for name in _DEFAULTS:
        value = getattr(args, name, None)
        if value is None:
            continue
        option = _CLI_NAME.get(name, name.replace("_", "-"))
        if isinstance(value, bool):
            flags.append("--" + ("" if value else "no-") + option)
        else:
            flags.extend(["--" + option, str(value)])
    return flags
