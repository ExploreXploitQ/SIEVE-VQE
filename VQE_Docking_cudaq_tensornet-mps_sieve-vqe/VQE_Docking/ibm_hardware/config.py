"""Read project-local IBM settings as data, never as shell commands."""
import argparse
import os
from pathlib import Path
import tomllib

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "ibm_config.toml"
IBM_FIELDS = {"backend", "account", "instance", "token"}
RUN_FIELDS = {
    "sequence": str, "protein_id": str, "mode": str, "execution": str,
    "session_time": str, "shots": int, "reps": int, "max_evals": int,
    "adapt_steps": int, "energy_tol": float, "gradient_threshold": float,
    "max_jobs": int, "max_pubs": int, "seed": int, "optimization_level": int,
}


def load_config(path):
    """Return CLI defaults and an API token kept out of result metadata."""
    path = Path(path).expanduser()
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError:
        raise ValueError(f"IBM config file not found: {path}") from None
    except tomllib.TOMLDecodeError:
        # A TOML parse error can include the source line containing a token.
        raise ValueError(f"Invalid TOML in IBM config: {path}") from None
    if set(data) - {"ibm", "run"}:
        raise ValueError("IBM config permits only [ibm] and [run] sections")
    ibm, run = data.get("ibm", {}), data.get("run", {})
    if not isinstance(ibm, dict) or not isinstance(run, dict):
        raise ValueError("IBM config sections must be tables")
    if set(ibm) - IBM_FIELDS or set(run) - RUN_FIELDS.keys():
        raise ValueError("Unknown setting in IBM config; check ibm_config.example.toml")
    if any(not isinstance(value, str) for value in ibm.values()):
        raise ValueError("All [ibm] settings must be quoted strings")
    defaults = {}
    for key, value in run.items():
        kind = RUN_FIELDS[key]
        valid = (type(value) in (int, float) if kind is float else type(value) is kind)
        if not valid:
            raise ValueError(f"Wrong type for [run].{key}")
        if value != "":
            defaults[key] = value
    for key, env in (("backend", "IBM_BACKEND"), ("account", "IBM_ACCOUNT"),
                     ("instance", "IBM_QUANTUM_INSTANCE")):
        value = os.environ.get(env) or ibm.get(key, "").strip()
        if value:
            defaults[key] = value
    token = os.environ.get("IBM_QUANTUM_TOKEN") or ibm.get("token", "").strip()
    return defaults, token


def configured_args(parser_factory, argv=None):
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--protein-list", type=Path)
    preliminary.add_argument("--config", type=Path, default=Path(
        os.environ.get("VQE_IBM_CONFIG", str(DEFAULT_CONFIG))))
    config_arg, _ = preliminary.parse_known_args(argv)
    p = parser_factory()
    p.add_argument("--config", type=Path, default=config_arg.config,
                   help="IBM TOML config file (default: project ibm_config.toml)")
    # Help should remain available even before configuration is filled in.
    import sys
    arguments = sys.argv[1:] if argv is None else argv
    if "--help" in arguments or "-h" in arguments:
        return p.parse_args(arguments)
    defaults, token = load_config(config_arg.config)
    # An explicit single sequence overrides the launcher's default protein list.
    single_sequence = any(arg == "--sequence" or arg.startswith("--sequence=")
                          for arg in arguments)
    for action in p._actions:
        if action.dest == "sequence" and config_arg.protein_list and not single_sequence:
            action.required = False
        if action.dest in defaults:
            if action.choices and defaults[action.dest] not in action.choices:
                raise ValueError(f"Invalid configured choice for {action.dest}")
            if action.dest == "sequence":
                action.required = False
    p.set_defaults(**defaults)
    args = p.parse_args(arguments)
    if single_sequence:
        args.protein_list = None
    elif args.protein_list is not None:
        args.protein_list = args.protein_list.expanduser().resolve()
    args._ibm_token = token
    return args
