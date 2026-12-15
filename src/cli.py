"""Command-line interface to the public DIFCO API."""

import argparse
import yaml
from .api import MODULES, resolve, run


def main() -> None:
    parser = argparse.ArgumentParser(prog="difco")
    cmd = parser.add_subparsers(dest="command", required=True).add_parser("run")
    cmd.add_argument("example", choices=MODULES)
    cmd.add_argument("--config")
    cmd.add_argument("--quick", action="store_true", help="Use 36 realistic directions and two updates for horns-rev")
    cmd.add_argument("--show-config", action="store_true")
    cmd.add_argument("--audit", action=argparse.BooleanOptionalAction, default=None,
                     help="Audit the final farm layout and yaw with exact MST and rainflow (off by default).")
    cmd.add_argument("--device", help="auto (default) selects CUDA when available and CPU otherwise. Override with cuda, cuda:1, or cpu.")
    cmd.add_argument("--case", choices=("S0",), help="Evaluate the zero-yaw baseline.")
    for key in (
        "task",
        "objective",
        "farm",
        "wind-rose",
        "load-cap",
        "cable-cap",
        "inflow",
        "cable-model",
        "load-model",
        "output",
        "coefficients",
        "layout",
        "wind",
        "site",
    ):
        cmd.add_argument("--" + key)
    for key in ("updates", "batch-size", "threads", "seed"):
        cmd.add_argument("--" + key, type=int)
    cmd.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Set any YAML option, using the field names in --show-config",
    )
    args = vars(parser.parse_args())
    args.pop("command")
    show = args.pop("show_config")
    extra = args.pop("set")
    values = {k: v for k, v in args.items() if v is not None}
    for item in extra:
        key, sep, value = item.partition("=")
        if not sep:
            parser.error("--set expects KEY=VALUE")
        values[key] = yaml.safe_load(value)
    if show:
        print(yaml.safe_dump(resolve(**values), sort_keys=False))
    else:
        print(run(**values))
