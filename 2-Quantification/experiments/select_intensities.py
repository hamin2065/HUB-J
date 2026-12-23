"""Write single-factor rewrite configurations from calibration flip rates."""

import argparse
import json
from pathlib import Path

from hub_j.bias_library import load_bias_library
from hub_j.calibration import _build_flip_grid_configs_from_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flip_rates", type=Path, required=True)
    parser.add_argument("--bias_library", required=True)
    parser.add_argument("--library_name", default="hub_j")
    parser.add_argument("--judges", nargs="+", required=True, metavar="ALIAS=MODEL")
    parser.add_argument("--mode", choices=("individual", "holdout"), default="individual")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    judges = dict(item.split("=", 1) for item in args.judges)
    configs = _build_flip_grid_configs_from_data(
        data=json.loads(args.flip_rates.read_text(encoding="utf-8")),
        library_key=args.library_name,
        bias_lib=load_bias_library(args.bias_library),
        judge_short_to_full=judges,
        kinds=("combined" if args.mode == "individual" else "holdout",),
        source_label=args.flip_rates.name,
        include_single=True,
    )
    singles = [config for config in configs if config["kind"] == "single"]
    if not singles:
        parser.error("No single-factor configurations matched the input mode and judges.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(singles, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[CALIBRATION] Wrote {len(singles)} configurations to {args.out}")


if __name__ == "__main__":
    main()
