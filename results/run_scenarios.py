#!/usr/bin/env python3
"""Run predefined WAVE simulation scenarios."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SIMULATION = ROOT / "results" / "simulation_energy.py"


SCENARIOS: dict[str, list[str]] = {
    "fifo-renewable": [
        "--scheduling-policy", "fifo",
        "--dvfs-policy", "adaptive",
        "--budget-policy", "daytime-renewable",
        "--allocation-strategy", "compute-prioritized",
    ],
    "priority-renewable": [
        "--scheduling-policy", "priority",
        "--dvfs-policy", "adaptive",
        "--budget-policy", "daytime-renewable",
        "--allocation-strategy", "compute-prioritized",
    ],
    "eft-renewable": [
        "--scheduling-policy", "eft",
        "--dvfs-policy", "adaptive",
        "--budget-policy", "daytime-renewable",
        "--allocation-strategy", "compute-prioritized",
    ],
    "priority-grid": [
        "--scheduling-policy", "priority",
        "--dvfs-policy", "adaptive",
        "--budget-policy", "grid",
        "--allocation-strategy", "compute-prioritized",
    ],
    "priority-min-power-renewable": [
        "--scheduling-policy", "priority",
        "--dvfs-policy", "min-power",
        "--budget-policy", "daytime-renewable",
        "--allocation-strategy", "compute-prioritized",
    ],
    "priority-max-throughput-grid": [
        "--scheduling-policy", "priority",
        "--dvfs-policy", "max-throughput",
        "--budget-policy", "grid",
        "--allocation-strategy", "compute-prioritized",
    ],
    "priority-default-allocation": [
        "--scheduling-policy", "priority",
        "--dvfs-policy", "adaptive",
        "--budget-policy", "daytime-renewable",
        "--allocation-strategy", "default",
    ],
    "eft-dvfs-carbon": [
        "--scheduling-policy", "eft-dvfs",
        "--dvfs-policy", "adaptive",
        "--budget-policy", "carbon-minimizing",
        "--allocation-strategy", "compute-prioritized",
    ],
}

def selected_scenarios(selection: str) -> list[str]:
    if selection in SCENARIOS:
        return [selection]
    valid = sorted(SCENARIOS)
    raise ValueError(f"Unknown scenario '{selection}'. Valid choices: {', '.join(valid)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "selection",
        nargs="?",
        default="priority-renewable",
        help="Scenario to run. Default: priority-renewable.",
    )
    parser.add_argument(
        "--system",
        default="deucalion_macc",
        help="System key from datasets/supercomputers.json.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip plot generation. By default every scenario generates plots.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Run remaining scenarios if one scenario fails.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available scenarios.",
    )
    return parser.parse_args()


def print_available() -> None:
    print("Scenarios:")
    for name, options in SCENARIOS.items():
        print(f"  {name}: {' '.join(options)}")


def main() -> int:
    args = parse_args()
    if args.list:
        print_available()
        return 0

    try:
        names = selected_scenarios(args.selection)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    failures = 0
    for index, name in enumerate(names, start=1):
        command = [sys.executable, str(SIMULATION), args.system, *SCENARIOS[name]]
        if args.no_plots:
            command.append("--no-plots")

        print(f"\n[{index}/{len(names)}] Running scenario: {name}")
        print(" ".join(command))

        if args.dry_run:
            continue

        result = subprocess.run(command, cwd=ROOT)
        if result.returncode != 0:
            failures += 1
            if not args.continue_on_error:
                return result.returncode

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
