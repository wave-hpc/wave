import argparse
import os
import pickle
import sys
import time as _time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import pandas as pd

from vessim.visualization import (
    plot_budget_distribution,
    plot_carbon_analysis,
    plot_cluster_dashboard,
    plot_cluster_job_timeline,
    plot_frequency_timeline,
    plot_gantt_chart,
    plot_job_analysis,
    plot_job_metrics,
    plot_result_df,
)


SCHEDULERS_FILE = "schedulers.pkl"
RESULTS_CSV = "energy_simulation_result.csv"


def validate_results_dir(results_dir: str) -> Path:
    if not results_dir.strip():
        raise FileNotFoundError(
            "No results directory was provided. If using a shell variable, set it first with: "
            "latest=$(ls -td results/results_* | head -1)"
        )

    path = Path(results_dir).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Results directory does not exist: {path}")
    if not path.is_dir():
        raise FileNotFoundError(f"Expected a results directory, got a file: {path}")

    missing = [
        filename
        for filename in (SCHEDULERS_FILE, RESULTS_CSV)
        if not (path / filename).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"{path} is not a complete simulation results directory. "
            f"Missing: {', '.join(missing)}"
        )

    return path


def load_schedulers(results_dir: Path):
    schedulers_path = results_dir / SCHEDULERS_FILE
    with schedulers_path.open("rb") as f:
        return pickle.load(f)


def _run_plot_task(task_name, results_dir, df, schedulers):
    import os
    try:
        if task_name == "energy_results":
            plot_result_df(df, output_file=os.path.join(results_dir, "energy_results.png"), min_soc=0.2)
        elif task_name == "cluster_dashboard":
            plot_cluster_dashboard(df, schedulers, output_file=os.path.join(results_dir, "cluster_dashboard.png"), min_soc=0.2)
        elif task_name == "job_analysis":
            plot_job_analysis(schedulers, output_file=os.path.join(results_dir, "job_analysis.png"))
        elif task_name == "budget_distribution":
            plot_budget_distribution(df, schedulers, output_file=os.path.join(results_dir, "budget_distribution.png"))
        elif task_name == "frequency_timeline":
            plot_frequency_timeline(schedulers, output_file=os.path.join(results_dir, "frequency_timeline.png"))
        elif task_name == "carbon_analysis":
            plot_carbon_analysis(df, schedulers, plot_output=os.path.join(results_dir, "carbon_analysis.png"), csv_output=os.path.join(results_dir, "carbon_metrics.csv"))
        elif task_name == "job_metrics":
            plot_job_metrics(schedulers, output_file=os.path.join(results_dir, "job_metrics.png"))
        elif task_name == "cluster_job_timeline":
            plot_cluster_job_timeline(schedulers, output_file=os.path.join(results_dir, "cluster_job_timeline.png"))
        elif task_name.startswith("gantt_"):
            ctype = task_name[len("gantt_"):]
            for s in schedulers:
                if s.cluster_type == ctype:
                    plot_gantt_chart(s, output_file=os.path.join(results_dir, f"gantt_{ctype}.png"), max_nodes=20)
                    break
        return task_name, True, None
    except Exception as e:
        import traceback
        return task_name, False, str(e) + "\n" + traceback.format_exc()

def generate_plots(results_dir: str, schedulers=None) -> None:
    t0 = _time.time()
    results_dir = validate_results_dir(results_dir)
    if schedulers is None:
        schedulers = load_schedulers(results_dir)

    df = pd.read_csv(
        results_dir / RESULTS_CSV,
        index_col=0,
        parse_dates=True,
    )

    task_names = [
        "energy_results",
        "cluster_dashboard",
        "job_analysis",
        "budget_distribution",
        "frequency_timeline",
        "carbon_analysis",
        "job_metrics",
        "cluster_job_timeline",
    ]
    for scheduler in schedulers:
        task_names.append(f"gantt_{scheduler.cluster_type}")

    print(f"[{_time.time() - t0:.2f}s] Generating {len(task_names)} plots in parallel with ProcessPoolExecutor...")

    with ProcessPoolExecutor() as executor:
        futures = {
            executor.submit(_run_plot_task, name, results_dir, df, schedulers): name 
            for name in task_names
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                task_name, success, err = future.result()
                if not success:
                    print(f"Plot '{task_name}' failed: {err}")
            except Exception as e:
                print(f"Plot task '{name}' crashed: {e}")

    print(f"\n[{_time.time() - t0:.2f}s] All plots saved!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate plots for a simulation result directory.")
    parser.add_argument("results_dir", help="Path to a results_* directory.")
    args = parser.parse_args()
    try:
        generate_plots(args.results_dir)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
