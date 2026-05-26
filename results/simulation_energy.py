import os
import json
import argparse
import warnings
import asyncio
import logging
import pickle
import sys

import time as _time
_t0 = _time.time()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from datetime import datetime
from vessim.actor import ComputingSystem, Generator
from vessim.controller import Monitor
from vessim.cosim import Environment
from vessim.policy import DefaultMicrogridPolicy
from vessim.power_meter import ComputeNode
from vessim.signal import HistoricalSignal
from vessim.storage import NewBattery
from vessim.wave.cluster import JobQueue
from vessim.wave.energy import EnergyScheduler
from vessim.wave.energy.budget_policy import (
    CarbonMinimizingBudgetPolicy,
    DaytimeRenewableBudgetPolicy,
    GridBudgetPolicy,
)
from vessim.wave.energy.dvfs import *
from vessim.wave.energy.strategy import DefaultAllocationStrategy, ComputePrioritizedStrategy
from vessim.wave.resource_manager import ResourceManager
from vessim.wave.scheduler import JobQueueScheduler
from vessim.wave.scheduler.policies import *

import vessim.wave.scheduler.cluster_scheduler as scheduler_module

print(f"[{_time.time()-_t0:.2f}s] Imports done")

scheduler_module.SILENT = True

DATASETS_DIR = os.path.join(ROOT_DIR, "datasets")
SIM_START = "2023-06-01 12:00:00"
SCHEDULERS_FILE = "schedulers.pkl"

os.makedirs(os.path.join(ROOT_DIR, "results"), exist_ok=True)

# ============================================================================
# NODE & COMPUTING SYSTEM CONFIG
# ============================================================================

with open(os.path.join(DATASETS_DIR, "node_config.json"), encoding="utf-8") as f:
    node_config = json.load(f)

print(f"[{_time.time()-_t0:.2f}s] Node config loaded: {list(node_config.keys())}")

with open(os.path.join(DATASETS_DIR, "supercomputers.json"), encoding="utf-8") as f:
    supercomputers = json.load(f)

print(f"[{_time.time()-_t0:.2f}s] Supercomputers loaded: {list(supercomputers.keys())}")


def load_clusters(supercomputers_config, system_name):
    if system_name not in supercomputers_config:
        raise ValueError(
            f"Supercomputer '{system_name}' not found. Available: {list(supercomputers_config.keys())}"
        )

    return [
        {"type": cluster_type, "num_nodes": num_nodes}
        for cluster_type, num_nodes in supercomputers_config[system_name].items()
    ]

def build_dvfs_policy(policy_name, freq_table, base_frequency):
    if policy_name == "fixed":
        return FixedFrequencyDVFSPolicy(
            frequencies=freq_table,
            base_frequency_ghz=base_frequency,
        )
    if policy_name == "max-throughput":
        return MaxThroughputDVFSPolicy(
            frequencies=freq_table,
            base_frequency_ghz=base_frequency,
        )
    if policy_name == "min-power":
        return MinPowerDVFSPolicy(
            frequencies=freq_table,
            base_frequency_ghz=base_frequency,
        )
    if policy_name == "adaptive":
        return AdaptiveDVFSPolicy(
            frequencies=freq_table,
            base_frequency_ghz=base_frequency,
        )
    raise ValueError(f"Unknown DVFS policy: {policy_name}")


def build_scheduling_policy(policy_name, cluster_mem_bw_gb_s, eft_dvfs_alpha, eft_dvfs_beta):
    if policy_name == "fifo":
        return FIFOPolicy()
    if policy_name == "priority":
        return PriorityPolicy()
    if policy_name == "sjf":
        return SJFPolicy(cluster_mem_bw_gb_s=cluster_mem_bw_gb_s)
    if policy_name == "ljf":
        return LJFPolicy(cluster_mem_bw_gb_s=cluster_mem_bw_gb_s)
    if policy_name == "eft":
        return EFTPolicy(cluster_mem_bw_gb_s=cluster_mem_bw_gb_s)
    if policy_name == "eft-dvfs":
        return EFT_DVFSPolicy(
            alpha=eft_dvfs_alpha,
            beta=eft_dvfs_beta,
            cluster_mem_bw_gb_s=cluster_mem_bw_gb_s,
        )
    raise ValueError(f"Unknown scheduling policy: {policy_name}")


def build_allocation_strategy(strategy_name):
    if strategy_name == "default":
        return DefaultAllocationStrategy()
    if strategy_name == "compute-prioritized":
        return ComputePrioritizedStrategy()
    raise ValueError(f"Unknown allocation strategy: {strategy_name}")


def build_budget_policy(args):
    if args.budget_policy == "grid":
        return GridBudgetPolicy(grid_power_limit=args.grid_power_limit)
    if args.budget_policy == "daytime-renewable":
        return DaytimeRenewableBudgetPolicy(
            grid_power_limit=args.grid_power_limit,
            day_hours=(8, 20),
            pv_charge_fraction=args.pv_charge_fraction,
            day_grid_fraction=args.day_grid_fraction,
            night_grid_fraction=args.night_grid_fraction,
        )
    if args.budget_policy == "carbon-minimizing":
        return CarbonMinimizingBudgetPolicy(
            grid_power_limit=args.grid_power_limit,
            carbon_intensity_threshold_g_per_kwh=args.carbon_grid_threshold,
            day_hours=(8, 20),
            pv_charge_fraction=args.pv_charge_fraction,
            low_carbon_grid_fraction=args.low_carbon_grid_fraction,
            high_carbon_grid_fraction=args.high_carbon_grid_fraction,
        )
    raise ValueError(f"Unknown budget policy: {args.budget_policy}")


def parse_args(systems):
    parser = argparse.ArgumentParser(description="Run the Vessim HPC energy simulation.")
    parser.add_argument(
        "system",
        nargs="?",
        choices=systems,
        help="Supercomputer to simulate. If omitted, an interactive prompt is shown.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Run only the simulation and skip plot generation.",
    )
    parser.add_argument(
        "--adaptive-step",
        dest="adaptive_step",
        action="store_true",
        default=True,
        help="Allow schedulers to use sub-60s steps for job completions. Enabled by default.",
    )
    parser.add_argument(
        "--no-adaptive-step",
        dest="adaptive_step",
        action="store_false",
        help="Disable adaptive scheduler steps and keep the scheduler at its fixed base step.",
    )
    parser.add_argument(
        "--microgrid-step-size",
        type=int,
        default=60,
        help="Microgrid step size in seconds. Use 1 with --adaptive-step for high-resolution energy accounting.",
    )
    parser.add_argument(
        "--energy-scheduler-step-size",
        type=int,
        default=300,
        help="Energy budget redistribution step size in seconds.",
    )
    parser.add_argument(
        "--budget-policy",
        choices=["grid", "daytime-renewable", "carbon-minimizing"],
        default="carbon-minimizing",
        help="Energy budget policy used to expose compute power.",
    )
    parser.add_argument(
        "--allocation-strategy",
        choices=["default", "compute-prioritized"],
        default="compute-prioritized",
        help="Cross-cluster energy budget allocation strategy.",
    )
    parser.add_argument(
        "--scheduling-policy",
        choices=["fifo", "priority", "sjf", "ljf", "eft", "eft-dvfs"],
        default="eft-dvfs",
        help="Per-cluster job scheduling policy.",
    )
    parser.add_argument(
        "--dvfs-policy",
        choices=["fixed", "max-throughput", "adaptive", "min-power"],
        default="adaptive",
        help="Node frequency-selection policy.",
    )
    parser.add_argument(
        "--eft-dvfs-alpha",
        type=float,
        default=0.1,
        help="Runtime weight for --scheduling-policy eft-dvfs.",
    )
    parser.add_argument(
        "--eft-dvfs-beta",
        type=float,
        default=0.9,
        help="Energy weight for --scheduling-policy eft-dvfs.",
    )
    parser.add_argument(
        "--grid-power-limit",
        type=float,
        default=200_000,
        help="Maximum grid power available in low-carbon windows, in W.",
    )
    parser.add_argument(
        "--carbon-grid-threshold",
        type=float,
        default=120.0,
        help=(
            "Only expose grid budget when carbon intensity is at or below this "
            "gCO2/kWh threshold. Use 0 for a pure renewable/battery run, which "
            "can take a very long simulated time."
        ),
    )
    parser.add_argument(
        "--low-carbon-grid-fraction",
        type=float,
        default=1.0,
        help="Fraction of --grid-power-limit exposed when carbon intensity is below threshold.",
    )
    parser.add_argument(
        "--high-carbon-grid-fraction",
        type=float,
        default=0.0,
        help="Fraction of --grid-power-limit exposed when carbon intensity is above threshold.",
    )
    parser.add_argument(
        "--pv-charge-fraction",
        type=float,
        default=0.7,
        help="Fraction of PV reserved for battery charging by carbon/daytime-aware policies.",
    )
    parser.add_argument(
        "--day-grid-fraction",
        type=float,
        default=0.5,
        help="Fraction of --grid-power-limit exposed during daytime by --budget-policy daytime-renewable.",
    )
    parser.add_argument(
        "--night-grid-fraction",
        type=float,
        default=1.0,
        help="Fraction of --grid-power-limit exposed at night by --budget-policy daytime-renewable.",
    )
    parser.add_argument(
        "--start-nodes-on",
        dest="start_nodes_off",
        action="store_false",
        default=True,
        help="Keep all nodes powered on at simulation start. Default starts nodes off.",
    )
    parser.add_argument(
        "--runtime-prediction-error-rate",
        type=float,
        default=0.50,
        help="Relative error rate used to sample actual job runtime from predicted runtime.",
    )
    parser.add_argument(
        "--runtime-prediction-seed",
        type=int,
        default=42,
        help="Base seed for deterministic runtime prediction errors.",
    )
    parser.add_argument(
        "--scheduler-debug-log",
        dest="scheduler_debug_log",
        action="store_true",
        default=True,
        help="Export scheduler_debug_events_<cluster>.csv files. Enabled by default.",
    )
    parser.add_argument(
        "--no-scheduler-debug-log",
        dest="scheduler_debug_log",
        action="store_false",
        help="Disable scheduler debug event CSV export.",
    )
    parser.add_argument(
        "--verbose-scheduler",
        dest="scheduler_silent",
        action="store_false",
        default=True,
        help="Print periodic scheduler progress and job submission/completion messages.",
    )
    parser.add_argument(
        "--silent-scheduler",
        dest="scheduler_silent",
        action="store_true",
        help="Suppress scheduler progress messages. Enabled by default.",
    )
    return parser.parse_args()


print("=== Vessim HPC Simulation ===")
systems = list(supercomputers.keys())
print("Select a supercomputer to simulate:")
for i, sys_name in enumerate(systems):
    print(f"  {i + 1}. {sys_name}")

args = parse_args(systems)
scheduler_module.SILENT = args.scheduler_silent
selected_system = None
if args.system:
    selected_system = args.system
    print(f"Auto-selected via CLI: {selected_system}")
else:
    while True:
        try:
            choice = input(f"Enter your choice (1-{len(systems)}): ")
            idx = int(choice) - 1
            if 0 <= idx < len(systems):
                selected_system = systems[idx]
                break
            else:
                print("Invalid number.")
        except ValueError:
            print("Please enter a valid integer.")

CLUSTERS = load_clusters(supercomputers, selected_system)

# ============================================================================
# ENVIRONMENT
# ============================================================================

environment = Environment(sim_start=SIM_START)

# ============================================================================
# CLUSTER DEFINITIONS
# ============================================================================
schedulers = []
all_compute_nodes = []

for idx, cluster_def in enumerate(CLUSTERS):
    ctype = cluster_def["type"]
    n_nodes = cluster_def["num_nodes"]
    cfg = node_config[ctype]
    freq = cfg["base_frequency_ghz"]
    freq_table = {float(f): float(p) for f, p in cfg["frequencies"].items()}
    
    # Load specific dataset for this cluster
    jobs_filename = f"jobs_{selected_system}_{ctype}.csv"
    jobs_file_path = os.path.join(DATASETS_DIR, jobs_filename)
    
    if not os.path.exists(jobs_file_path):
        print(f"\nERROR: Dataset {jobs_filename} not found!")
        print(f"Please run 'python datasets/gen_jobs.py' first and select '{selected_system}'.\n")
        sys.exit(1)
        
    job_queue = JobQueue.from_csv(
        filepath=jobs_file_path,
        start_time=SIM_START,
    )
    print(f"[{_time.time()-_t0:.2f}s] [{ctype}] Loaded {job_queue.total_jobs()} jobs")
    
    # Resource manager and compute nodes
    rm = ResourceManager(nodes=[])
    
    nodes = [
        ComputeNode(
            max_p=cfg["max_power_w"],
            idle_p=cfg["idle_power_w"],
            name=f"{ctype}-{i}",
            resource_manager=rm,
            base_frequency_ghz=freq,
        )
        for i in range(n_nodes)
    ]
    
    rm.nodes = {node.name: node for node in nodes}
    rm._idle_nodes = set(node.name for node in nodes)

    if args.start_nodes_off:
        sim_start_dt = datetime.fromisoformat(SIM_START)
        for node in nodes:
            node.power_off(sim_start_dt)
        rm._idle_nodes = set()
        rm._off_nodes = set(node.name for node in nodes)
    
    dvfs_policy = build_dvfs_policy(args.dvfs_policy, freq_table, freq)
    scheduling_policy = build_scheduling_policy(
        args.scheduling_policy,
        cfg.get("memory_bandwidth_gb_s", 100.0),
        args.eft_dvfs_alpha,
        args.eft_dvfs_beta,
    )
    
    # Scheduler
    scheduler = JobQueueScheduler(
        job_queue=job_queue,
        resource_manager=rm,
        node_failure_rate=0.0,
        node_downtime_range=(120.0, 600.0),   
        failure_seed=42 + idx,
        runtime_prediction_error_rate=args.runtime_prediction_error_rate,
        runtime_prediction_seed=args.runtime_prediction_seed + idx,
        cluster_type=ctype,
        scheduling_policy=scheduling_policy,
        dvfs_policy=dvfs_policy,
        node_config = node_config,
        step_size=60,
        auto_stop=True, 
        adaptive_step=args.adaptive_step,
        debug_logging_enabled=args.scheduler_debug_log,
    )
    
    schedulers.append(scheduler)
    all_compute_nodes.extend(nodes)
    print(f"[{_time.time()-_t0:.2f}s] [{ctype}] Cluster ready: {n_nodes} nodes ({cfg['idle_power_w']}W idle, {cfg['max_power_w']}W max)")

# ============================================================================
# ENERGY INFRASTRUCTURE
# ============================================================================

signal = HistoricalSignal.from_dataset(
    dataset="historical_data.csv",
    data_dir=DATASETS_DIR,
    params={"scale": 400000, "scale_columns": ["pv_gen"]}  # 200kW peak renewable (only scale pv_gen)
)
print(f"[{_time.time()-_t0:.2f}s] Solar signal loaded")

input_battery = {
    'state_of_charge_min': 0.2,
    'state_of_charge_max': 0.8,
    'battery_energy_max': 2000 * 1000,       # 2 MWh
    'charge_efficiency': 0.95,
    'discharge_efficiency': 0.95,
    'p_charge_max': 500 * 1000,              # 500 kW
    'p_discharge_max': 500 * 1000,           # 500 kW
    'initial_battery_energy': 1000 * 1000,   # 1 MWh initial
    'final_battery_energy': 1000 * 1000
}
battery = NewBattery(input_battery)
print(f"[{_time.time()-_t0:.2f}s] Battery created (2MWh, 500kW max discharge)")

# ============================================================================
# ENERGY SCHEDULER & POLICY
# ============================================================================

policy = DefaultMicrogridPolicy(
    mode="grid-connected",
    # WAVE budget policies may reserve renewable power for storage before
    # exposing the remaining budget to compute. In grid-connected mode, that
    # dispatch command should be applied even when aggregate demand is positive,
    # with the grid serving the uncovered load.
    constrain_charge_power_to_delta=False,
)

alloc_strategy = build_allocation_strategy(args.allocation_strategy)
budget_policy = build_budget_policy(args)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
sched_policy_name = schedulers[0].scheduling_policy.__class__.__name__ if schedulers else "UnknownPolicy"
dvfs_policy_name = schedulers[0].dvfs_policy.__class__.__name__ if schedulers else "UnknownDVFS"
RESULTS_DIR = os.path.join(ROOT_DIR, "results", f"results_{timestamp}_{selected_system}_{sched_policy_name}_{dvfs_policy_name}_{budget_policy.__class__.__name__}_{alloc_strategy.__class__.__name__}")
os.makedirs(RESULTS_DIR, exist_ok=True)

for scheduler in schedulers:
    scheduler.out_dir = RESULTS_DIR

config_dict = {
    "timestamp": timestamp,
    "sim_start": SIM_START,
    "supercomputer": selected_system,
    "clusters": CLUSTERS,
    "scheduling_policy": sched_policy_name,
    "scheduling_policy_key": args.scheduling_policy,
    "dvfs_policy": dvfs_policy_name,
    "dvfs_policy_key": args.dvfs_policy,
    "alloc_strategy": alloc_strategy.__class__.__name__,
    "alloc_strategy_key": args.allocation_strategy,
    "budget_policy": budget_policy.__class__.__name__,
    "budget_policy_key": args.budget_policy,
    "budget_policy_details": {
        "grid_power_limit": getattr(budget_policy, "grid_power_limit", None),
        "carbon_intensity_threshold_g_per_kwh": getattr(
            budget_policy,
            "carbon_intensity_threshold_g_per_kwh",
            None,
        ),
        "day_hours": getattr(budget_policy, "day_hours", None),
        "pv_charge_fraction": getattr(budget_policy, "pv_charge_fraction", None),
        "day_grid_fraction": getattr(budget_policy, "day_grid_fraction", None),
        "night_grid_fraction": getattr(budget_policy, "night_grid_fraction", None),
        "low_carbon_grid_fraction": getattr(budget_policy, "low_carbon_grid_fraction", None),
        "high_carbon_grid_fraction": getattr(budget_policy, "high_carbon_grid_fraction", None),
    },
    "battery": input_battery,
    "node_failure_rate": 0.0,
    "node_downtime_range": (120.0, 600.0),
    "actual_runtime_model": "work_based_cycles_plus_overhead",
    "runtime_prediction_error_rate": args.runtime_prediction_error_rate,
    "runtime_prediction_seed": args.runtime_prediction_seed,
    "scheduler_step_size_s": 60,
    "scheduler_adaptive_step": args.adaptive_step,
    "scheduler_debug_log": args.scheduler_debug_log,
    "start_nodes_off": args.start_nodes_off,
    "energy_scheduler_step_size_s": args.energy_scheduler_step_size,
    "microgrid_step_size_s": args.microgrid_step_size,
    "microgrid_charge_power_constrained_to_surplus": policy.constrain_charge_power_to_delta,
    "eft_dvfs_alpha": args.eft_dvfs_alpha,
    "eft_dvfs_beta": args.eft_dvfs_beta,
}
with open(os.path.join(RESULTS_DIR, "config.json"), "w") as f:
    json.dump(config_dict, f, indent=4)

energy_scheduler = EnergyScheduler(
    renewable_signal=signal,
    battery=battery,
    cluster_schedulers=schedulers,
    node_config=node_config,
    alloc_strategy=alloc_strategy,
    budget_policy=budget_policy,
    policy=policy,
    step_size=args.energy_scheduler_step_size,
)
print(f"[{_time.time()-_t0:.2f}s] EnergyScheduler created")

# ============================================================================
# COMPUTING SYSTEM & MONITOR
# ============================================================================

computing_system = ComputingSystem(all_compute_nodes, pue=1.3, detailed_state=False)

monitor = Monitor(co2_signal=signal, storage=battery, step_size=60)
for scheduler in schedulers:
    rm = scheduler.rm
    ctype = scheduler.cluster_type
    _s = scheduler  # capture for closure
    monitor.add_monitor_fn(lambda time, _rm=rm, _ct=ctype, _sched=_s: {
        f'{_ct}_busy': len(_rm.get_busy_nodes()),
        f'{_ct}_completed': _sched.jobs_completed,
        f'{_ct}_pending': len(_sched._get_pending_jobs()),
        f'{_ct}_running': _rm.get_running_jobs_count(),
        f'{_ct}_power': _sched.get_current_power(),
        f'{_ct}_budget': _sched.energy_budget or 0,
        f'{_ct}_util': _rm.get_cluster_utilization(),
        f'{_ct}_energy_kwh': _sched.total_energy_wh / 1000,
    })

monitor.add_monitor_fn(lambda time: {
    'budget_renewable_w': energy_scheduler.last_budget_info.get('renewable_power_w', 0),
    'budget_battery_w': energy_scheduler.last_budget_info.get('battery_discharge_power_w', 0),
    'budget_grid_w': energy_scheduler.last_budget_info.get('grid_power_w', 0),
    'charge_reserve_w': energy_scheduler.last_budget_info.get('charge_reserve_w', 0),
    'budget_carbon_intensity_g_per_kwh': energy_scheduler.last_budget_info.get('carbon_intensity_g_per_kwh', 0),
    'budget_low_carbon_grid_allowed': energy_scheduler.last_budget_info.get('low_carbon_grid_allowed', False),
})

# ============================================================================
# MICROGRID
# ============================================================================

environment.add_microgrid(
    actors=[
        computing_system,
        Generator(signal, column="pv_gen"),
    ],
    controllers=[monitor, energy_scheduler] + schedulers,
    storage=battery,
    step_size=args.microgrid_step_size,
    policy=policy,
)
print(f"[{_time.time()-_t0:.2f}s] Microgrid added")
print(f"\n[{_time.time()-_t0:.2f}s] Starting simulation...")

# ============================================================================
# RUN
# ============================================================================

simulation_interrupted = False

try:
    environment.run()
except KeyboardInterrupt:
    simulation_interrupted = True
    print(f"\n[{_time.time()-_t0:.2f}s] Simulation interrupted; saving partial results.")
finally:
    for scheduler in schedulers:
        scheduler.finalize()

status_label = "Interrupted" if simulation_interrupted else "Complete"
print(f"\n[{_time.time()-_t0:.2f}s] Simulation {status_label}")
for scheduler in schedulers:
    stats = scheduler.get_stats()
    ctype = scheduler.cluster_type.upper()
    print(f"\n[{ctype}] SIMULATION STATISTICS")
    print(f"  ├─ Jobs:  {stats['completed']} completed, {stats['failed']} failed, {stats['total']} total")
    print(f"  ├─ Nodes: {stats['busy_nodes']} busy, {stats['idle_nodes']} idle, {stats['down_nodes']} down, {stats['total_nodes']} total")
    print(f"  └─ Usage: {stats['utilization']:.1%} utilization, {stats['total_jobs_executed']} node-jobs executed")

monitor.to_csv(os.path.join(RESULTS_DIR, "energy_simulation_result.csv"))
print(f"\nResults saved to {os.path.join(RESULTS_DIR, 'energy_simulation_result.csv')}")

for scheduler in schedulers:
    scheduler.energy_scheduler = None

with open(os.path.join(RESULTS_DIR, SCHEDULERS_FILE), "wb") as f:
    pickle.dump(schedulers, f)

if args.no_plots:
    print(f"\n[{_time.time()-_t0:.2f}s] Plot generation skipped.")
    print(f"Run plots later with: python results/plot_energy.py {RESULTS_DIR}")
else:
    from plot_energy import generate_plots

    generate_plots(RESULTS_DIR, schedulers)

# Suppress asyncio warnings
import sys
import atexit
def suppress_asyncio_warnings():
    sys.stderr = open(os.devnull, 'w')
atexit.register(suppress_asyncio_warnings)
