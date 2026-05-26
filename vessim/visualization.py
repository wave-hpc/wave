from datetime import datetime
from typing import TYPE_CHECKING
import os

if TYPE_CHECKING:
    from vessim.wave.scheduler import JobQueueScheduler


def plot_gantt_chart(
    scheduler: 'JobQueueScheduler',
    output_file: str = "gantt_chart.png",
    max_nodes: int = 20
):
    """
    Create a Gantt chart showing job execution timeline.
    Auto-limits to max_nodes (default 20) for readability.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
    
    # Only show nodes that actually ran jobs, limited to max_nodes
    nodes_with_work = [
        name for name in sorted(scheduler.timeline.keys())
        if len(scheduler.timeline[name]) > 0
    ]
    nodes_to_plot = nodes_with_work[:max_nodes]
    
    all_times = []
    for node_name in nodes_to_plot:
        for start_time, end_time, job_id in scheduler.timeline[node_name]:
            all_times.append(start_time)
            if end_time:
                all_times.append(end_time)
    
    if not all_times:
        print(f"No timeline data to plot for {scheduler.cluster_type}")
        return
    
    ref_time = min(all_times)
    
    fig, ax = plt.subplots(figsize=(16, max(6, len(nodes_to_plot) * 0.4)))
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    
    for idx, node_name in enumerate(nodes_to_plot):
        for start_time, end_time, job_id in scheduler.timeline[node_name]:
            if end_time is None:
                continue
            start_hours = (start_time - ref_time).total_seconds() / 3600
            end_hours = (end_time - ref_time).total_seconds() / 3600
            duration_hours = end_hours - start_hours
            
            if job_id is None:
                ax.barh(idx, duration_hours, left=start_hours, height=0.8, 
                       color='lightgray', edgecolor='black', linewidth=0.3)
            else:
                color = colors[job_id % len(colors)]
                ax.barh(idx, duration_hours, left=start_hours, height=0.8,
                       color=color, edgecolor='black', linewidth=0.3)
    
    ax.set_yticks(range(len(nodes_to_plot)))
    ax.set_yticklabels(nodes_to_plot, fontsize=8)
    ax.set_xlabel('Time (hours)', fontsize=12)
    ax.set_ylabel('Nodes', fontsize=12)
    
    total_nodes = len(scheduler.timeline)
    shown = len(nodes_to_plot)
    title = f'{scheduler.cluster_type} — Gantt Chart ({shown}/{total_nodes} nodes shown)'
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, axis='x', alpha=0.3, linestyle='--')
    
    idle_patch = mpatches.Patch(color='lightgray', label='Idle')
    job_patch = mpatches.Patch(color=colors[0], label='Job Execution')
    ax.legend(handles=[idle_patch, job_patch], loc='upper right')
    
    fig.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Gantt chart saved to: {os.path.basename(output_file)}")
    plt.close(fig)


def plot_cluster_dashboard(df, schedulers, output_file: str = "cluster_dashboard.png", min_soc: float = 0.2):
    """
    Comprehensive 5-panel dashboard:
      1. Job Progress (completed jobs over time, per cluster)
      2. Cluster Utilization (% busy nodes over time)
      3. Power vs Budget (actual power vs budget ceiling)
      4. Battery State of Charge
      5. Cumulative CO₂ Emissions
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import pandas as pd
    import numpy as np
    
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    
    cluster_types = [s.cluster_type for s in schedulers]
    cluster_colors = {
        cluster_types[0]: '#3498db',  # Blue
        cluster_types[1]: '#e74c3c',  # Red
        cluster_types[2]: '#2ecc71',  # Green
    }
    # Fallback for more/fewer clusters
    palette = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
    for i, ct in enumerate(cluster_types):
        if ct not in cluster_colors:
            cluster_colors[ct] = palette[i % len(palette)]
    
    fig, axes = plt.subplots(5, 1, figsize=(14, 18), sharex=True)
    fig.suptitle('Multi-Cluster HPC Simulation Dashboard', fontsize=16, fontweight='bold', y=0.98)
    
    # ====== Panel 1: Job Progress ======
    ax = axes[0]
    for ct in cluster_types:
        col = f'{ct}_completed'
        if col in df.columns:
            ax.plot(df.index, df[col].ffill().fillna(0),
                    label=ct, color=cluster_colors[ct], linewidth=2)
    
    # Total completed (stacked)
    total_cols = [f'{ct}_completed' for ct in cluster_types if f'{ct}_completed' in df.columns]
    if total_cols:
        total = sum(df[c].ffill().fillna(0) for c in total_cols)
        ax.plot(df.index, total, label='Total', color='black', linewidth=2, linestyle='--', alpha=0.6)
    
    ax.set_ylabel('Jobs Completed')
    ax.set_title('Job Progress Over Time', fontweight='bold')
    ax.legend(loc='upper left', ncol=4, fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # ====== Panel 2: Cluster Utilization ======
    ax = axes[1]
    for ct in cluster_types:
        col = f'{ct}_util'
        if col in df.columns:
            util_pct = df[col].ffill().fillna(0) * 100
            ax.plot(df.index, util_pct, label=ct, color=cluster_colors[ct], linewidth=1.5, alpha=0.8)
    
    ax.axhline(y=100, color='red', linestyle=':', alpha=0.4, label='100%')
    ax.set_ylabel('Utilization (%)')
    ax.set_ylim(-5, 110)
    ax.set_title('Cluster Node Utilization', fontweight='bold')
    ax.legend(loc='upper right', ncol=4, fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # ====== Panel 3: Power vs Budget ======
    ax = axes[2]
    for ct in cluster_types:
        power_col = f'{ct}_power'
        budget_col = f'{ct}_budget'
        color = cluster_colors[ct]
        
        if power_col in df.columns:
            power_kw = df[power_col].ffill().fillna(0) / 1000
            ax.plot(df.index, power_kw, label=f'{ct} power', color=color, linewidth=1.5)
        
        if budget_col in df.columns:
            budget_kw = df[budget_col].ffill().fillna(0) / 1000
            ax.plot(df.index, budget_kw, label=f'{ct} budget', color=color, 
                    linewidth=1, linestyle='--', alpha=0.6)
    
    ax.set_ylabel('Power (kW)')
    ax.set_title('Cluster Power Draw vs Energy Budget', fontweight='bold')
    ax.legend(loc='upper right', ncol=3, fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # ====== Panel 4: Battery SoC ======
    ax = axes[3]
    soc_col = None
    for col in df.columns:
        if 'soc' in col.lower() or 'state_of_charge' in col.lower():
            soc_col = col
            break
    
    if soc_col:
        soc = df[soc_col].ffill() * 100
        ax.fill_between(df.index, soc, alpha=0.3, color='#2E8B57')
        ax.plot(df.index, soc, color='#2E8B57', linewidth=2, label='Battery SoC')
        ax.axhline(y=min_soc * 100, color='red', linestyle='--', alpha=0.7, label=f'Min ({min_soc*100:.0f}%)')
        ax.set_ylim(0, 105)
    else:
        ax.text(0.5, 0.5, 'No battery SoC data', transform=ax.transAxes, 
                ha='center', va='center', fontsize=12, color='gray')
    
    ax.set_ylabel('SoC (%)')
    ax.set_title('Battery State of Charge', fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # ====== Panel 5: CO₂ Emissions ======
    ax = axes[4]
    if 'co2' in df.columns:
        # CO₂ is stored as string tuples like "(123.45,)" in the CSV
        co2_raw = df['co2'].fillna(0)
        co2 = pd.to_numeric(
            co2_raw.astype(str).str.strip('(),').str.split(',').str[0],
            errors='coerce'
        ).fillna(0)
        co2_cumulative_kg = co2.cumsum() / 1000  # g → kg
        ax.fill_between(df.index, co2_cumulative_kg, alpha=0.3, color='#8e44ad')
        ax.plot(df.index, co2_cumulative_kg, color='#8e44ad', linewidth=2, label='Cumulative CO₂')
        ax.set_ylabel('CO₂ (kg)')
    else:
        ax.text(0.5, 0.5, 'No CO₂ data', transform=ax.transAxes, 
                ha='center', va='center', fontsize=12, color='gray')
    
    ax.set_title('Cumulative CO₂ Emissions', fontweight='bold')
    ax.set_xlabel('Time')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # X-axis formatting — auto-pick ticks for the time span
    locator = mdates.AutoDateLocator(minticks=5, maxticks=12)
    formatter = mdates.ConciseDateFormatter(locator)
    for a in axes:
        a.xaxis.set_major_locator(locator)
        a.xaxis.set_major_formatter(formatter)
    fig.autofmt_xdate(rotation=45)
    
    fig.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Cluster dashboard saved to: {os.path.basename(output_file)}")
    plt.close(fig)


def plot_job_analysis(schedulers, output_file: str = "job_analysis.png"):
    """
    Job-level statistical analysis:
      1. Job duration distribution (histogram per cluster)
      2. Node productivity (top N nodes by jobs completed)
      3. Top 20 nodes — busy vs idle time (stacked horizontal bars)
      4. Per-cluster summary — total busy vs idle hours
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
    
    cluster_types = [s.cluster_type for s in schedulers]
    palette = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
    cluster_colors = {ct: palette[i % len(palette)] for i, ct in enumerate(cluster_types)}

    # ── helper: compute busy seconds per node from timeline ──────────────────
    def _node_busy_idle(scheduler):
        """Returns {node_name: (busy_h, idle_h)} for each node in the scheduler."""
        # measure total simulation span from the timeline
        all_times = []
        for entries in scheduler.timeline.values():
            for start, end, _ in entries:
                if start:
                    all_times.append(start)
                if end:
                    all_times.append(end)
        if not all_times:
            return {}
        sim_start = min(all_times)
        sim_end = max(all_times)
        sim_total_h = (sim_end - sim_start).total_seconds() / 3600

        result = {}
        for node_name, entries in scheduler.timeline.items():
            busy_secs = sum(
                (end - start).total_seconds()
                for start, end, _ in entries
                if start is not None and end is not None
            )
            busy_h = busy_secs / 3600
            idle_h = max(0.0, sim_total_h - busy_h)
            result[node_name] = (busy_h, idle_h)
        return result

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    fig.suptitle('Job Execution Analysis', fontsize=16, fontweight='bold')

    # ====== Panel 1: Job Duration Distribution ======
    ax = axes[0, 0]
    all_durations = {}
    for scheduler in schedulers:
        ct = scheduler.cluster_type
        durations = [
            j.actual_t_exec
            for j in scheduler.job_queue.jobs
            if j.status == 'completed'
        ]
        all_durations[ct] = durations

    max_dur = max((max(d) if d else 0) for d in all_durations.values()) if all_durations else 1
    flat = [d for ds in all_durations.values() for d in ds]
    bins = np.linspace(0, min(max_dur, np.percentile(flat, 95) if flat else 1), 40)

    for ct in cluster_types:
        if all_durations.get(ct):
            ax.hist(all_durations[ct], bins=bins, alpha=0.5,
                    label=f'{ct} ({len(all_durations[ct])} jobs)',
                    color=cluster_colors[ct], edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Actual Model Execution Time (seconds)')
    ax.set_ylabel('Number of Jobs')
    ax.set_title('Job Duration Distribution', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ====== Panel 2: Node Productivity ======
    ax = axes[0, 1]

    node_data = []
    for scheduler in schedulers:
        ct = scheduler.cluster_type
        for node_name, node in scheduler.rm.nodes.items():
            if node.total_jobs_executed > 0:
                node_data.append((node_name, node.total_jobs_executed, ct))

    node_data.sort(key=lambda x: x[1], reverse=True)
    top_nodes = node_data[:20]

    if top_nodes:
        names   = [n[0] for n in top_nodes]
        counts  = [n[1] for n in top_nodes]
        colors_list = [cluster_colors[n[2]] for n in top_nodes]

        ax.barh(range(len(top_nodes)), counts, color=colors_list, edgecolor='black', linewidth=0.5)
        ax.set_yticks(range(len(top_nodes)))
        ax.set_yticklabels(names, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel('Jobs Completed')

        legend_handles = [mpatches.Patch(color=cluster_colors[ct], label=ct) for ct in cluster_types]
        ax.legend(handles=legend_handles, loc='lower right', fontsize=9)
    else:
        ax.text(0.5, 0.5, 'No completed jobs', transform=ax.transAxes,
                ha='center', va='center', fontsize=12, color='gray')

    ax.set_title('Top 20 Most Productive Nodes', fontweight='bold')
    ax.grid(True, axis='x', alpha=0.3)

    # ====== Panel 3: Random sample of nodes — Busy vs Idle time ======
    # Proportional to number of clusters: total_sample / n_clusters per cluster
    ax = axes[1, 0]
    import random as _random

    total_sample = 21
    n_clusters = len(schedulers)
    per_cluster = max(1, total_sample // n_clusters)

    sampled_nodes = []   # (node_name, busy_h, idle_h, cluster_type)
    for scheduler in schedulers:
        ct = scheduler.cluster_type
        busy_idle = _node_busy_idle(scheduler)
        candidates = [
            (name, bh, ih, ct)
            for name, (bh, ih) in busy_idle.items()
            if bh > 0
        ]
        k = min(per_cluster, len(candidates))
        sampled_nodes.extend(_random.sample(candidates, k))

    # Sort by cluster then by name for a tidy display
    sampled_nodes.sort(key=lambda x: (x[3], x[0]))

    if sampled_nodes:
        names_t     = [n[0] for n in sampled_nodes]
        busy_h      = [n[1] for n in sampled_nodes]
        idle_h      = [n[2] for n in sampled_nodes]
        ct_list     = [n[3] for n in sampled_nodes]
        busy_colors = [cluster_colors[ct] for ct in ct_list]

        ys = list(range(len(sampled_nodes)))
        ax.barh(ys, busy_h, color=busy_colors, edgecolor='black', linewidth=0.4, label='Busy')
        ax.barh(ys, idle_h, left=busy_h, color='lightgray', edgecolor='black', linewidth=0.4, label='Idle')

        # Labels inside bars: busy% in colored bar, idle% right-aligned in gray bar
        for yi, (bh, ih) in enumerate(zip(busy_h, idle_h)):
            total = bh + ih
            if total > 0:
                busy_pct = bh / total * 100
                idle_pct = ih / total * 100
                # busy %: right-aligned inside the colored segment
                if bh > 0:
                    ax.text(bh - total * 0.01, yi, f'{busy_pct:.0f}%',
                            ha='right', va='center', fontsize=7,
                            color='white', fontweight='bold')
                # idle %: right-aligned inside the gray segment
                if ih > 0:
                    ax.text(bh + ih - total * 0.01, yi, f'{idle_pct:.0f}%',
                            ha='right', va='center', fontsize=7,
                            color='#555555', fontweight='bold')

        ax.set_yticks(ys)
        ax.set_yticklabels(names_t, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel('Time (hours)')

        idle_patch = mpatches.Patch(color='lightgray', label='Idle')
        cluster_handles = [mpatches.Patch(color=cluster_colors[ct], label=f'{ct} (busy)') for ct in cluster_types]
        ax.legend(handles=cluster_handles + [idle_patch], loc='lower right', fontsize=8)
    else:
        ax.text(0.5, 0.5, 'No timeline data', transform=ax.transAxes,
                ha='center', va='center', fontsize=12, color='gray')

    ax.set_title(f'{per_cluster} Random Nodes per Cluster — Busy vs Idle Time', fontweight='bold')
    ax.grid(True, axis='x', alpha=0.3)

    # ====== Panel 4: Per-cluster summary — total busy vs idle hours ======
    ax = axes[1, 1]

    cluster_summary = {}   # ct -> (total_busy_h, total_idle_h)
    for scheduler in schedulers:
        ct = scheduler.cluster_type
        busy_idle = _node_busy_idle(scheduler)
        total_busy = sum(b for b, _ in busy_idle.values())
        total_idle = sum(i for _, i in busy_idle.values())
        cluster_summary[ct] = (total_busy, total_idle)

    if cluster_summary:
        cts     = list(cluster_summary.keys())
        busy_v  = [cluster_summary[ct][0] for ct in cts]
        idle_v  = [cluster_summary[ct][1] for ct in cts]
        x       = np.arange(len(cts))
        w       = 0.5

        bars_b = ax.bar(x, busy_v, width=w, label='Busy',
                        color=[cluster_colors[ct] for ct in cts], edgecolor='black', linewidth=0.5)
        bars_i = ax.bar(x, idle_v, width=w, bottom=busy_v, label='Idle',
                        color='lightgray', edgecolor='black', linewidth=0.5)

        # Annotate utilisation % on each stacked bar
        for xi, ct in enumerate(cts):
            total = busy_v[xi] + idle_v[xi]
            if total > 0:
                pct = busy_v[xi] / total * 100
                ax.text(xi, total + total * 0.01, f'{pct:.1f}%',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(cts, fontsize=10)
        ax.set_ylabel('Node-Hours')
        ax.set_title('Per-Cluster Total Busy vs Idle Node-Hours', fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, axis='y', alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No timeline data', transform=ax.transAxes,
                ha='center', va='center', fontsize=12, color='gray')

    fig.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Job analysis saved to: {os.path.basename(output_file)}")
    plt.close(fig)


def plot_result_df(df, output_file: str = "simulation_results.png", min_soc: float = 0.3):
    """
    Original 4-panel energy plot.
    Shows: Actor Power, Delta Power, Battery SoC, Grid Power.
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import pandas as pd
    
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=True)
    
    # Panel 1: Actor Power (aggregated by cluster type)
    ax1 = axes[0]
    
    # Find power_meters columns and aggregate by cluster prefix
    power_cols = [col for col in df.columns if 'power_meters.' in col]
    
    # Pre-aggregated per-cluster power columns (from custom monitor fns)
    cluster_power_cols = [col for col in df.columns if col.endswith('_power')]
    
    if power_cols:
        # Extract unique cluster prefixes (e.g., "arm_a64fx", "x86_epyc", "gpu_a100")
        import re
        prefixes = {}
        for col in power_cols:
            # Match pattern like "power_meters.arm_a64fx-123"
            match = re.search(r'power_meters\.([a-zA-Z0-9_]+)-\d+', col)
            if match:
                prefix = match.group(1)
                if prefix not in prefixes:
                    prefixes[prefix] = []
                prefixes[prefix].append(col)
        
        cluster_palette = {
            'arm_a64fx': '#3498db',
            'x86_epyc': '#e74c3c',
            'gpu_a100': '#2ecc71',
        }
        fallback_colors = ['#f39c12', '#9b59b6', '#1abc9c', '#e67e22']
        
        total_power = None
        for i, (prefix, cols) in enumerate(sorted(prefixes.items())):
            cluster_sum = df[cols].fillna(0).sum(axis=1).abs()
            color = cluster_palette.get(prefix, fallback_colors[i % len(fallback_colors)])
            ax1.plot(df.index, cluster_sum / 1000, label=f'{prefix} ({len(cols)} nodes)',
                     color=color, linewidth=1.5, alpha=0.85)
            if total_power is None:
                total_power = cluster_sum.copy()
            else:
                total_power += cluster_sum
        
        if total_power is not None:
            ax1.plot(df.index, total_power / 1000, label='Total HPC',
                     color='black', linewidth=2, linestyle='--', alpha=0.6)
        
        # Add PV generation if available
        pv_col = [col for col in df.columns if 'Generator' in col and '.p' in col]
        if pv_col:
            pv_power = df[pv_col[0]].fillna(0).abs() / 1000
            ax1.fill_between(df.index, pv_power, alpha=0.15, color='#f1c40f', label='PV Generation')
            ax1.plot(df.index, pv_power, color='#f1c40f', linewidth=1, alpha=0.6)
        
        ax1.set_ylabel('Power (kW)')
    elif cluster_power_cols:
        # Use pre-aggregated per-cluster power columns (detailed_state=False)
        cluster_palette = {
            'arm_a64fx': '#3498db',
            'x86_epyc': '#e74c3c',
            'gpu_a100': '#2ecc71',
        }
        fallback_colors = ['#f39c12', '#9b59b6', '#1abc9c', '#e67e22']
        
        total_power = None
        for i, col in enumerate(sorted(cluster_power_cols)):
            prefix = col.replace('_power', '')
            power_kw = df[col].ffill().fillna(0) / 1000
            color = cluster_palette.get(prefix, fallback_colors[i % len(fallback_colors)])
            ax1.plot(df.index, power_kw, label=prefix,
                     color=color, linewidth=1.5, alpha=0.85)
            if total_power is None:
                total_power = power_kw.copy()
            else:
                total_power += power_kw
        
        if total_power is not None:
            ax1.plot(df.index, total_power, label='Total HPC',
                     color='black', linewidth=2, linestyle='--', alpha=0.6)
        
        pv_col = [col for col in df.columns if 'Generator' in col and '.p' in col]
        if pv_col:
            pv_power = df[pv_col[0]].fillna(0).abs() / 1000
            ax1.fill_between(df.index, pv_power, alpha=0.15, color='#f1c40f', label='PV Generation')
            ax1.plot(df.index, pv_power, color='#f1c40f', linewidth=1, alpha=0.6)
        
        ax1.set_ylabel('Power (kW)')
    elif 'p_delta' in df.columns:
        ax1.plot(df.index, -df['p_delta'].fillna(0) / 1000, label='Total Consumption', color='#4169E1', linewidth=1.5)
        ax1.set_ylabel('Power (kW)')
    
    if 'battery_power_w' in df.columns:
        batt_power = -df['battery_power_w'].fillna(0) / 1000
        ax1.plot(df.index, batt_power, color='#e67e22', linewidth=1.5, label='Battery Output')
        
    ax1.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax1.set_title('Actor Power (Aggregated by Cluster)', fontweight='bold')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Panel 2: Delta Power
    ax2 = axes[1]
    if 'p_delta' in df.columns:
        p_delta = df['p_delta'].fillna(0) / 1000
        ax2.fill_between(df.index, p_delta, 0, where=(p_delta >= 0), color='#90EE90', alpha=0.7, label='Surplus')
        ax2.fill_between(df.index, p_delta, 0, where=(p_delta < 0), color='#FF6B6B', alpha=0.7, label='Deficit')
        ax2.plot(df.index, p_delta, color='black', linewidth=0.5, alpha=0.5)
    ax2.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax2.set_ylabel('Power (kW)')
    ax2.set_title('Delta Power', fontweight='bold')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # Panel 3: Battery SoC
    ax3 = axes[2]
    soc_col = None
    for col in df.columns:
        if 'soc' in col.lower() or 'state_of_charge' in col.lower():
            soc_col = col
            break
    if soc_col:
        soc = df[soc_col].ffill() * 100
        ax3.plot(df.index, soc, color='#2E8B57', linewidth=2, label='SoC')
        ax3.axhline(y=min_soc * 100, color='gray', linestyle='--', alpha=0.7)
        ax3.set_ylim(0, 105)
    ax3.set_ylabel('SoC (%)')
    ax3.set_title('Battery State of Charge', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # Panel 4: Grid Power
    ax4 = axes[3]
    if 'p_delta' in df.columns:
        grid_power = -df['p_delta'].fillna(0) / 1000
        ax4.fill_between(df.index, grid_power, 0, where=(grid_power >= 0), color='#FF6B6B', alpha=0.7, label='Import (from grid)')
        ax4.fill_between(df.index, grid_power, 0, where=(grid_power < 0), color='#90EE90', alpha=0.7, label='Export (to grid)')
        ax4.plot(df.index, grid_power, color='black', linewidth=0.5, alpha=0.5)
    ax4.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax4.set_ylabel('Power (kW)')
    ax4.set_title('Grid Power', fontweight='bold')
    ax4.set_xlabel('Time')
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)
    
    locator = mdates.AutoDateLocator(minticks=5, maxticks=12)
    formatter = mdates.ConciseDateFormatter(locator)
    for ax in axes:
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)
    fig.autofmt_xdate(rotation=45)
    
    fig.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Energy results saved to: {os.path.basename(output_file)}")
    plt.close(fig)
    return fig


def plot_frequency_timeline(
    schedulers,
    output_file: str = "frequency_timeline.png",
):
    """
    Plot DVFS frequency over time for the single busiest node of each cluster.

    For every cluster scheduler the node with the most completed jobs is
    selected.  Its ``frequency_history`` (recorded in ``ComputeNode``) is
    drawn as a step plot so abrupt frequency changes are clearly visible.

    Args:
        schedulers: list of ``JobQueueScheduler`` (one per cluster).
        output_file: path for the saved PNG.
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    n_clusters = len(schedulers)
    palette = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']

    fig, axes = plt.subplots(n_clusters, 1, figsize=(16, 5 * n_clusters), sharex=True)
    if n_clusters == 1:
        axes = [axes]

    fig.suptitle(
        'DVFS Frequency Timeline — Busiest Node per Cluster',
        fontsize=16, fontweight='bold', y=0.98,
    )

    for idx, scheduler in enumerate(schedulers):
        ax = axes[idx]
        ct = scheduler.cluster_type
        color = palette[idx % len(palette)]

        # Pick the single node with the most completed jobs
        busiest = max(
            scheduler.rm.nodes.values(),
            key=lambda n: n.total_jobs_executed,
            default=None,
        )

        if busiest is None or busiest.total_jobs_executed == 0 or not busiest.frequency_history:
            ax.text(
                0.5, 0.5, f'No jobs completed on {ct}',
                transform=ax.transAxes, ha='center', va='center',
                fontsize=12, color='gray',
            )
            ax.set_title(f'{ct}', fontweight='bold')
            continue

        times = [t for t, _ in busiest.frequency_history]
        freqs = [f if f is not None else 0.0 for _, f in busiest.frequency_history]

        label = f'{busiest.name} ({busiest.total_jobs_executed} jobs)'
        ax.step(times, freqs, where='post', linewidth=1.5,
                color=color, label=label, alpha=0.85)

        # Reference line for base frequency
        base_freq = scheduler.dvfs_policy.base_frequency_ghz
        ax.axhline(y=base_freq, color='gray', linestyle=':', alpha=0.5,
                    label=f'Base freq ({base_freq} GHz)')

        ax.set_ylabel('Frequency (GHz)')
        ax.set_title(f'{ct}', fontweight='bold')
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time')

    # Time-axis formatting
    locator = mdates.AutoDateLocator(minticks=5, maxticks=12)
    formatter = mdates.ConciseDateFormatter(locator)
    for a in axes:
        a.xaxis.set_major_locator(locator)
        a.xaxis.set_major_formatter(formatter)
    fig.autofmt_xdate(rotation=45)

    fig.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Frequency timeline saved to: {os.path.basename(output_file)}")
    plt.close(fig)


def plot_budget_distribution(df, schedulers, output_file: str = "budget_distribution.png"):
    """
    3-panel chart showing energy budget distribution over time:
      1. Stacked area — budget per cluster (kW)
      2. Budget vs actual power per cluster (line overlay)
      3. Budget sources breakdown (renewable + battery + grid)
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import pandas as pd
    import numpy as np

    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    cluster_types = [s.cluster_type for s in schedulers]
    palette = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
    cluster_colors = {ct: palette[i % len(palette)] for i, ct in enumerate(cluster_types)}

    fig, axes = plt.subplots(3, 1, figsize=(14, 14), sharex=True)
    fig.suptitle('Energy Budget Distribution', fontsize=16, fontweight='bold', y=0.98)

    # ====== Panel 1: Stacked area — budget per cluster ======
    ax = axes[0]
    budget_series = {}
    for ct in cluster_types:
        col = f'{ct}_budget'
        if col in df.columns:
            budget_series[ct] = df[col].ffill().fillna(0) / 1000  # W → kW

    if budget_series:
        labels = list(budget_series.keys())
        data = np.array([budget_series[ct].values for ct in labels])
        colors = [cluster_colors[ct] for ct in labels]
        ax.stackplot(df.index, data, labels=labels, colors=colors, alpha=0.7)
        # Total budget line
        total = sum(budget_series.values())
        ax.plot(df.index, total, color='black', linewidth=2, linestyle='--', alpha=0.7, label='Total budget')

    ax.set_ylabel('Budget (kW)')
    ax.set_title('Budget Allocation per Cluster (stacked)', fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)

    # ====== Panel 2: Budget vs actual power (per cluster, overlaid) ======
    ax = axes[1]
    for ct in cluster_types:
        color = cluster_colors[ct]
        budget_col = f'{ct}_budget'
        power_col = f'{ct}_power'

        if budget_col in df.columns:
            budget_kw = df[budget_col].ffill().fillna(0) / 1000
            ax.plot(df.index, budget_kw, color=color, linewidth=1.5, linestyle='--',
                    alpha=0.7, label=f'{ct} budget')

        if power_col in df.columns:
            power_kw = df[power_col].ffill().fillna(0) / 1000
            ax.fill_between(df.index, power_kw, alpha=0.2, color=color)
            ax.plot(df.index, power_kw, color=color, linewidth=1, alpha=0.9,
                    label=f'{ct} power')

    ax.set_ylabel('Power (kW)')
    ax.set_title('Budget Ceiling vs Actual Power per Cluster', fontweight='bold')
    ax.legend(loc='upper right', ncol=2, fontsize=8)
    ax.grid(True, alpha=0.3)

    # ====== Panel 3: Budget sources (PV + battery + grid) ======
    ax = axes[2]

    # Reconstruct sources from the total budget and known signals
    # We have soc data and can detect grid hours from budget jumps
    # Best approach: use total budget + PV column + battery SOC to estimate
    pv_col = [c for c in df.columns if 'Generator' in c and '.p' in c]
    soc_col = None
    for c in df.columns:
        if 'soc' in c.lower():
            soc_col = c
            break

    total_budget_kw = None
    if budget_series:
        total_budget_kw = sum(budget_series.values())

    if pv_col and total_budget_kw is not None:
        pv_power = df[pv_col[0]].fillna(0).abs() / 1000  # kW
        if 'budget_battery_w' in df.columns and 'budget_grid_w' in df.columns:
            battery_power = df['budget_battery_w'].fillna(0).abs() / 1000
            grid_power = df['budget_grid_w'].fillna(0).abs() / 1000
            
            ax.fill_between(df.index, grid_power, alpha=0.5,
                            color='#e74c3c', label='Grid')
            ax.fill_between(df.index, grid_power, grid_power + pv_power, alpha=0.5,
                            color='#f1c40f', label='Renewable (PV)')
            ax.fill_between(df.index, grid_power + pv_power, grid_power + pv_power + battery_power, alpha=0.5,
                            color='#2ecc71', label='Battery')
            ax.plot(df.index, total_budget_kw, color='black', linewidth=1.5,
                    linestyle='--', alpha=0.7, label='Total budget')
        else:
            # Budget that is not PV is grouped as battery + grid contribution.
            non_pv = (total_budget_kw - pv_power).clip(lower=0)

            ax.fill_between(df.index, non_pv, alpha=0.5,
                            color='#8e44ad', label='Battery + Grid')
            ax.fill_between(df.index, non_pv, non_pv + pv_power, alpha=0.5,
                            color='#f1c40f', label='Renewable (PV)')
            ax.plot(df.index, total_budget_kw, color='black', linewidth=1.5,
                    linestyle='--', alpha=0.7, label='Total budget')
    elif total_budget_kw is not None:
        ax.plot(df.index, total_budget_kw, color='black', linewidth=2, label='Total budget')
    else:
        ax.text(0.5, 0.5, 'No budget data available', transform=ax.transAxes,
                ha='center', va='center', fontsize=12, color='gray')

    ax.set_ylabel('Power (kW)')
    ax.set_title('Budget Sources: Grid, Renewable, and Battery', fontweight='bold')
    ax.set_xlabel('Time')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)

    # Time axis formatting
    locator = mdates.AutoDateLocator(minticks=5, maxticks=12)
    formatter = mdates.ConciseDateFormatter(locator)
    for a in axes:
        a.xaxis.set_major_locator(locator)
        a.xaxis.set_major_formatter(formatter)
    fig.autofmt_xdate(rotation=45)

    fig.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Budget distribution saved to: {os.path.basename(output_file)}")
    plt.close(fig)


def plot_carbon_analysis(
    df,
    schedulers,
    plot_output: str = "carbon_analysis.png",
    csv_output: str = "carbon_metrics.csv",
    monitor_step_size_s: int = 60,
):
    """
    Per-cluster energy and CO₂ analysis.

    Computes:
    - Cumulative energy consumed per cluster (kWh) — tracked by each scheduler.
    - CO₂ emitted per cluster (g → kg cumulative) — proportionally attributed
      from the system-wide CO₂ based on each cluster's share of total power.
    - Carbon intensity per cluster (gCO₂/kWh).

    Saves a ``csv_output`` with per-step and cumulative values, and a 3-panel
    ``plot_output`` PNG.

    Args:
        df: Monitor CSV loaded as a DataFrame (output of ``monitor.to_csv()``).
        schedulers: List of ``JobQueueScheduler`` instances.
        plot_output: Path for the PNG plot.
        csv_output: Path for the per-cluster metrics CSV.
        monitor_step_size_s: Monitor step size in seconds (default 60).
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import pandas as pd
    import numpy as np

    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    cluster_types = [s.cluster_type for s in schedulers]
    palette = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
    cluster_colors = {ct: palette[i % len(palette)] for i, ct in enumerate(cluster_types)}

    # ── Parse total system CO₂ from monitor (stored as tuple string "(val,)") ──
    co2_series = pd.Series(0.0, index=df.index)
    if 'co2' in df.columns:
        co2_series = pd.to_numeric(
            df['co2'].fillna(0).astype(str).str.strip('(),').str.split(',').str[0],
            errors='coerce',
        ).fillna(0)

    # ── Per-cluster power at each monitor step ──────────────────────────────
    power = {}
    for ct in cluster_types:
        col = f'{ct}_power'
        if col in df.columns:
            power[ct] = df[col].ffill().fillna(0)
        else:
            power[ct] = pd.Series(0.0, index=df.index)

    total_power = sum(power.values())

    # ── Per-step energy per cluster (kWh) ──────────────────────────────────
    step_dt_h = monitor_step_size_s / 3600
    step_energy = {ct: power[ct] / 1000 * step_dt_h for ct in cluster_types}  # kWh per step

    # ── Cumulative energy per cluster — prefer scheduler's own accumulator ──
    # The monitor records scheduler.total_energy_wh / 1000 at each 60 s mark.
    # Use it directly if available, otherwise fall back to step integral.
    cumulative_energy = {}
    for ct in cluster_types:
        energy_col = f'{ct}_energy_kwh'
        if energy_col in df.columns:
            cumulative_energy[ct] = df[energy_col].ffill().fillna(0)
        else:
            cumulative_energy[ct] = step_energy[ct].cumsum()

    # ── CO₂ attribution per cluster (proportional to power share) ──────────
    step_co2_g = {}  # gCO₂ per step, per cluster
    for ct in cluster_types:
        fraction = power[ct].where(total_power > 0, 0) / total_power.where(total_power > 0, 1)
        step_co2_g[ct] = co2_series * fraction

    cumulative_co2_kg = {ct: step_co2_g[ct].cumsum() / 1000 for ct in cluster_types}

    # ── Carbon intensity per cluster (gCO₂/kWh) — rolling ──────────────────
    # Avoid div-by-zero: only compute where cumulative energy > 0
    co2_intensity = {}
    for ct in cluster_types:
        cum_e = cumulative_energy[ct].replace(0, np.nan)
        co2_intensity[ct] = (cumulative_co2_kg[ct] * 1000) / cum_e  # gCO₂/kWh

    # ── Save CSV ──────────────────────────────────────────────────────────────
    out = pd.DataFrame(index=df.index)
    out['co2_total_g'] = co2_series
    out['co2_total_kg_cumulative'] = co2_series.cumsum() / 1000
    out['total_energy_kwh'] = sum(step_energy.values()).cumsum()
    for ct in cluster_types:
        out[f'{ct}_power_w'] = power[ct]
        out[f'{ct}_step_energy_kwh'] = step_energy[ct]
        out[f'{ct}_energy_kwh_cumulative'] = cumulative_energy[ct]
        out[f'{ct}_step_co2_g'] = step_co2_g[ct]
        out[f'{ct}_co2_kg_cumulative'] = cumulative_co2_kg[ct]
        out[f'{ct}_co2_intensity_gco2_per_kwh'] = co2_intensity[ct]
    out.to_csv(csv_output)
    print(f"✅ Carbon metrics saved to: {os.path.basename(csv_output)}")

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(14, 15), sharex=True)
    fig.suptitle('Cluster Energy & Carbon Footprint Analysis', fontsize=16, fontweight='bold', y=0.98)

    # Panel 1: Cumulative energy per cluster
    ax = axes[0]
    total_e = None
    for ct in cluster_types:
        color = cluster_colors[ct]
        ax.plot(df.index, cumulative_energy[ct], label=f'{ct}', color=color, linewidth=2)
        total_e = cumulative_energy[ct] if total_e is None else total_e + cumulative_energy[ct]

    if total_e is not None:
        ax.plot(df.index, total_e, label='Total', color='black', linewidth=2,
                linestyle='--', alpha=0.6)

    ax.set_ylabel('Energy (kWh)')
    ax.set_title('Cumulative Energy Consumed per Cluster', fontweight='bold')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)

    # Panel 2: Cumulative CO₂ per cluster
    ax = axes[1]
    total_co2 = None
    for ct in cluster_types:
        color = cluster_colors[ct]
        ax.plot(df.index, cumulative_co2_kg[ct], label=f'{ct}', color=color, linewidth=2)
        total_co2 = cumulative_co2_kg[ct] if total_co2 is None else total_co2 + cumulative_co2_kg[ct]

    if total_co2 is not None:
        ax.fill_between(df.index, total_co2, alpha=0.07, color='gray')
        ax.plot(df.index, total_co2, label='Total', color='black', linewidth=2,
                linestyle='--', alpha=0.6)

    ax.set_ylabel('CO₂ (kg)')
    ax.set_title('Cumulative CO₂ Emissions per Cluster\n(attributed proportionally to power draw, grid-only)', fontweight='bold')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)

    # Panel 3: Carbon intensity per cluster (gCO₂/kWh)
    ax = axes[2]
    for ct in cluster_types:
        color = cluster_colors[ct]
        ax.plot(df.index, co2_intensity[ct].fillna(0), label=f'{ct}', color=color,
                linewidth=1.5, alpha=0.85)

    ax.set_ylabel('Carbon Intensity (gCO₂/kWh)')
    ax.set_title('Effective Carbon Intensity per Cluster', fontweight='bold')
    ax.set_xlabel('Time')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)

    # Time axis
    locator = mdates.AutoDateLocator(minticks=5, maxticks=12)
    formatter = mdates.ConciseDateFormatter(locator)
    for a in axes:
        a.xaxis.set_major_locator(locator)
        a.xaxis.set_major_formatter(formatter)
    fig.autofmt_xdate(rotation=45)

    # Final summary annotation
    summary_lines = ["Final totals:"]
    for ct in cluster_types:
        e_final = cumulative_energy[ct].iloc[-1] if len(cumulative_energy[ct]) > 0 else 0
        co2_final = cumulative_co2_kg[ct].iloc[-1] if len(cumulative_co2_kg[ct]) > 0 else 0
        summary_lines.append(f"  {ct}: {e_final:,.0f} kWh | {co2_final:.1f} kg CO₂")
    axes[1].text(
        0.01, 0.97, "\n".join(summary_lines),
        transform=axes[1].transAxes, fontsize=8, va='top', ha='left',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.8),
    )

    fig.tight_layout()
    fig.savefig(plot_output, dpi=150, bbox_inches='tight')
    print(f"✅ Carbon analysis plot saved to: {os.path.basename(plot_output)}")
    plt.close(fig)

def plot_job_metrics(schedulers, output_file: str = "job_metrics.png"):
    """
    Plots the Job SLA and Contention Metrics from the exported CSVs.
    Shows the Stretch Factor distribution by Priority, its relationship with
    predicted execution time, and actual model runtime vs observed runtime.
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    import os

    dfs = []
    for scheduler in schedulers:
        ct = scheduler.cluster_type
        csv_file = os.path.join(getattr(scheduler, 'out_dir', ''), f"jobs_metrics_{ct}.csv")
        if os.path.exists(csv_file):
            df = pd.read_csv(csv_file)
            df['Cluster'] = ct
            dfs.append(df)
            
    if not dfs:
        print(f"⚠️ No jobs_metrics CSVs found to plot {os.path.basename(output_file)}")
        return
        
    all_data = pd.concat(dfs, ignore_index=True)
    if 'Actual_Model_Exec_Time_s' not in all_data.columns and 'Predicted_Exec_Time_s' in all_data.columns:
        all_data['Actual_Model_Exec_Time_s'] = all_data['Predicted_Exec_Time_s']

    numeric_cols = [
        'Priority',
        'Initial_Frequency_GHz',
        'Final_Frequency_GHz',
        'Frequency_Changes',
        'Stretch_Factor',
        'Predicted_Exec_Time_s',
        'Actual_Model_Exec_Time_s',
        'Actual_Compute_Cycles',
        'Actual_Runtime_Overhead_s',
        'Real_Exec_Time_s',
        'Prediction_Error_s',
        'Prediction_Error_Pct',
        'Runtime_Error_Factor',
    ]
    for col in numeric_cols:
        if col in all_data.columns:
            all_data[col] = pd.to_numeric(all_data[col], errors='coerce')
    all_data = all_data.replace([np.inf, -np.inf], np.nan)

    clusters = all_data['Cluster'].dropna().unique()
    colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(clusters))))
    cluster_colors = {ct: colors[idx] for idx, ct in enumerate(clusters)}
    
    fig, axes = plt.subplots(1, 3, figsize=(22, 6))
    fig.suptitle('Job SLA and Contention Metrics', fontsize=16, fontweight='bold')
    
    # ====== Panel 1: Stretch Factor by Priority ======
    ax = axes[0]
    priority_data = all_data[['Priority', 'Stretch_Factor']].dropna()
    if priority_data.empty:
        ax.text(0.5, 0.5, 'No priority/stretch data', transform=ax.transAxes,
                ha='center', va='center', fontsize=12, color='gray')
    else:
        priorities = sorted(priority_data['Priority'].unique())
        box_data = [
            priority_data[priority_data['Priority'] == p]['Stretch_Factor']
            for p in priorities
        ]
        bp = ax.boxplot(box_data, patch_artist=True)
        priority_colors = {1: '#2ecc71', 2: '#f1c40f', 3: '#e74c3c'}
        for patch, priority in zip(bp['boxes'], priorities):
            patch.set_facecolor(priority_colors.get(priority, '#95a5a6'))
            patch.set_alpha(0.7)

        ax.set_xticklabels([f"P{int(p)}" for p in priorities])
        ax.set_ylabel('Stretch Factor (Real+Wait / Ideal)')
        ax.set_xlabel('Job Priority')
        ax.set_title('Stretch Factor Distribution by Priority', fontweight='bold')
        ax.grid(True, axis='y', alpha=0.3)
        ax.axhline(y=1.0, color='g', linestyle='--', alpha=0.5, label='Perfect (1.0)')
        ax.legend(loc='upper right')

    # ====== Panel 2: Stretch Factor vs Predicted Execution Time ======
    ax = axes[1]
    runtime_data = all_data[['Cluster', 'Predicted_Exec_Time_s', 'Stretch_Factor']].dropna()
    runtime_data = runtime_data[runtime_data['Predicted_Exec_Time_s'] > 0]

    if runtime_data.empty:
        ax.text(0.5, 0.5, 'No runtime/stretch data', transform=ax.transAxes,
                ha='center', va='center', fontsize=12, color='gray')
    else:
        for ct in clusters:
            subset = runtime_data[runtime_data['Cluster'] == ct]
            if subset.empty:
                continue
            ax.scatter(
                subset['Predicted_Exec_Time_s'],
                subset['Stretch_Factor'],
                alpha=0.35,
                label=ct,
                color=cluster_colors[ct],
                s=16,
            )

        x = runtime_data['Predicted_Exec_Time_s'].to_numpy(dtype=float)
        y = runtime_data['Stretch_Factor'].to_numpy(dtype=float)
        use_log_x = x.min() > 0 and (x.max() / x.min()) >= 20

        if len(x) >= 2 and not np.allclose(x, x[0]):
            if use_log_x:
                fit_x = np.log10(x)
                line_x = np.geomspace(x.min(), x.max(), 200)
                slope, intercept = np.polyfit(fit_x, y, 1)
                line_y = slope * np.log10(line_x) + intercept
                corr = np.corrcoef(fit_x, y)[0, 1]
                ax.set_xscale('log')
                trend_label = f'Linear trend on log-runtime (r={corr:.2f})'
            else:
                line_x = np.linspace(x.min(), x.max(), 200)
                slope, intercept = np.polyfit(x, y, 1)
                line_y = slope * line_x + intercept
                corr = np.corrcoef(x, y)[0, 1]
                trend_label = f'Linear trend (r={corr:.2f})'

            ax.plot(line_x, line_y, color='black', linestyle='--', linewidth=2, label=trend_label)

        if runtime_data['Predicted_Exec_Time_s'].nunique() >= 4:
            bin_edges = (
                np.geomspace(x.min(), x.max(), 7)
                if use_log_x
                else np.linspace(x.min(), x.max(), 7)
            )
            bin_edges = np.unique(bin_edges)
            if len(bin_edges) >= 3:
                binned = runtime_data.copy()
                binned['Runtime_Bin'] = pd.cut(
                    binned['Predicted_Exec_Time_s'],
                    bins=bin_edges,
                    include_lowest=True,
                )
                median_trend = (
                    binned.groupby('Runtime_Bin', observed=False)[
                        ['Predicted_Exec_Time_s', 'Stretch_Factor']
                    ]
                    .median()
                    .dropna()
                )
                if not median_trend.empty:
                    ax.plot(
                        median_trend['Predicted_Exec_Time_s'],
                        median_trend['Stretch_Factor'],
                        color='#8e44ad',
                        linewidth=2.5,
                        marker='o',
                        label='Median by runtime bin',
                    )

        ax.axhline(y=1.0, color='g', linestyle='--', alpha=0.4, label='Perfect (1.0)')
        ax.set_xlabel('Predicted Execution Time (s)')
        ax.set_ylabel('Stretch Factor')
        ax.set_title('Stretch Factor vs Predicted Execution Time', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    # ====== Panel 3: Actual Model vs Real Execution Time ======
    ax = axes[2]
    overhead_data = all_data[['Cluster', 'Actual_Model_Exec_Time_s', 'Real_Exec_Time_s']].dropna()
    if overhead_data.empty:
        ax.text(0.5, 0.5, 'No actual/real runtime data', transform=ax.transAxes,
                ha='center', va='center', fontsize=12, color='gray')
    else:
        for ct in clusters:
            subset = overhead_data[overhead_data['Cluster'] == ct]
            if subset.empty:
                continue
            ax.scatter(
                subset['Actual_Model_Exec_Time_s'],
                subset['Real_Exec_Time_s'],
                alpha=0.5,
                label=ct,
                color=cluster_colors[ct],
                s=15,
            )

        max_val = max(
            overhead_data['Actual_Model_Exec_Time_s'].max(),
            overhead_data['Real_Exec_Time_s'].max(),
        )
        ax.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='No Overhead (y=x)')

        ax.set_xlabel('Actual Model Execution Time (s)')
        ax.set_ylabel('Real Execution Time (s)')
        ax.set_title('Actual Model vs Real Execution Time (Contention)', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    
    fig.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Job metrics saved to: {os.path.basename(output_file)}")
    plt.close(fig)

def plot_cluster_job_timeline(schedulers, output_file: str = "cluster_job_timeline.png"):
    """
    Cluster-level Gantt-style chart showing job execution order.
    Jobs are packed into abstract "lanes" using broken_barh for clean rendering.
    Colored by priority: 1=low, 2=normal, 3=high.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import matplotlib.dates as mdates
    from datetime import timedelta

    color_map = {1: '#2ecc71', 2: '#f1c40f', 3: '#e74c3c'}

    # ── 1. Pre-process: collect jobs and pack into lanes ──────────────────
    cluster_data = []

    for scheduler in schedulers:
        ct = scheduler.cluster_type
        jobs_to_plot = []
        for job in scheduler.job_queue.jobs:
            if job.status in ['running', 'completed'] and job.start_time is not None:
                start = job.start_time
                if hasattr(job, 'completion_time') and job.completion_time is not None:
                    end = job.completion_time
                else:
                    duration = job.actual_t_exec or job.remaining_time
                    end = start + timedelta(seconds=duration)
                jobs_to_plot.append((start, end, job))

        jobs_to_plot.sort(key=lambda x: x[0])

        # Greedy interval packing
        lanes = []       # end-time of last job in each lane
        job_lanes = []   # (lane_idx, start, end, job)
        for start, end, job in jobs_to_plot:
            placed = False
            for i, lane_end in enumerate(lanes):
                if start >= lane_end:
                    lanes[i] = end
                    job_lanes.append((i, start, end, job))
                    placed = True
                    break
            if not placed:
                lanes.append(end)
                job_lanes.append((len(lanes) - 1, start, end, job))

        cluster_data.append({
            'ct': ct,
            'n_jobs': len(jobs_to_plot),
            'job_lanes': job_lanes,
            'num_lanes': len(lanes),
        })

    # ── 2. Figure layout ─────────────────────────────────────────────────
    n_clusters = len(schedulers)
    panel_h = 6  # fixed comfortable height per cluster
    fig, axes = plt.subplots(n_clusters, 1, figsize=(18, panel_h * n_clusters))
    if n_clusters == 1:
        axes = [axes]

    fig.suptitle('Cluster-Level Job Execution Timeline',
                 fontsize=16, fontweight='bold', y=0.99)

    # ── 3. Draw each cluster ─────────────────────────────────────────────
    for idx, data in enumerate(cluster_data):
        ax = axes[idx]
        ct = data['ct']
        job_lanes = data['job_lanes']
        num_lanes = data['num_lanes']
        n_jobs = data['n_jobs']

        if not job_lanes:
            ax.text(0.5, 0.5, f'No jobs executed on {ct}',
                    transform=ax.transAxes, ha='center', va='center',
                    fontsize=12, color='gray')
            ax.set_title(f'{ct}', fontweight='bold')
            continue

        # Group bars by priority so we batch-draw with broken_barh per lane
        # This is much faster and cleaner than thousands of individual barh calls
        bar_height = 0.8
        for lane_idx, start, end, job in job_lanes:
            priority = getattr(job, 'priority', 2)
            color = color_map.get(priority, '#95a5a6')

            start_num = mdates.date2num(start)
            width = mdates.date2num(end) - start_num

            ax.broken_barh(
                [(start_num, width)],
                (lane_idx - bar_height / 2, bar_height),
                facecolors=color,
                edgecolors='none',
                alpha=0.85,
            )

        ax.set_ylim(-0.5, num_lanes - 0.5)
        ax.set_yticks([])
        ax.set_ylabel(f'Lanes ({num_lanes})')
        ax.set_title(f'{ct}  —  {n_jobs} jobs in {num_lanes} lanes', fontweight='bold')
        ax.grid(True, axis='x', alpha=0.3, linestyle='--')
        ax.set_xlabel('Time')

    # ── 4. Legend & formatting ───────────────────────────────────────────
    legend_elements = [
        mpatches.Patch(facecolor=color_map[1], label='Priority 1 (Low)'),
        mpatches.Patch(facecolor=color_map[2], label='Priority 2 (Normal)'),
        mpatches.Patch(facecolor=color_map[3], label='Priority 3 (High)'),
    ]
    axes[0].legend(handles=legend_elements, loc='upper right', ncol=3, fontsize=10)

    for a in axes:
        locator = mdates.AutoDateLocator(minticks=5, maxticks=12)
        formatter = mdates.ConciseDateFormatter(locator)
        a.xaxis.set_major_locator(locator)
        a.xaxis.set_major_formatter(formatter)

    fig.autofmt_xdate(rotation=45)
    fig.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Cluster job timeline saved to: {os.path.basename(output_file)}")
    plt.close(fig)
