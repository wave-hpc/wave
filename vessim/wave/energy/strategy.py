"""
Energy allocation strategies across cluster schedulers.

   Strategies receive live `ClusterSnapshot` objects and split the total compute
   budget among clusters. Edit this file when changing inter-cluster budget
   allocation priorities; edit `budget_policy.py` when changing how the total
   budget is produced.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vessim.wave.scheduler import JobQueueScheduler


@dataclass
class ClusterSnapshot:
    scheduler: JobQueueScheduler
    cluster_type: str
    total_nodes: int
    powered_on_nodes: int       # Nodes that are IDLE or BUSY.
    busy_nodes: int
    idle_power_per_node: float  # Watts.
    max_power_per_node: float   # Dynamic watts at max frequency.
    current_power: float        # Measured watts.
    is_done: bool               # Cluster has finished all jobs.
    has_pending_jobs: bool      # Queue still contains pending jobs.


class EnergyAllocationStrategy(ABC):

    @abstractmethod
    def allocate(
        self,
        total_budget: float,
        snapshots: list[ClusterSnapshot],
    ) -> dict[JobQueueScheduler, float]:
        """
        Distribute total budget across clusters.

           Returns:
              Mapping from each scheduler to its allocated budget in watts.
        """


class DefaultAllocationStrategy(EnergyAllocationStrategy):
    """
    Default two-phase allocation strategy.

       Phase 1 assigns each active cluster an idle-power floor. Phase 2
       distributes the remaining budget proportionally to max dynamic demand.
    """

    def allocate(
        self,
        total_budget: float,
        snapshots: list[ClusterSnapshot],
    ) -> dict[JobQueueScheduler, float]:

        allocations: dict[JobQueueScheduler, float] = {}

        # Phase 1: idle power floor for powered-on nodes.
        idle_demands: dict[JobQueueScheduler, float] = {}
        total_idle = 0.0
        for snap in snapshots:
            if snap.is_done:
                idle_demands[snap.scheduler] = 0.0
            else:
                idle = snap.idle_power_per_node * snap.powered_on_nodes
                idle_demands[snap.scheduler] = idle
                total_idle += idle

        # If budget cannot cover idle demand, distribute proportionally.
        if total_budget <= total_idle:
            for snap in snapshots:
                if total_idle > 0:
                    proportion = idle_demands[snap.scheduler] / total_idle
                else:
                    proportion = 0.0
                allocations[snap.scheduler] = total_budget * proportion
            return allocations

        # Phase 2: distribute remaining budget by dynamic demand.
        remaining_budget = total_budget - total_idle

        dynamic_demands: dict[JobQueueScheduler, float] = {}
        total_dynamic = 0.0
        for snap in snapshots:
            if snap.is_done:
                dynamic_demands[snap.scheduler] = 0.0
            else:
                dyn = snap.max_power_per_node * snap.total_nodes
                dynamic_demands[snap.scheduler] = dyn
                total_dynamic += dyn

        for snap in snapshots:
            base = idle_demands[snap.scheduler]
            if total_dynamic > 0 and remaining_budget > 0:
                dyn_share = remaining_budget * (dynamic_demands[snap.scheduler] / total_dynamic)
            else:
                dyn_share = 0.0
            allocations[snap.scheduler] = base + dyn_share

        return allocations


class ComputePrioritizedStrategy(EnergyAllocationStrategy):
    """
    Prioritizes computation over idle power.

       First, cover currently busy nodes. Then allocate remaining budget to
       clusters with pending work. Idle nodes that cannot be funded receive no
       budget, so the cluster scheduler can power them off.
    """

    def allocate(
        self,
        total_budget: float,
        snapshots: list[ClusterSnapshot],
    ) -> dict[JobQueueScheduler, float]:

        allocations: dict[JobQueueScheduler, float] = {}

        # Phase 1: cover currently running computation.
        busy_demands: dict[JobQueueScheduler, float] = {}
        total_busy_demand = 0.0
        for snap in snapshots:
            if snap.is_done:
                busy_demands[snap.scheduler] = 0.0
            else:
                # Use measured power for busy nodes already running.
                busy_demands[snap.scheduler] = snap.current_power
                total_busy_demand += snap.current_power

        # If budget cannot cover running computation, distribute proportionally.
        if total_budget <= total_busy_demand:
            for snap in snapshots:
                if total_busy_demand > 0:
                    proportion = busy_demands[snap.scheduler] / total_busy_demand
                else:
                    proportion = 0.0
                allocations[snap.scheduler] = total_budget * proportion
            return allocations

        # Phase 2: send remaining budget to clusters with pending jobs.
        remaining = total_budget - total_busy_demand

        growth_demands: dict[JobQueueScheduler, float] = {}
        total_growth = 0.0
        for snap in snapshots:
            if snap.is_done or not snap.has_pending_jobs:
                growth_demands[snap.scheduler] = 0.0
            else:
                # Extra power this cluster could use if all available nodes ran jobs.
                available_nodes = snap.total_nodes - snap.busy_nodes
                growth = (snap.idle_power_per_node + snap.max_power_per_node) * available_nodes
                growth_demands[snap.scheduler] = growth
                total_growth += growth

        for snap in snapshots:
            base = busy_demands[snap.scheduler]
            if total_growth > 0 and remaining > 0:
                growth_share = remaining * (growth_demands[snap.scheduler] / total_growth)
            else:
                growth_share = 0.0
            allocations[snap.scheduler] = base + growth_share

        return allocations
