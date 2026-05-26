"""
Shared scheduling policy abstractions.

   This module owns the policy interface, scheduling decision dataclasses, and
   packing helpers used by concrete policies. Concrete policy behavior belongs
   in sibling modules such as `priority.py`, `fifo.py`, and `dvfs_aware.py`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

from vessim.wave.scheduler.runtime.execution_models import predict_execution_time

if TYPE_CHECKING:
    from vessim.wave.cluster.job_queue import Job
    from vessim.wave.energy.dvfs import DVFSPolicy


@dataclass
class SchedulingDecision:
    # Single job-to-nodes assignment proposed by a scheduling policy.

    job: Job
    assigned_nodes: list[str]
    frequency: float
    dynamic_power_w: Optional[float] = None


@dataclass
class SchedulingCandidate:
    job: Job
    frequency: float
    dynamic_power_w: Optional[float]


class SchedulingPolicy(ABC):
    prediction_error_rate: float = 0.0
    prediction_seed: int = 0

    def set_prediction_error_model(self, error_rate: float, seed: int) -> None:
        self.prediction_error_rate = error_rate
        self.prediction_seed = seed

    def _predict_execution_time(
        self,
        job: Job,
        frequency: float,
        num_assigned_nodes: int,
        cluster_mem_bw_gb_s: float,
    ) -> float:
        return predict_execution_time(
            job=job,
            frequency=frequency,
            num_assigned_nodes=num_assigned_nodes,
            cluster_mem_bw_gb_s=cluster_mem_bw_gb_s,
            prediction_error_rate=self.prediction_error_rate,
            prediction_seed=self.prediction_seed,
        )

    @abstractmethod
    def select_jobs(
        self,
        pending_jobs: list[Job],
        ready_nodes: list[str],
        dvfs_policy: DVFSPolicy,
        energy_budget: Optional[float] = None,
        current_power: float = 0.0,
        node_idle_p: float = 0.0,
    ) -> list[SchedulingDecision]:
        # Select and allocate jobs to run in the current step.
        ...

    def _attempt_scheduling(
        self,
        sorted_jobs: list[Job],
        ready_nodes: list[str],
        dvfs_policy: DVFSPolicy,
        energy_budget: Optional[float],
        current_power: float,
        node_idle_p: float,
        allow_backfill: bool,
    ) -> list[SchedulingDecision]:
        decisions: list[SchedulingDecision] = []
        available_nodes = list(ready_nodes)
        sim_power = current_power

        for job in sorted_jobs:
            if not available_nodes:
                break

            if job.num_nodes > len(available_nodes):
                if allow_backfill:
                    continue
                break

            assigned = available_nodes[: job.num_nodes]

            if energy_budget is not None:
                frequency = dvfs_policy.select_frequency(
                    node_idle_p=node_idle_p,
                    budget_remaining=energy_budget,
                    current_power=sim_power,
                    num_nodes_for_job=job.num_nodes,
                )
                dyn_power = dvfs_policy.power_at_frequency(frequency)
                projected = sim_power + dyn_power * job.num_nodes

                if projected > energy_budget:
                    if allow_backfill:
                        continue
                    break
            else:
                frequency = dvfs_policy.base_frequency_ghz
                dyn_power = None

            available_nodes = available_nodes[job.num_nodes :]
            if dyn_power is not None:
                sim_power += dyn_power * job.num_nodes

            decisions.append(
                SchedulingDecision(
                    job=job,
                    assigned_nodes=assigned,
                    frequency=frequency,
                    dynamic_power_w=dyn_power,
                )
            )

        return decisions

    def _pack_candidates(
        self,
        sorted_candidates: list[SchedulingCandidate],
        ready_nodes: list[str],
        energy_budget: Optional[float],
        current_power: float,
    ) -> list[SchedulingDecision]:
        decisions: list[SchedulingDecision] = []
        available_nodes = list(ready_nodes)
        sim_power = current_power
        scheduled_job_ids: set[int] = set()

        for candidate in sorted_candidates:
            job = candidate.job
            if job.job_id in scheduled_job_ids:
                continue
            if job.num_nodes > len(available_nodes):
                continue

            power_delta = (
                candidate.dynamic_power_w * job.num_nodes
                if candidate.dynamic_power_w is not None
                else 0.0
            )
            if energy_budget is not None and sim_power + power_delta > energy_budget:
                continue

            assigned = available_nodes[: job.num_nodes]
            available_nodes = available_nodes[job.num_nodes :]
            sim_power += power_delta
            scheduled_job_ids.add(job.job_id)

            decisions.append(
                SchedulingDecision(
                    job=job,
                    assigned_nodes=assigned,
                    frequency=candidate.frequency,
                    dynamic_power_w=candidate.dynamic_power_w,
                )
            )

        return decisions


__all__ = ["SchedulingCandidate", "SchedulingDecision", "SchedulingPolicy"]
