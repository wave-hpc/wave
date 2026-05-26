"""
Job queue loading and storage for WAVE simulations.

   `JobQueue` owns the ordered collection of jobs and knows how to load
   workloads from CSV datasets. It should stay close to input parsing and queue
   storage; runtime prediction, scheduling decisions, and resource allocation
   belong to the scheduler and resource manager packages.
"""

from datetime import datetime

import pandas as pd
from tqdm import tqdm

from vessim.wave.cluster.job import Job


class JobQueue:

    def __init__(self):
        self.jobs: list[Job] = []

    @classmethod
    def from_csv(cls, filepath: str, start_time: datetime):
        queue = cls()
        df = pd.read_csv(filepath)

        if isinstance(start_time, str):
            start_time = pd.to_datetime(start_time)

        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Loading jobs"):
            job = Job(
                job_id=idx,
                cpi=row['CPI'],
                num_instructions=row['#I'],
                arrival_time=start_time,
                num_nodes=int(row['#nodes']),
                memory_gb=float(row.get('Memory_GB', 1.0)),
                priority=int(row.get('Priority', 2)),
            )
            queue.jobs.append(job)

        return queue

    def total_jobs(self) -> int:
        return len(self.jobs)


__all__ = ["Job", "JobQueue"]
