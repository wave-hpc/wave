from __future__ import annotations

from datetime import datetime

import pytest

from vessim.wave.energy.budget import BudgetInfo
from vessim.wave.energy.budget_policy import (
    CarbonMinimizingBudgetPolicy,
    DaytimeRenewableBudgetPolicy,
    capped_charge_reserve_w,
    is_daytime,
    rate_limited_battery_discharge_power_w,
    remaining_night_hours,
)


class FakeSignal:
    def __init__(self, pv_gen: float, carbon_intensity: float = 100.0):
        self._values = {
            "pv_gen": pv_gen,
            "carbon_intensity": carbon_intensity,
        }

    def at(self, time, column: str) -> float:
        return self._values[column]


class FakeBattery:
    _state_of_charge_min = 0.2
    _state_of_charge_max = 0.8
    _battery_energy_max = 2000.0
    _p_charge_max = 500.0
    _p_discharge_max = 300.0

    def __init__(self, energy: float = 1000.0):
        self._battery_energy = energy

    def soc(self) -> float:
        return self._battery_energy / self._battery_energy_max


def test_daytime_and_remaining_night_helpers_support_wrapping_windows():
    assert is_daytime(datetime(2023, 1, 1, 12), (8, 20)) is True
    assert is_daytime(datetime(2023, 1, 1, 21), (8, 20)) is False
    assert remaining_night_hours(datetime(2023, 1, 1, 21), (8, 20)) == 11.0

    assert is_daytime(datetime(2023, 1, 1, 23), (20, 8)) is True
    assert remaining_night_hours(datetime(2023, 1, 1, 12), (20, 8)) == 8.0


def test_budget_info_exposes_compute_budget_and_storage_dispatch_views():
    info = BudgetInfo(
        time="2023-01-01 12:00:00",
        renewable_power_w=1000.0,
        budget_renewable_w=700.0,
        charge_reserve_w=300.0,
        battery_soc=0.5,
        battery_discharge_power_w=100.0,
        grid_power_w=200.0,
        total_budget_w=1000.0,
        allow_discharge=False,
        charge_power=300.0,
        carbon_intensity_g_per_kwh=80.0,
        low_carbon_grid_allowed=True,
    )

    assert info.compute_budget.total_budget_w == 1000.0
    assert info.compute_budget.grid_power_w == 200.0
    assert info.compute_budget.low_carbon_grid_allowed is True
    assert info.storage_dispatch.allow_discharge is False
    assert info.storage_dispatch.charge_power == 300.0
    assert info.storage_dispatch.charge_reserve_w == 300.0


def test_battery_charge_and_discharge_helpers_respect_soc_and_power_limits():
    battery = FakeBattery(energy=1000.0)

    assert capped_charge_reserve_w(renewable_power_w=2000.0, fraction=0.5, battery=battery, step_size=3600) == 500.0
    assert rate_limited_battery_discharge_power_w(battery, remaining_hours=2.0, step_size=3600) == 300.0
    assert rate_limited_battery_discharge_power_w(battery, remaining_hours=12.0, step_size=3600) == 50.0


def test_daytime_policy_reserves_pv_for_charge_and_blocks_discharge():
    policy = DaytimeRenewableBudgetPolicy(
        grid_power_limit=1000.0,
        pv_charge_fraction=0.5,
        day_grid_fraction=0.2,
    )

    budget = policy.generate_budget(
        datetime(2023, 1, 1, 12),
        FakeSignal(pv_gen=1000.0),
        FakeBattery(energy=1000.0),
        step_size=3600,
    )

    assert budget.charge_reserve_w == 500.0
    assert budget.budget_renewable_w == 500.0
    assert budget.battery_discharge_power_w == 0.0
    assert budget.grid_power_w == 200.0
    assert budget.total_budget_w == 700.0
    assert budget.storage_dispatch.allow_discharge is False
    assert budget.storage_dispatch.charge_power == 500.0


def test_daytime_policy_rate_limits_night_battery_discharge():
    policy = DaytimeRenewableBudgetPolicy(
        grid_power_limit=1000.0,
        night_grid_fraction=1.0,
    )

    budget = policy.generate_budget(
        datetime(2023, 1, 1, 21),
        FakeSignal(pv_gen=0.0),
        FakeBattery(energy=1000.0),
        step_size=3600,
    )

    assert budget.battery_discharge_power_w == pytest.approx(600.0 / 11.0)
    assert budget.grid_power_w == 1000.0
    assert budget.storage_dispatch.allow_discharge is True
    assert budget.storage_dispatch.charge_power == pytest.approx(-600.0 / 11.0)


def test_carbon_policy_exposes_grid_only_in_low_carbon_windows():
    policy = CarbonMinimizingBudgetPolicy(
        grid_power_limit=1000.0,
        carbon_intensity_threshold_g_per_kwh=120.0,
        low_carbon_grid_fraction=0.5,
        high_carbon_grid_fraction=0.0,
    )

    low_carbon = policy.generate_budget(
        datetime(2023, 1, 1, 12),
        FakeSignal(pv_gen=1000.0, carbon_intensity=80.0),
        FakeBattery(energy=1000.0),
        step_size=3600,
    )
    high_carbon = policy.generate_budget(
        datetime(2023, 1, 1, 12),
        FakeSignal(pv_gen=1000.0, carbon_intensity=200.0),
        FakeBattery(energy=1000.0),
        step_size=3600,
    )

    assert low_carbon.low_carbon_grid_allowed is True
    assert low_carbon.grid_power_w == 500.0
    assert low_carbon.storage_dispatch.allow_discharge is False

    assert high_carbon.low_carbon_grid_allowed is False
    assert high_carbon.grid_power_w == 0.0
    assert high_carbon.battery_discharge_power_w == 0.0
