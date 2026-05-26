import pytest
from datetime import datetime

from vessim.power_meter import PowerMeter
from vessim.actor import ComputingSystem


class StaticPowerMeter(PowerMeter):
    def __init__(self, name: str, power: float):
        super().__init__(name)
        self._power = power

    def measure(self) -> float:
        return self._power


class TestComputingSystem:
    @pytest.fixture
    def computing_system(self) -> ComputingSystem:
        return ComputingSystem(
            name="test_comp",
            step_size=60,
            power_meters=[
                StaticPowerMeter(name="test1", power=5.0),
                StaticPowerMeter(name="test2", power=7.0),
            ],
            pue=1.5,
        )

    def test_p(self, computing_system):
        assert computing_system.p(datetime.now()) == -18.0

    def test_state(self, computing_system):
        assert computing_system.state(datetime.now()) == {
            "p": -18.0,
            "power_meters": {"test1": -5.0, "test2": -7.0},
        }
