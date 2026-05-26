from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, MutableMapping, Optional, Callable, TYPE_CHECKING
from pprint import pprint

import mosaik_api_v3  # type: ignore
import pandas as pd

from vessim.signal import Signal
from vessim.storage import Storage
from vessim.policy import MicrogridPolicy
from vessim.power_meter import PowerMeter
from vessim.signal import HistoricalSignal
from vessim.wave.cluster import JobQueue, Job

if TYPE_CHECKING:
    from vessim.cosim import Microgrid

from pulp import *
import numpy as np
from loguru import logger
import sys

class Controller(ABC):
    def __init__(self, step_size: Optional[int] = None):
        self.step_size = step_size

    def start(self, microgrid: Microgrid):
        """Function to be executed before simulation is started. Can be overridden."""
        pass

    @abstractmethod
    def step(self, time: datetime, p_delta: float, e_delta: float, actor_states: dict) -> None:
        """Performs a simulation step.

        Args:
            time: Current datetime.
            p_delta: Power delta in W based on the consumption and production of all actors.
            e_delta: Total energy in Ws that has been drawn from/ fed to the utility grid
                in the previous time step.
            actor_states: Contains the last state dictionaries by all actors in the
                microgrid. The state dictionary is defined by the actor and can contain
                any information about the actor's state.
        """

    def finalize(self) -> None:
        """Function to be executed after simulation has ended. Can be overridden for clean-up."""
        pass

class EnergyManager (Controller):
    def __init__(self, cluster: SubclusterScheduler, battery: Storage, renewable_prod: HistoricalSignal, columns: list[str], predicted_load: HistoricalSignal, column: str, solver='CBC', timeout=1E9, mipgap=0.01, **kwargs):
        super().__init__()
        self.cluster_scheduler = cluster
        self.id = "EnergyManager"
        
        # Indices and sets
        self._horizon = 24  # hours
        self._delta_t = 1   # hours

        # Parameters
        self._load = predicted_load      # forecast load for next 24 hours in W
        self._renewable_production = renewable_prod   # forecast for next 24 hours in W and gCO2/Wh
        self._predicted_load = None
        
        self.columns = columns
        self.load_column = column
        self.kwargs = kwargs
        
        self._load_max = 1.1   # flexibility to increase in next 24h in W, it's now a ratio
        self._load_min = 0.9   # flexibility to decrease in next 24h in W, it's now a ratio
        self._p_limit = 999999999   # transformer limit in W

        # Parameters (Battery)
        self.battery = battery

        # Optimization parameters
        self.milp = None
        self.solver = solver
        self.timeout = timeout
        self.mipgap = mipgap
        self.status = None
        self.obj_value = None
        self.time_intervals = None
        self.time_series = None
        
        self.last_update = None
        
    def __define_milp(self):
        """
        Method to define the formulation of the MILP problem.
        :return:
        """
        # Minimization
        self.milp = LpProblem(f'opt_{self.id}', LpMinimize)

        # Additional temporal variables
        self.time_intervals = int(self._horizon / self._delta_t)
        self.time_series = range(self.time_intervals)

        # Initialize the decision variables
        carbon_emissions = np.zeros(self.time_intervals).tolist()
        new_load = np.zeros(self.time_intervals).tolist()
        net_power = np.zeros(self.time_intervals).tolist()
        net_power_in = np.zeros(self.time_intervals).tolist()
        net_power_out = np.zeros(self.time_intervals).tolist()
        net_power_is_in = np.zeros(self.time_intervals).tolist()
        state_of_charge = np.zeros(self.time_intervals).tolist()
        battery_energy = np.zeros(self.time_intervals).tolist()
        battery_power = np.zeros(self.time_intervals).tolist()
        battery_charging_power = np.zeros(self.time_intervals).tolist()
        battery_discharging_power = np.zeros(self.time_intervals).tolist()
        battery_is_charging = np.zeros(self.time_intervals).tolist()

        # Define the decision variables as puLP objets
        for t in self.time_series:
            increment = f'{t:03d}'
            carbon_emissions[t] = LpVariable(f'carbon_emissions_{increment}', cat=LpContinuous)
            new_load[t] = LpVariable(f'new_load_{increment}', cat=LpContinuous)
            net_power[t] = LpVariable(f'net_power_{increment}', cat=LpContinuous)
            net_power_in[t] = LpVariable(f'net_power_in_{increment}', lowBound=0, upBound=self._p_limit,
                                         cat=LpContinuous)
            net_power_out[t] = LpVariable(f'net_power_out_{increment}', lowBound=0, upBound=self._p_limit,
                                          cat=LpContinuous)
            state_of_charge[t] = LpVariable(f'state_of_charge_{increment}', lowBound=self.battery._state_of_charge_min,
                                            upBound=self.battery._state_of_charge_max, cat=LpContinuous)
            battery_energy[t] = LpVariable(f'battery_energy_{increment}', lowBound=0,
                                           upBound=self.battery._battery_energy_max, cat=LpContinuous)
            battery_power[t] = LpVariable(f'battery_power_{increment}', cat=LpContinuous)
            battery_charging_power[t] = LpVariable(f'battery_charging_power_{increment}', lowBound=0,
                                                   upBound=self.battery._p_charge_max, cat=LpContinuous)
            battery_discharging_power[t] = LpVariable(f'battery_discharging_power_{increment}', lowBound=0,
                                                      upBound=self.battery._p_discharge_max, cat=LpContinuous)
            net_power_is_in[t] = LpVariable(f'net_power_is_in_{increment}', cat=LpBinary)
            battery_is_charging[t] = LpVariable(f'battery_is_charging_{increment}', cat=LpBinary)

        # Objective Function
        objective = lpSum(carbon_emissions)
        self.milp += objective, 'Objective Function'

        self._predicted_load = self.cluster_scheduler.loadPrediction(24, 1)  # current load at 0 plus the 24h prediction
        
        # Constraints
        for t in self.time_series:
            increment = f'{t:03d}'

            # Power balance
            #self.milp += carbon_emissions[t] == self._carbon_intensity[t] * net_power_in[t] * self._delta_t, f'CarbonEmissions_{increment}'
            time = self.last_update + timedelta(hours=t)
            self.milp += carbon_emissions[t] == self._renewable_production.at(time, column=self.columns[1], **self.kwargs) * net_power_in[t] * self._delta_t, f'CarbonEmissions_{increment}'
            #self.milp += net_power[t] == new_load[t] - self._pv_gen[t] + battery_power[t], f'PowerExchange_{increment}'
            self.milp += net_power[t] == new_load[t] - self._renewable_production.at(time, column=self.columns[0], **self.kwargs) + battery_power[t], f'PowerExchange_{increment}'
            self.milp += new_load[t] >= self._load_min * self._predicted_load[t], f'MinimumLoad_{increment}'
            self.milp += new_load[t] <= self._load_max * self._predicted_load[t], f'MaximumLoad_{increment}'
            self.milp += net_power[t] == net_power_in[t] - net_power_out[t], f'PowerBalance_{increment}'
            self.milp += net_power_in[t] <= self._p_limit * net_power_is_in[t], f'PowerIN_{increment}'
            self.milp += net_power_out[t] <= self._p_limit * (1 - net_power_is_in[t]), f'PowerOUT_{increment}'

            # State of Charge
            self.milp += battery_energy[t] == state_of_charge[t] * self.battery._battery_energy_max, f'StateOfCharge_{increment}'

            # Battery Energy
            if t > 0:
                self.milp += (battery_energy[t] == battery_energy[t - 1]
                              + (self.battery._charge_efficiency * battery_charging_power[t] - (1 / self.battery._discharge_efficiency)
                                 * battery_discharging_power[t]) * self._delta_t, f'BatteryEnergy_{increment}')
            else:
                self.milp += (battery_energy[t] == self.battery._battery_energy +
                              (self.battery._charge_efficiency * battery_charging_power[t] - (1 / self.battery._discharge_efficiency)
                               * battery_discharging_power[t]) * self._delta_t, f'BatteryEnergy_{increment}')
            if t == self.time_series.stop - 1:
                self.milp += battery_energy[t] >= self.battery._final_battery_energy, f'BatteryFinal_{increment}'

            # Battery Power
            self.milp += battery_power[t] == battery_charging_power[t] - battery_discharging_power[t], f'BatteryPower_{increment}'
            self.milp += battery_charging_power[t] <= self.battery._p_charge_max * battery_is_charging[t], f'BatteryPowerIN_{increment}'
            self.milp += battery_charging_power[t] <= self.battery._p_charge_max * (1 - net_power_is_in[t]), f'BatteryPowerInOnlyFromPV_{increment}'
            self.milp += battery_discharging_power[t] <= self.battery._p_discharge_max * (1 - battery_is_charging[t]), f'BatteryPowerOUT_{increment}'
            self.milp += battery_discharging_power[t] <= self.battery._p_discharge_max * net_power_is_in[t], f'BatteryPowerOutOnlyForSelfComsuption_{increment}'

        # Deliver the same service
        #self.milp += lpSum(self._load) == lpSum(new_load), f'EqualTotalLoad'
        self.milp += lpSum(self._predicted_load) == lpSum(new_load), f'EqualTotalLoad'

        # Set the solver to be called
        if self.solver == 'CBC':
            self.milp.setSolver(PULP_CBC_CMD(msg=False, timeLimit=self.timeout, gapRel=self.mipgap))
        else:
            raise ValueError

        return

    def solve_milp(self):
        """
        Function that heads the definition and solution of the MILP.
        :return:
        """
        # Define the MILP
        self.__define_milp()

        # Solve the MILP
        try:
            self.milp.solve()
            status = LpStatus[self.milp.status]
            opt_value = value(self.milp.objective)
            logger_type = logger.info if status == "Optimal" else logger.warning
            logger_type(f"Status: {status} / Obj: {opt_value}")
        except Exception as e:
            logger.warning(f'Solver raised an error: \'{e}\'. Considering problem as "Infeasible".')
            status = 'Infeasible'
            opt_value = None

        self.status = status
        self.obj_value = opt_value

        return

    #TODO: simplify later
    def generate_outputs(self) -> (dict, None):
        """
        Function for generating the outputs of optimization
        :return:
        """

        outputs = {}

        if (self.obj_value is not None) and (self.status == "Optimal"):

            outputs['milp_status'] = self.status
            #outputs['load'] = self._load
            #outputs['carbon_intensity'] = self._carbon_intensity
            outputs['carbon_emissions'] = np.zeros(self.time_intervals).tolist()
            outputs['new_load'] = np.zeros(self.time_intervals).tolist()
            outputs['net_power'] = np.zeros(self.time_intervals).tolist()
            outputs['net_power_in'] = np.zeros(self.time_intervals).tolist()
            outputs['net_power_out'] = np.zeros(self.time_intervals).tolist()
            outputs['state_of_charge'] = np.zeros(self.time_intervals).tolist()
            outputs['battery_energy'] = np.zeros(self.time_intervals).tolist()
            outputs['battery_power'] = np.zeros(self.time_intervals).tolist()
            outputs['battery_charging_power'] = np.zeros(self.time_intervals).tolist()
            outputs['battery_discharging_power'] = np.zeros(self.time_intervals).tolist()

            k = -4
            for v in self.milp.variables():
                step_nr = None
                if not re.fullmatch('__dummy', v.name):
                    step_nr = int(v.name[(k + 1):])
                # Variables to find in results
                if re.fullmatch('net_power', v.name[:k]):
                    outputs['net_power'][step_nr] = v.varValue
                elif re.fullmatch('carbon_emissions', v.name[:k]):
                    outputs['carbon_emissions'][step_nr] = v.varValue
                elif re.fullmatch('new_load', v.name[:k]):
                    outputs['new_load'][step_nr] = v.varValue
                elif re.fullmatch('net_power_in', v.name[:k]):
                    outputs['net_power_in'][step_nr] = v.varValue
                elif re.fullmatch('net_power_out', v.name[:k]):
                    outputs['net_power_out'][step_nr] = v.varValue
                elif re.fullmatch('state_of_charge', v.name[:k]):
                    outputs['state_of_charge'][step_nr] = v.varValue
                elif re.fullmatch('battery_energy', v.name[:k]):
                    outputs['battery_energy'][step_nr] = v.varValue
                elif re.fullmatch('battery_power', v.name[:k]):
                    outputs['battery_power'][step_nr] = v.varValue
                elif re.fullmatch('battery_charging_power', v.name[:k]):
                    outputs['battery_charging_power'][step_nr] = v.varValue
                elif re.fullmatch('battery_discharging_power', v.name[:k]):
                    outputs['battery_discharging_power'][step_nr] = v.varValue
        elif self.status == "Infeasible":
            outputs['milp_status'] = self.status
            outputs['renewable_production'] = np.zeros(self.time_intervals).tolist()
            outputs['carbon_intensity'] = np.zeros(self.time_intervals).tolist()
            outputs['predicted_load'] = self._predicted_load
            outputs['battery_energy'] = self.battery._battery_energy
            
            i=0
            for t in self.time_series:
                time = self.last_update + timedelta(hours=t)
                outputs['renewable_production'][i] = self._renewable_production.at(time, column=self.columns[1], **self.kwargs)
                outputs['carbon_intensity'][i] = self._renewable_production.at(time, column=self.columns[0], **self.kwargs)
                i+=1
                #print(outputs)
                #print("")
            
            # Solver debug
            #self.milp.writeLP('opt_problem.lp')
            #sys.exit()

        return outputs

    def step (self, time: datetime, p_delta: float, e_delta: float, actor_infos: dict) -> None:
        if self.last_update is None:
            self.last_update = time
        elif self.last_update + timedelta(hours=1) <= time:
            self.last_update = time
            # solve optimization problem
            self.solve_milp()
            out = self.generate_outputs()
            
            if self.status == "Optimal":
                self.battery.setExpectedCharge(out.get("battery_power")[0])
            else:
                self.battery.setExpectedCharge(p_delta)
            #TODO: deveria também dar algum feedback para dar um budget energético ao subcluster scheduler. seria o new_load?


# Sets the node usage and balances the workload among subclusters
class SubclusterScheduler(Controller):
    def __init__(self, power_meters: list[PowerMeter], usage: HistoricalSignal, columns=list[str], **kwargs):
        super().__init__()
        self.power_meters = power_meters
        self.usage = usage
        if not columns:
            raise ValueError("#columns cannot be empty")
        self.columns = columns
        self.last_timestamp = datetime(year=1,month=1,day=1)
        self.kwargs = kwargs
        # save original meter power consumption
        self.meter_p = {meter.name: meter.measure() for meter in self.power_meters}

    def step(self, time: datetime, p_delta: float, e_delta: float, actor_infos: dict) -> None:
        # sets the node usage of all subclusters as the same value
        if self.last_timestamp < time:  #double check to avoid accesses to self.usage
            self.last_timestamp = time
            self.setSingleUsage(time)
    
    def loadPrediction (self, max: int, step: int) -> list[float]:
        #load_list = [{meter.name: meter.measure() for meter in self.power_meters}]
        load_list = []
        
        for t in range(0, max, step):
            load = 0
            for i in range(len(self.power_meters)):
                load += self.power_meters[i].simulate_usage(self.usage.at(self.last_timestamp + timedelta(hours=t), column=self.columns[0], **self.kwargs))
            load_list.append(load)
        
        return load_list
    
    # simple "scheduling" policy
    def setSingleUsage(self, time: datetime):
        power: float
        
        power=self.usage.at(time, column=self.columns[0], **self.kwargs)
        for power_meter in self.power_meters:
            power_meter.set_usage(power)
            
    # simple "scheduling" policy
    def setAbsolutUsage(self, value: float) -> None:
        for power_meter in self.power_meters:
            power_meter.set_usage(value)
            
    # individual "scheduling" policy
    def setUsage(self, time: datetime):
        if len(self.power_meters) < len (self.columns):
            raise ValueError("#columns must be >= #subclusters")
        
        for i in range(len(self.power_meters)):
            self.power_meters[i].set_usage(self.usage.at(time, column=self.columns[i], **self.kwargs))


class Monitor(Controller):
    def __init__(
        self,
        step_size: Optional[int] = None,
        grid_signals: Optional[dict[str, Signal]] = None,
        policy: Optional[MicrogridPolicy] = None,
        storage: Optional[Storage] = None,
        co2_signal: Optional[Signal] = None,
    ):
        super().__init__(step_size=step_size)
        self.monitor_log: dict[datetime, dict] = defaultdict(dict)
        self.custom_monitor_fns: list[Callable] = []
        self.co2_signal = co2_signal
        
        if grid_signals is not None:
            
            for signal_name, signal_api in grid_signals.items():
                
                def fn(time):
                    return {signal_name: signal_api.at(time)}

                self.add_monitor_fn(fn)

        if policy is not None:

            def fn(time):
                return policy.state()

            self.add_monitor_fn(fn)

        if storage is not None:

            def fn(time):
                return storage.state()

            self.add_monitor_fn(fn)

    def add_monitor_fn(self, fn: Callable[[float], dict[str, Any]]):
        self.custom_monitor_fns.append(fn)

    def step(self, time: datetime, p_delta: float, e_delta: float, actor_states: dict) -> None:
        """        
        co2 calculation:
            instantaneousCarbon: g of CO2 per Wh coming from historical data
            e_delta: Total energy in Ws that has been drawn from/ fed to the utility grid
            in the previous time step.
        """

        instantaneousCarbon = self.co2_signal.atco2(time, column="carbon_intensity")
        co2 = instantaneousCarbon * (0.001) #this serves to account for renewable sources build and maintenance

        if self.step_size is not None:
            co2 += -(e_delta / 3600) * instantaneousCarbon if e_delta < 0 else 0
        else:
            # assumes 1h timesteps and co2 per Wh
            co2= -e_delta * instantaneousCarbon if e_delta < 0 else 0,   # g of co2 per Wh; if there's a surplus then no co2 is emmited
        
        log_entry = dict(
            p_delta=p_delta,
            e_delta=e_delta,
            co2=co2,
            actor_states=actor_states,
        )
        
        for monitor_fn in self.custom_monitor_fns:
            log_entry.update(monitor_fn(time))
        self.monitor_log[time] = log_entry

    def to_csv(self, out_path: str):
        df = pd.DataFrame({k: _flatten_dict(v) for k, v in self.monitor_log.items()}).T
        df.to_csv(out_path)


def _flatten_dict(d: MutableMapping, parent_key: str = "") -> MutableMapping:
    items: list[tuple[str, Any]] = []
    for k, v in d.items():
        new_key = parent_key + "." + k if parent_key else k
        if isinstance(v, MutableMapping):
            items.extend(_flatten_dict(v, str(new_key)).items())
        else:
            items.append((new_key, v))
    return dict(items)


class _ControllerSim(mosaik_api_v3.Simulator):
    META = {
        "type": "time-based",
        "models": {
            "Controller": {
                "public": True,
                "any_inputs": True,
                "params": ["controller"],
                "attrs": [],
            },
        },
    }

    def __init__(self):
        super().__init__(self.META)
        self.eid = "Controller"
        self.step_size = None
        self.clock = None
        self.controller = None
        self.e = 0.0

    def init(self, sid, time_resolution=1.0, **sim_params):
        self.step_size = sim_params["step_size"]
        self.clock = sim_params["clock"]
        return self.meta

    def create(self, num, model, **model_params):
        assert num == 1, "Only one instance per simulation is supported"
        self.controller = model_params["controller"]
        return [{"eid": self.eid, "type": model}]

    def step(self, time, inputs, max_advance):
        assert self.controller is not None
        now = self.clock.to_datetime(time)
        self.controller.step(now, *self._parse_controller_inputs(inputs[self.eid]))
        
        if hasattr(self.controller, 'step_size_seconds'):
            return int(time + self.controller.step_size_seconds)
        
        return int(time + self.step_size)

    def get_data(self, outputs):
        return {}  # TODO so far unused

    def finalize(self) -> None:
        """Stops the api server and the collector thread when the simulation finishes."""
        assert self.controller is not None
        self.controller.finalize()

    def _parse_controller_inputs(
            self, inputs: dict[str, dict[str, Any]]
    ) -> tuple[float,float, dict]:
        p_delta = _get_val(inputs, "p_delta")
        last_e = self.e
        self.e = _get_val(inputs, "e")
        actor_keys = [k for k in inputs.keys() if k.startswith("actor")]
        actors: defaultdict[str, Any] = defaultdict(dict)
        for k in actor_keys:
            _, actor_name = k.split(".")
            actors[actor_name] = _get_val(inputs, k)
        return p_delta, self.e - last_e, dict(actors)


def _get_val(inputs: dict, key: str) -> Any:
    return list(inputs[key].values())[0]
