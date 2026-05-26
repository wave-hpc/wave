from pulp import *
import numpy as np
from loguru import logger


class OptimizationProblem:

    def __init__(self, backpack, solver='CBC', timeout=1E9, mipgap=0.01):

        # Indices and sets
        self._horizon = backpack.get('horizon')
        self._delta_t = backpack.get('delta_t')

        # Parameters
        self._pv_gen = backpack.get('data').get('forecast_pv_gen')
        self._load = backpack.get('data').get('forecast_load')
        self._load_min = backpack.get('data').get('minimum_load')
        self._load_max = backpack.get('data').get('maximum_load')
        self._carbon_intensity = backpack.get('data').get('forecast_carbon_intensity')
        self._p_limit = backpack.get('data').get('p_limit')

        # Parameters (Battery)
        self._state_of_charge_min = backpack.get('data').get('state_of_charge_min')
        self._state_of_charge_max = backpack.get('data').get('state_of_charge_max')
        self._battery_energy_max = backpack.get('data').get('battery_energy_max')
        self._charge_efficiency = backpack.get('data').get('charge_efficiency')
        self._discharge_efficiency = backpack.get('data').get('discharge_efficiency')
        self._p_charge_max = backpack.get('data').get('p_charge_max')
        self._p_discharge_max = backpack.get('data').get('p_discharge_max')
        self._initial_battery_energy = backpack.get('data').get('initial_battery_energy')
        self._final_battery_energy = backpack.get('data').get('final_battery_energy')

        # Optimization parameters
        self.milp = None
        self.solver = solver
        self.timeout = timeout
        self.mipgap = mipgap
        self.status = None
        self.obj_value = None
        self.id = backpack.get('id')
        self.time_intervals = None
        self.time_series = None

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
            state_of_charge[t] = LpVariable(f'state_of_charge_{increment}', lowBound=self._state_of_charge_min,
                                            upBound=self._state_of_charge_max, cat=LpContinuous)
            battery_energy[t] = LpVariable(f'battery_energy_{increment}', lowBound=0,
                                           upBound=self._battery_energy_max, cat=LpContinuous)
            battery_power[t] = LpVariable(f'battery_power_{increment}', cat=LpContinuous)
            battery_charging_power[t] = LpVariable(f'battery_charging_power_{increment}', lowBound=0,
                                                   upBound=self._p_charge_max, cat=LpContinuous)
            battery_discharging_power[t] = LpVariable(f'battery_discharging_power_{increment}', lowBound=0,
                                                      upBound=self._p_discharge_max, cat=LpContinuous)
            net_power_is_in[t] = LpVariable(f'net_power_is_in_{increment}', cat=LpBinary)
            battery_is_charging[t] = LpVariable(f'battery_is_charging_{increment}', cat=LpBinary)

        # Objective Function
        objective = lpSum(carbon_emissions)
        self.milp += objective, 'Objective Function'

        # Constraints
        for t in self.time_series:
            increment = f'{t:03d}'

            # Power balance
            self.milp += carbon_emissions[t] == self._carbon_intensity[t] * net_power_in[t] * self._delta_t, f'CarbonEmissions_{increment}'
            self.milp += net_power[t] == new_load[t] - self._pv_gen[t] + battery_power[t], f'PowerExchange_{increment}'
            self.milp += new_load[t] >= self._load_min[t], f'MinimumLoad_{increment}'
            self.milp += new_load[t] <= self._load_max[t], f'MaximumLoad_{increment}'
            self.milp += net_power[t] == net_power_in[t] - net_power_out[t], f'PowerBalance_{increment}'
            self.milp += net_power_in[t] <= self._p_limit * net_power_is_in[t], f'PowerIN_{increment}'
            self.milp += net_power_out[t] <= self._p_limit * (1 - net_power_is_in[t]), f'PowerOUT_{increment}'

            # State of Charge
            self.milp += battery_energy[t] == state_of_charge[t] * self._battery_energy_max, f'StateOfCharge_{increment}'

            # Battery Energy
            if t > 0:
                self.milp += (battery_energy[t] == battery_energy[t - 1]
                              + (self._charge_efficiency * battery_charging_power[t] - (1 / self._discharge_efficiency)
                                 * battery_discharging_power[t]) * self._delta_t, f'BatteryEnergy_{increment}')
            else:
                self.milp += (battery_energy[t] == self._initial_battery_energy +
                              (self._charge_efficiency * battery_charging_power[t] - (1 / self._discharge_efficiency)
                               * battery_discharging_power[t]) * self._delta_t, f'BatteryEnergy_{increment}')
            if t == self.time_series.stop - 1:
                self.milp += battery_energy[t] >= self._final_battery_energy, f'BatteryFinal_{increment}'

            # Battery Power
            self.milp += battery_power[t] == battery_charging_power[t] - battery_discharging_power[t], f'BatteryPower_{increment}'
            self.milp += battery_charging_power[t] <= self._p_charge_max * battery_is_charging[t], f'BatteryPowerIN_{increment}'
            self.milp += battery_charging_power[t] <= self._p_charge_max * (1 - net_power_is_in[t]), f'BatteryPowerInOnlyFromPV_{increment}'
            self.milp += battery_discharging_power[t] <= self._p_discharge_max * (1 - battery_is_charging[t]), f'BatteryPowerOUT_{increment}'
            self.milp += battery_discharging_power[t] <= self._p_discharge_max * net_power_is_in[t], f'BatteryPowerOutOnlyForSelfComsuption_{increment}'

        # Deliver the same service
        self.milp += lpSum(self._load) == lpSum(new_load), f'EqualTotalLoad'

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

    def generate_outputs(self) -> (dict, None):
        """
        Function for generating the outputs of optimization
        :return:
        """

        outputs = {}

        if (self.obj_value is not None) and (self.status == "Optimal"):

            outputs['milp_status'] = self.status
            outputs['pv'] = self._pv_gen
            outputs['load'] = self._load
            outputs['carbon_intensity'] = self._carbon_intensity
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

        return outputs


if __name__ == '__main__':

    # Load, PV, and Carbon Intensity inputs
    pv = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
          62500.0, 108040.0, 121560.0, 115920.0, 115480.0, 106460.0, 97560.0, 54760.0,
          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    pv = [x * 4 for x in pv]
    load = [436666.92, 264809.38, 352653.98, 173639.84, 862944.79, 660191.34,
            504502.57, 1003721.22, 201050.29, 160682.41, 662670.6, 1088601.66,
            571120.95, 184806.27, 873733.51, 807058.19, 347825.7, 233960.11, 450762.05,
            345057.32, 816500.73, 406924.23, 1071153.88, 667006.68]
    load_min, load_max = list(np.array(load) * 0.9), list(np.array(load) * 1.1)
    carbon_intensity = [0.044, 0.046, 0.052, 0.053, 0.056, 0.059, 0.06, 0.062, 0.062, 0.059, 0.051, 0.046,
                        0.041, 0.042, 0.043, 0.043, 0.044, 0.048, 0.049, 0.049, 0.049, 0.043, 0.043, 0.048]

    # Battery inputs
    input_battery = {
        'soc_min': 0.2,
        'soc_max': 0.8,
        'max_energy': 400 * 1000,
        'u_charge': 0.95,
        'u_discharge': 0.95,
        'max_charge': 200 * 1000,
        'max_discharge': 200 * 1000,
        'initial_state': 200 * 1000,
        'final_battery_energy': 200 * 1000
    }

    input_data = {'id': 'Deucalion',
                  'horizon': 24,  # hours
                  'delta_t': 1,  # hours
                  'data': {
                      'time_step': list(range(0, 24)),
                      'forecast_pv_gen': pv,  # forecast for next 24 hours in W
                      'forecast_load': load,  # forecast for next 24 hours in W
                      'minimum_load': load_min,  # flexibility to decrease in next 24h in W
                      'maximum_load': load_max,  # flexibility to increase in next 24h in W
                      'forecast_carbon_intensity': carbon_intensity,  # forecast for next 24 hours in gCO2/Wh
                      'p_limit': 999999999,  # transformer limit in W
                      'state_of_charge_min': input_battery.get("soc_min"),  # minimum state of charge [0-1]
                      'state_of_charge_max': input_battery.get("soc_max"),  # maximum state of charge [0-1]
                      'battery_energy_max': input_battery.get("max_energy"),  # battery capacity in Wh
                      'charge_efficiency': input_battery.get("u_charge"),  # charging efficiency [0-1]
                      'discharge_efficiency': input_battery.get("u_discharge"),  # discharging efficiency [0-1]
                      'p_charge_max': input_battery.get("max_charge"),  # maximum charging power in W
                      'p_discharge_max': input_battery.get("max_discharge"),  # maximum discharging power in W
                      'initial_battery_energy': input_battery.get('initial_state'),  # read current capacity in Wh
                      'final_battery_energy': input_battery.get("final_battery_energy")  # assume initial or fixed in Wh
                  },
                  }

    # Initialize and solve optimization problem
    opt = OptimizationProblem(input_data)
    opt.solve_milp()
    out = opt.generate_outputs()
    
    print(out.get("load"))
    print(out.get("battery_energy"))
    print(out.get("battery_power"))
