from collections.abc import Mapping, Sequence
from math import isclose, isfinite
from numbers import Real
from typing import Any

from .constraints import validate_schedule

# Byet2aked en el value valid w finite, w mesh negative law matloob
def _number(value: Any, name: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number.")
    number = float(value)
    if not isfinite(number) or (nonnegative and number < 0):
        raise ValueError(f"{name} must be finite and in its allowed range.")
    return number

# Byerage3 el hourly data w yet2aked en 3adad el values sa7 w kolaha valid
def _series(
    values: Sequence[float], name: str, horizon_slots: int, *,
    nonnegative: bool = False,
) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a list or tuple of slot values.")
    if len(values) != horizon_slots:
        raise ValueError(f"{name} must contain {horizon_slots} values.")
    return [_number(value, name, nonnegative=nonnegative) for value in values]

# Bye7seb taklefa el kahraba, peak load, penalties beta3et mokhalafet el constraints
# W byeraga3 el fitness score w tafaseel esthlak el energy (most important function)
def calculate_fitness(
    schedule: Mapping[str, Sequence[int]],
    appliances: Mapping[str, Mapping[str, Any]],
    prices: Sequence[float],
    solar: Sequence[float],
    base_load: Sequence[float],
    config: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    if config is not None and not isinstance(config, Mapping):
        raise ValueError("config must be a mapping or None.")
    settings = dict(config) if config is not None else {}
    allowed = {
        "alpha", "beta", "penalty_weight", "slot_duration_hours",
        "planning_horizon_hours", "cost_reference", "peak_reference",
    }
    if settings.keys() - allowed:
        raise ValueError(f"Unknown config keys: {settings.keys() - allowed}.")
    alpha = _number(settings.get("alpha", 1.0), "alpha", nonnegative=True)
    beta = _number(settings.get("beta", 1.0), "beta", nonnegative=True)
    penalty_weight = _number(
        settings.get("penalty_weight", 1000.0), "penalty_weight",
        nonnegative=True,
    )
    slot_hours = _number(settings.get("slot_duration_hours", 1.0),
                         "slot_duration_hours")
    horizon_hours = _number(
        settings.get("planning_horizon_hours", 24.0), "planning_horizon_hours"
    )
    if slot_hours <= 0 or horizon_hours <= 0:
        raise ValueError("Slot duration and horizon must be positive.")
    slot_count = horizon_hours / slot_hours
    if not isfinite(slot_count) or not isclose(
        slot_count, round(slot_count), rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError("The horizon must contain a whole number of slots.")
    horizon_slots = round(slot_count)
    if horizon_slots < 1:
        raise ValueError("The horizon must contain at least one slot.")

    price_values = _series(prices, "prices", horizon_slots)
    solar_values = _series(solar, "solar", horizon_slots, nonnegative=True)
    base_values = _series(base_load, "base_load", horizon_slots, nonnegative=True)
    violations = validate_schedule(schedule, appliances, horizon_slots=horizon_slots)

    appliance_load = [0.0] * horizon_slots
    required_appliance_energy = 0.0
    maximum_appliance_power = 0.0
    outside_energy = 0.0
    for appliance_id, appliance in appliances.items():
        profile = appliance.get("power_profile")
        power = float(appliance["power_kw"])
        maximum_power = max(profile) if profile is not None else power
        maximum_appliance_power += maximum_power
        required_appliance_energy += slot_hours * (
            sum(profile) if profile is not None else power * appliance["duration"]
        )
        for execution_index, slot in enumerate(schedule.get(appliance_id, ())):
            if profile is None:
                execution_power = power
            elif execution_index < len(profile):
                execution_power = float(profile[execution_index])
            else:
                execution_power = float(maximum_power)
            if 0 <= slot < horizon_slots:
                appliance_load[slot] += execution_power
            else:
                outside_energy += execution_power * slot_hours

    total_load = [base + load for base, load in zip(base_values, appliance_load)]
    grid_import, solar_used, solar_surplus = [], [], []
    for load, generation in zip(total_load, solar_values):
        grid_import.append(max(0.0, load - generation))
        solar_used.append(min(load, generation))
        solar_surplus.append(max(0.0, generation - load))
    total_cost = sum(grid * price * slot_hours
                     for grid, price in zip(grid_import, price_values))
    peak_demand = max(grid_import)
    default_cost_reference = max(abs(price) for price in price_values) * (
        sum(base_values) * slot_hours + required_appliance_energy
    )
    default_peak_reference = max(base_values) + maximum_appliance_power
    cost_reference = _number(
        settings.get("cost_reference", default_cost_reference or 1.0),
        "cost_reference",
    )
    peak_reference = _number(
        settings.get("peak_reference", default_peak_reference or 1.0),
        "peak_reference",
    )
    if cost_reference <= 0 or peak_reference <= 0:
        raise ValueError("Normalization references must be positive.")
    normalized_cost = total_cost / cost_reference
    normalized_peak = peak_demand / peak_reference
    if not isfinite(normalized_cost) or not isfinite(normalized_peak):
        raise ValueError(
            "Normalized cost and peak must be finite; check references."
        )
    constraint_penalty = sum(item["severity"] for item in violations)
    penalty_score = penalty_weight * constraint_penalty
    fitness = alpha * normalized_cost + beta * normalized_peak + penalty_score
    if not isfinite(fitness):
        raise ValueError(
            "Fitness must be finite; check objective and penalty weights."
        )
    return {
        "fitness": fitness,
        "total_cost_eur": total_cost,
        "peak_grid_demand_kw": peak_demand,
        "normalized_cost": normalized_cost,
        "normalized_peak": normalized_peak,
        "cost_reference_eur": cost_reference,
        "peak_reference_kw": peak_reference,
        "constraint_penalty": constraint_penalty,
        "penalty_score": penalty_score,
        "constraint_violations": violations,
        "is_valid": not violations,
        "appliance_load_kw": appliance_load,
        "total_load_kw": total_load,
        "grid_import_kw": grid_import,
        "solar_used_kw": solar_used,
        "solar_surplus_kw": solar_surplus,
        "total_load_energy_kwh": sum(total_load) * slot_hours,
        "grid_import_energy_kwh": sum(grid_import) * slot_hours,
        "solar_used_energy_kwh": sum(solar_used) * slot_hours,
        "solar_surplus_energy_kwh": sum(solar_surplus) * slot_hours,
        "outside_horizon_energy_kwh": outside_energy,
        "slot_duration_hours": slot_hours,
        "horizon_slots": horizon_slots,
    }
