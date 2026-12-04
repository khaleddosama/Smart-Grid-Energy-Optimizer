from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Integral, Real
from typing import Any

# Byet2aked en el value integer w byeraga3ha int
def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer.")
    return int(value)

# Byet2aked en el ra2m sa7ee7 w mesh negative wala infinity
def _nonnegative_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite, nonnegative number.")
    number = float(value)
    if not isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite, nonnegative number.")
    return number

# Byet2aked en el input list aw tuple
def _sequence(value: Any, name: str) -> None:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a list or tuple of values.")

# Byerage3 settings el gehaz zay el power, duration, time window, w power profile
def _validate_appliance(appliance: Mapping[str, Any], horizon_slots: int) -> None:
    if not isinstance(appliance, Mapping):
        raise ValueError("Each appliance must be a mapping.")
    if "power_kw" not in appliance or "duration" not in appliance:
        raise ValueError("Each appliance requires power_kw and duration.")
    _nonnegative_number(appliance["power_kw"], "power_kw")
    duration = _integer(appliance["duration"], "duration")
    if not 1 <= duration <= horizon_slots:
        raise ValueError("duration must be between 1 and horizon_slots.")
    start = _integer(appliance.get("earliest_start", 0), "earliest_start")
    end = _integer(appliance.get("latest_end", horizon_slots), "latest_end")
    if not 0 <= start < horizon_slots or not 0 <= end <= horizon_slots:
        raise ValueError("Operating window endpoints are outside the horizon.")
    if not isinstance(appliance.get("interruptible", False), bool):
        raise ValueError("interruptible must be a boolean.")
    profile = appliance.get("power_profile")
    if profile is not None:
        _sequence(profile, "power_profile")
        if len(profile) != duration:
            raise ValueError("power_profile must contain duration values.")
        for power in profile:
            _nonnegative_number(power, "power_profile value")

# Bye3mel record lel constraint elly etkasar, ma3 no3 el moshkela w daragetaha
def _violation(
    appliance_id: str, constraint: str, severity: int, message: str
) -> dict[str, Any]:
    return {
        "appliance_id": appliance_id,
        "constraint": constraint,
        "severity": float(max(1, severity)),
        "message": message,
    }

# Byet2aked en time tashgheel el gehaz motaf2a ma3 el duration wel window wel continuity wel order(most important function)
def validate_appliance_schedule(
    operating_slots: Sequence[int],
    appliance: Mapping[str, Any],
    *, appliance_id: str = "", horizon_slots: int = 24,
) -> list[dict[str, Any]]:
    horizon_slots = _integer(horizon_slots, "horizon_slots")
    if horizon_slots <= 0:
        raise ValueError("horizon_slots must be positive.")
    _validate_appliance(appliance, horizon_slots)
    _sequence(operating_slots, "operating_slots")
    slots = [_integer(slot, "operating slot") for slot in operating_slots]
    violations = []
    duration = int(appliance["duration"])
    duration_difference = len(slots) - duration
    if duration_difference:
        violations.append(_violation(
            appliance_id, "duration", abs(duration_difference),
            f"Expected {duration} operating slots, received {len(slots)}.",
        ))

    outside = [slot for slot in slots if not 0 <= slot < horizon_slots]
    if outside:
        violations.append(_violation(
            appliance_id, "horizon", len(outside),
            f"Slots outside [0, {horizon_slots}): {outside}.",
        ))
    duplicates = len(slots) - len(set(slots))
    if duplicates:
        violations.append(_violation(
            appliance_id, "duplicate_slots", duplicates,
            "An appliance cannot execute more than once in the same slot.",
        ))

    start = int(appliance.get("earliest_start", 0))
    end = int(appliance.get("latest_end", horizon_slots))
    window_length = (end - start) % horizon_slots or horizon_slots
    phases = [(slot - start) % horizon_slots
              for slot in slots if 0 <= slot < horizon_slots]
    outside_window = sum(phase >= window_length for phase in phases)
    if outside_window:
        violations.append(_violation(
            appliance_id, "operating_window", outside_window,
            f"{outside_window} slots fall outside the operating window.",
        ))

    if len(slots) <= 1 or outside:
        return violations
    steps = [(following - previous) % horizon_slots
             for previous, following in zip(slots, slots[1:])]
    span = 1 + sum(steps)
    if span > horizon_slots:
        violations.append(_violation(
            appliance_id, "horizon", span - horizon_slots,
            "Ordered execution spans more than one planning horizon.",
        ))
    if window_length < horizon_slots:
        reversals = sum(a >= b for a, b in zip(phases, phases[1:]))
        if reversals:
            violations.append(_violation(
                appliance_id, "execution_order", reversals,
                "Execution must follow the order of the operating window.",
            ))
    if not appliance.get("interruptible", False):
        gaps = sum(step != 1 for step in steps)
        if gaps:
            violations.append(_violation(
                appliance_id, "continuity", gaps,
                "Uninterruptible operation requires consecutive slots.",
            ))
    return violations

# Byerage3 schedule kol el aghzeza w byeraga3 ay constraint violations
def validate_schedule(
    schedule: Mapping[str, Sequence[int]],
    appliances: Mapping[str, Mapping[str, Any]],
    *, horizon_slots: int = 24,
) -> list[dict[str, Any]]:
    horizon_slots = _integer(horizon_slots, "horizon_slots")
    if horizon_slots <= 0:
        raise ValueError("horizon_slots must be positive.")
    if not isinstance(schedule, Mapping) or not isinstance(appliances, Mapping):
        raise ValueError("schedule and appliances must be mappings.")
    if any(not isinstance(key, str) or not key for key in appliances):
        raise ValueError("Appliance IDs must be nonempty strings.")
    if any(not isinstance(key, str) or not key for key in schedule):
        raise ValueError("Scheduled appliance IDs must be nonempty strings.")
    violations = []
    for appliance_id, appliance in appliances.items():
        violations.extend(validate_appliance_schedule(
            schedule.get(appliance_id, ()), appliance,
            appliance_id=appliance_id, horizon_slots=horizon_slots,
        ))
    for appliance_id in schedule:
        if appliance_id in appliances:
            continue
        operating_slots = schedule[appliance_id]
        _sequence(operating_slots, "operating_slots")
        for slot in operating_slots:
            _integer(slot, "operating slot")
        violations.append(_violation(
            appliance_id, "unknown_appliance", 1,
            "The scheduled appliance has no appliance definition.",
        ))
    return violations
