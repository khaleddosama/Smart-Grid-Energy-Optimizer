import csv
import json
from datetime import date as CalendarDate
from math import isfinite
from pathlib import Path


_DATA_DIR = Path(__file__).resolve().parent
_VALUE_COLUMNS = ("price_eur_kwh", "solar_kw", "base_load_kw")
_REQUIRED_COLUMNS = ("date", "slot", *_VALUE_COLUMNS)
_SLOTS_PER_DAY = 24


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _json_number(text):
    value = float(text)
    if not isfinite(value):
        raise ValueError(f"non-finite JSON number {text!r}")
    return value


def load_appliances() -> dict:
    """Read the appliance mapping and preserve its profiles and metadata."""
    path = _DATA_DIR / "appliances.json"
    try:
        with path.open(encoding="utf-8-sig") as stream:
            appliances = json.load(
                stream, object_pairs_hook=_unique_object,
                parse_float=_json_number, parse_constant=_json_number,
            )
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from exc

    if not isinstance(appliances, dict):
        raise ValueError(f"{path.name}: expected an object keyed by appliance ID.")
    for appliance_id, config in appliances.items():
        if not appliance_id.strip() or not isinstance(config, dict):
            raise ValueError(f"{path.name}: invalid appliance entry {appliance_id!r}.")
        if not {"power_kw", "duration"} <= config.keys():
            raise ValueError(
                f"{path.name}: appliance {appliance_id!r} requires power_kw and duration."
            )
    return appliances


def _hour_values(row, location):
    values = []
    for column in _VALUE_COLUMNS:
        text = row[column]
        if text is None or not text.strip():
            raise ValueError(f"{location}: missing {column}.")
        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError(f"{location}: {column} must be numeric.") from exc
        if not isfinite(value):
            raise ValueError(f"{location}: {column} must be finite.")
        if column != "price_eur_kwh" and value < 0:
            raise ValueError(f"{location}: {column} must be nonnegative.")
        values.append(value)
    return tuple(values)


def load_daily_scenario(date: str) -> tuple[list[float], list[float], list[float]]:
    """Return prices (EUR/kWh), solar (kW), and base load (kW) for YYYY-MM-DD."""
    try:
        if CalendarDate.fromisoformat(date).isoformat() != date:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError("Scenario date must be a string in YYYY-MM-DD format.") from exc

    path = _DATA_DIR / "daily_scenarios.csv"
    hours = {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            header = reader.fieldnames or []
            missing = [column for column in _REQUIRED_COLUMNS if column not in header]
            if missing:
                raise ValueError(f"{path.name}: missing columns {', '.join(missing)}.")
            if len(header) != len(set(header)):
                raise ValueError(f"{path.name}: duplicate column names.")

            for row in reader:
                location = f"{path.name}, line {reader.line_num}"
                if not (row["date"] or "").strip():
                    raise ValueError(f"{location}: missing date.")
                if row["date"] != date:
                    continue
                if None in row:
                    raise ValueError(f"{location}: more values than columns.")
                try:
                    slot = int(row["slot"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{location}: slot must be an integer.") from exc
                if not 0 <= slot < _SLOTS_PER_DAY:
                    raise ValueError(f"{location}: slot {slot} is outside 0–23.")
                if slot in hours:
                    raise ValueError(f"{location}: duplicate slot {slot} for {date}.")
                hours[slot] = _hour_values(row, location)
    except (csv.Error, UnicodeError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc

    if not hours:
        raise ValueError(f"{path.name}: no scenario found for {date}.")
    missing_slots = sorted(set(range(_SLOTS_PER_DAY)) - hours.keys())
    if missing_slots:
        raise ValueError(f"{path.name}: {date} is missing slots {missing_slots}.")

    prices, solar, base_load = zip(*(hours[slot] for slot in range(_SLOTS_PER_DAY)))
    return list(prices), list(solar), list(base_load)


def load_data(date: str) -> tuple[dict, list[float], list[float], list[float]]:
    """Return appliances followed by the three hourly input lists."""
    appliances = load_appliances()
    prices, solar, base_load = load_daily_scenario(date)
    return appliances, prices, solar, base_load
