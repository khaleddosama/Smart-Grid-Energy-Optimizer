import csv
from copy import deepcopy
from datetime import date
from math import isclose, isfinite
from pathlib import Path
import sys
from time import perf_counter

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.genetic_algorithm import run_genetic_algorithm
from algorithms.memetic_algorithm import run_memetic_algorithm
from core.constraints import validate_schedule
from core.fitness import calculate_fitness
from data.data_loader import load_appliances, load_data


GA = "Genetic Algorithm (GA)"
MA = "Memetic Algorithm (MA)"
COMPARE = "Compare Both (GA vs MA)"
MODES = {COMPARE: ("GA", "MA"), GA: ("GA",), MA: ("MA",)}
RUNNERS = {"GA": run_genetic_algorithm, "MA": run_memetic_algorithm}
NAMES = {"GA": GA, "MA": MA}
METRICS = (
    ("Best Fitness", "fitness", 5),
    ("Electricity Cost (€)", "total_cost_eur", 2),
    ("Peak Grid Demand (kW)", "peak_grid_demand_kw", 3),
    ("Runtime (s)", "runtime_seconds", 3),
)


def scenario_dates():
    """Read the date index so the loader can open the selected scenario."""
    with (ROOT / "data" / "daily_scenarios.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        reader = csv.DictReader(stream, strict=True)
        if "date" not in (reader.fieldnames or []):
            raise ValueError("The scenario CSV is missing its date column.")
        dates = set()
        for row in reader:
            value = row["date"] or ""
            if date.fromisoformat(value).isoformat() != value:
                raise ValueError(f"Invalid scenario date: {value!r}. Use YYYY-MM-DD.")
            dates.add(value)
    return sorted(dates)


def appliance_rows(appliances):
    rows = []
    for key, appliance in appliances.items():
        start = appliance.get("earliest_start", 0)
        end = appliance.get("latest_end", 24)
        window = "All day" if start == end else f"{start:02d}:00–{end:02d}:00"
        if end < start:
            window += " (overnight)"
        rows.append({
            "Appliance": appliance.get("name", key),
            "Power (kW)": appliance["power_kw"],
            "Duration (h)": appliance["duration"],
            "Operating window": window,
            "Interruptible": "Yes" if appliance.get("interruptible") else "No",
        })
    return rows


def run_and_verify(runner, data, settings):
    appliances, prices, _, _ = data
    runner_inputs = deepcopy(data)
    start = perf_counter()
    result = runner(*runner_inputs, **settings)
    runtime = perf_counter() - start

    schedule = result["best_schedule"]
    if set(schedule) != set(appliances):
        raise ValueError("The returned schedule does not match the appliance list.")
    violations = validate_schedule(schedule, appliances, horizon_slots=len(prices))
    if violations:
        details = "; ".join(f"{v['appliance_id']}: {v['message']}" for v in violations)
        raise ValueError(f"Invalid appliance schedule. {details}")

    metrics = calculate_fitness(schedule, *data, config=settings.get("config"))
    if not metrics["is_valid"]:
        raise ValueError("Core Fitness did not validate the schedule.")
    for label, key, _ in METRICS[:-1]:
        reported = result["best_metrics"][key]
        if not (isfinite(reported) and isfinite(metrics[key])):
            raise ValueError(f"{label} must be finite.")
        if not isclose(reported, metrics[key], rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"{label} does not match the independently calculated value.")
    if not isclose(result["best_fitness"], metrics["fitness"], rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("The optimizer's best fitness does not match Core Fitness.")

    history = result.get("fitness_history")
    if (not history or len(history) != settings["generations"]
            or not all(isfinite(value) for value in history)
            or any(a < b for a, b in zip(history, history[1:]))
            or history[-1] != result["best_fitness"]
            or not isclose(history[-1], metrics["fitness"], rel_tol=1e-9, abs_tol=1e-9)):
        raise ValueError("The optimizer returned an inconsistent fitness history.")
    grid = metrics["grid_import_kw"]
    if len(grid) != len(prices) or not all(isfinite(value) for value in grid):
        raise ValueError("The grid import profile contains invalid values.")
    return {
        "schedule": schedule, "history": history, "grid": grid,
        **{key: metrics[key] for _, key, _ in METRICS[:-1]},
        "runtime_seconds": runtime,
    }


def show_result(name, appliances, result, columns):
    st.subheader(NAMES[name])
    for offset in range(0, len(METRICS), columns):
        for column, (label, key, digits) in zip(st.columns(columns), METRICS[offset:]):
            column.metric(label, f"{result[key]:.{digits}f}", border=True)

    history = result.get("history")
    reached_at = (
        f"Generation {history.index(history[-1]) + 1}" if history else "Unavailable"
    )
    st.caption(f"Best Fitness Reached At: {reached_at}")

    schedule = result["schedule"]
    st.markdown("**Optimized appliance schedule**")
    st.dataframe([
        {
            "Appliance": appliance.get("name", key),
            "Operating hours": " → ".join(f"{slot:02d}:00" for slot in schedule[key]),
            "Duration (h)": len(schedule[key]),
            "Power (kW)": appliance["power_kw"],
        }
        for key, appliance in appliances.items()
    ], hide_index=True)


def comparison_rows(results):
    rows = []
    for label, key, digits in METRICS:
        ga, ma = (results[name][key] for name in ("GA", "MA"))
        tied = isclose(ga, ma, rel_tol=0.0, abs_tol=10 ** -digits)
        rows.append({
            "Metric": label,
            "GA": f"{ga:.{digits}f}",
            "MA": f"{ma:.{digits}f}",
            "Better": "Tie" if tied else "GA" if ga < ma else "MA",
        })
    return rows


def main():
    st.set_page_config(page_title="Smart-Grid Energy Optimizer", layout="wide")
    st.title("Smart-Grid Energy Optimizer")
    st.caption("Demand Side Management using Genetic and Memetic Algorithms")
    try:
        dates, appliances = scenario_dates(), load_appliances()
    except (OSError, ValueError, csv.Error) as error:
        st.error(f"Could not load the optimizer data. {error}")
        return
    if not dates or not appliances:
        st.warning("Configure at least one daily scenario and one appliance to continue.")
        return

    with st.sidebar:
        st.header("Configuration")
        selected_date = st.selectbox("Daily Scenario", dates)
        mode = st.selectbox("Algorithm Mode", list(MODES))
        shared = {
            "population_size": st.number_input("Population Size", min_value=3, value=50),
            "generations": st.number_input("Generations", min_value=1, value=20),
            "mutation_rate": st.slider("Mutation Rate", 0.0, 1.0, 0.1, 0.01),
            "crossover_rate": st.slider("Crossover Rate", 0.0, 1.0, 0.8, 0.01),
            "random_seed": st.number_input("Random Seed", min_value=0, value=42),
        }
        ma_settings = {}
        if "MA" in MODES[mode]:
            st.subheader("Local Search")
            ma_settings = {
                "local_search_rate": st.slider("Local Search Rate", 0.0, 1.0, 0.2, 0.01),
                "local_search_attempts": st.number_input("Local Search Attempts", min_value=1, value=20),
            }
        clicked = st.button("Run Optimization", type="primary", width="stretch")

    st.subheader("Current appliances")
    st.dataframe(appliance_rows(appliances), hide_index=True)
    request = (selected_date, mode, shared, ma_settings)
    if clicked:
        st.session_state.pop("optimization_result", None)
        try:
            data = load_data(selected_date)
            if not data[0]:
                raise ValueError("No appliances are configured for optimization.")
        except (OSError, ValueError) as error:
            st.error(f"Could not load the selected scenario. {error}")
            return

        results, errors = {}, {}
        for name in MODES[mode]:
            settings = {**shared, **(ma_settings if name == "MA" else {})}
            try:
                with st.spinner(f"Running {NAMES[name]}…"):
                    results[name] = run_and_verify(RUNNERS[name], data, settings)
            except Exception as error:
                errors[name] = str(error) or type(error).__name__
        st.session_state["optimization_result"] = (request, data[0], results, errors)

    saved = st.session_state.get("optimization_result")
    if saved is None:
        st.info("Select Run Optimization to schedule the appliances for this scenario.")
        return

    previous, run_appliances, results, errors = saved
    run_date, run_mode, run_shared, _ = previous
    st.header("Optimization results")
    st.caption(f"{run_date} · {run_mode} · Seed {run_shared['random_seed']}")
    if request != previous or appliances != run_appliances:
        st.info("Showing a previous run. Run optimization to apply the current settings and appliances.")
    for name, error in errors.items():
        st.error(f"{NAMES[name]} did not complete verification. {error}")

    if run_mode == COMPARE and len(results) == 1:
        st.warning("Comparison unavailable because only one algorithm completed verification.")
    if not results:
        return

    if len(results) == 2:
        for name, column in zip(("GA", "MA"), st.columns(2)):
            with column:
                show_result(name, run_appliances, results[name], columns=2)
        st.subheader("Comparison summary")
        st.caption("One run per algorithm on the same scenario and seed. Lower is better. "
                   "Differences within one unit of the last displayed digit are ties.")
        st.dataframe(comparison_rows(results), hide_index=True)
    else:
        name, result = next(iter(results.items()))
        show_result(name, run_appliances, result, columns=4)

    st.caption("Operating hours follow execution order, including across midnight.")


if __name__ == "__main__":
    main()
