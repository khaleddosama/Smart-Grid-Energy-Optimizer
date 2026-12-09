import sys
import time
from itertools import product
from pathlib import Path
from statistics import mean

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.genetic_algorithm import run_genetic_algorithm
from algorithms.memetic_algorithm import run_memetic_algorithm
from core.constraints import validate_schedule
from core.fitness import calculate_fitness
from data.data_loader import load_data


SCENARIO_DATES = (
    "2026-11-02",
    "2026-11-22",
    "2026-11-27",
    "2026-11-28",
    "2026-11-29",
)
RANDOM_SEEDS = (42, 123, 2026)
GENERATION_COUNTS = (5, 10, 20)
GA_SETTINGS = {
    "population_size": 50,
    "mutation_rate": 0.1,
    "crossover_rate": 0.8,
    "elite_size": 2,
    "tournament_size": 3,
}
MA_SETTINGS = {"local_search_rate": 0.2, "local_search_attempts": 20}
ALGORITHMS = {
    "GA": (run_genetic_algorithm, {}),
    "MA": (run_memetic_algorithm, MA_SETTINGS),
}

#bne3ml gadwal mabda2yan w kol gehaz bnshoof elstart bta3o feen w duration 2ad ehh w nrga3 elgadwal
def create_baseline(appliances, horizon_slots):
    schedule = {}
    for appliance_id, appliance in appliances.items():
        start = appliance.get("earliest_start", 0)
        schedule[appliance_id] = [
            (start + offset) % horizon_slots
            for offset in range(appliance["duration"])
        ]
    return schedule
#bne3ml evaluate ala no3 algorithm wahed bestkhdam function wahda
def run_optimization(algorithm, optimizer, date, seed, settings, data):
    appliances, prices, _, _ = data
    run = {
        "algorithm": algorithm,
        "date": date,
        "seed": seed,
        "settings": settings,
        "appliance_count": len(appliances),
        "fitness": None,
        "total_cost_eur": None,
        "peak_grid_demand_kw": None,
        "is_valid": None,
        "fitness_history": [],
        "constraint_violations": [],
        "error": None,
    }
    try:
        start = time.perf_counter()
        try:
            result = optimizer(*data, random_seed=seed, **settings)
        finally:
            run["runtime_seconds"] = time.perf_counter() - start

        metrics = result["best_metrics"]
        run.update(
            fitness=result["best_fitness"],
            total_cost_eur=metrics["total_cost_eur"],
            peak_grid_demand_kw=metrics["peak_grid_demand_kw"],
            fitness_history=result["fitness_history"],
        )
        violations = validate_schedule(
            result["best_schedule"], appliances, horizon_slots=len(prices)
        )
        run.update(is_valid=not violations, constraint_violations=violations)
    except Exception as error:
        run["error"] = f"{type(error).__name__}: {error}"
    return run

#bytba3 invalid experiment label w bygeeb kol constraints elviolated w ye3rdlna error message
def report_invalid(label, violations):
    print(f"INVALID {label}")
    for violation in violations:
        print(f"  {violation['appliance_id']} ({violation['constraint']})"
              f" - {violation['message']}")

#betshaghal el GA w MA b settings mokhtalefa (seeds w generations).Ba3d keda bet5azen el results, bet3rad ay errors aw invalid schedules,
def run_experiments():
    """Return all attempted optimization runs and the baseline metrics by date."""
    runs = []
    baselines = {}
    for date in SCENARIO_DATES:
        try:
            data = load_data(date)
        except (OSError, ValueError) as error:
            print(f"FAILED {date} data load - {error}. No runs attempted for this date.")
            continue

        appliances, prices, _, _ = data
        try:
            schedule = create_baseline(appliances, len(prices))
            # Core fitness evaluates the baseline and validates it via validate_schedule.
            baseline = calculate_fitness(schedule, *data)
            baselines[date] = baseline
            if not baseline["is_valid"]:
                report_invalid(f"baseline {date}", baseline["constraint_violations"])
        except (TypeError, ValueError) as error:
            print(f"FAILED baseline {date} - {error}")

        for generations, seed, algorithm in product(GENERATION_COUNTS, RANDOM_SEEDS, ALGORITHMS):
            optimizer, extra_settings = ALGORITHMS[algorithm]
            settings = {**GA_SETTINGS, **extra_settings, "generations": generations}
            run = run_optimization(algorithm, optimizer, date, seed, settings, data)
            runs.append(run)
            label = f"{algorithm} {date} | {generations} generations | seed {seed}"
            if run["error"]:
                print(f"FAILED {label} - {run['error']}")
            elif not run["is_valid"]:
                report_invalid(label, run["constraint_violations"])
    return runs, baselines


def print_average(date, algorithm, generations, results, expected):
    valid = [result for result in results if result["is_valid"]]
    fitness, cost, peak, runtime = "-", "-", "-", "-"
    if valid:
        fitness = f"{mean(row['fitness'] for row in valid):.5f}"
        cost = f"{mean(row['total_cost_eur'] for row in valid):.4f}"
        peak = f"{mean(row['peak_grid_demand_kw'] for row in valid):.4f}"
        if algorithm != "Baseline":
            runtime = f"{mean(row['runtime_seconds'] for row in valid):.4f}"
    count = f"{len(valid)}/{expected}"
    print(f"{date:<12}{algorithm:<10}{generations:>5}{count:>9}"
          f"{fitness:>11}{cost:>12}{peak:>11}{runtime:>12}")


def print_summary(runs, baselines, expected_runs):
    valid = sum(run["is_valid"] is True for run in runs)
    invalid = sum(run["is_valid"] is False for run in runs)
    failed = sum(run["error"] is not None for run in runs)
    valid_baselines = sum(baseline["is_valid"] for baseline in baselines.values())
    print(f"\nOptimization runs attempted {len(runs)}/{expected_runs} | "
          f"Valid {valid} | Invalid {invalid} | Failed {failed}")
    print(f"Valid baseline schedules {valid_baselines}/{len(SCENARIO_DATES)}")
    print("Averages use valid schedules. Lower fitness is better.")
    print("Equal generation counts give equal generation budgets. MA adds local search.\n")
    print(f"{'Scenario':<12}{'Algorithm':<10}{'Gens':>5}{'Valid':>9}"
          f"{'Fitness':>11}{'Cost (EUR)':>12}{'Peak (kW)':>11}{'Runtime (s)':>12}")

    print_average("All dates", "Baseline", "-", baselines.values(), len(SCENARIO_DATES))
    for algorithm in ALGORITHMS:
        results = [run for run in runs if run["algorithm"] == algorithm]
        print_average("All dates", algorithm, "All", results, expected_runs // len(ALGORITHMS))

    for date in SCENARIO_DATES:
        print()
        baseline = [baselines[date]] if date in baselines else []
        print_average(date, "Baseline", "-", baseline, 1)
        for generations, algorithm in product(GENERATION_COUNTS, ALGORITHMS):
            group = [
                run for run in runs
                if run["date"] == date and run["algorithm"] == algorithm
                and run["settings"]["generations"] == generations
            ]
            print_average(date, algorithm, generations, group, len(RANDOM_SEEDS))
    return valid == expected_runs and valid_baselines == len(SCENARIO_DATES)


if __name__ == "__main__":
    expected_runs = (
        len(SCENARIO_DATES) * len(GENERATION_COUNTS) * len(RANDOM_SEEDS) * len(ALGORITHMS)
    )
    runs, baselines = run_experiments()
    sys.exit(0 if print_summary(runs, baselines, expected_runs) else 1)
