
import random
import math
from copy import deepcopy
from time import perf_counter
from numbers import Integral, Real

from algorithms.genetic_algorithm import (
    _validate_hourly_config,
    initialize_population,
    selection,
    crossover,
    mutation,
    evaluate_population,
    validate_parameters,
)

from core.constraints import validate_schedule
from core.fitness import calculate_fitness
from data.data_loader import load_data


HORIZON_SLOTS = 24


def _get_allowed_slots(appliance):
    earliest = appliance.get("earliest_start", 0)
    latest = appliance.get("latest_end", 24)

    if latest == earliest:
        return list(range(HORIZON_SLOTS))

    if latest > earliest:
        return list(range(earliest, latest))

    return (
        list(range(earliest, HORIZON_SLOTS))
        + list(range(0, latest))
    )


def _create_neighbor(schedule, appliances, rng):
    """Create a neighboring schedule by moving an appliance."""
    neighbor = deepcopy(schedule)

    appliance_id = rng.choice(list(appliances.keys()))
    appliance = appliances[appliance_id]

    current_slots = list(neighbor.get(appliance_id, []))
    allowed_slots = _get_allowed_slots(appliance)
    full_day = len(allowed_slots) == HORIZON_SLOTS

    if not current_slots or not allowed_slots:
        return None

    slot_positions = {
        slot: position
        for position, slot in enumerate(allowed_slots)
    }

    try:
        positions = [slot_positions[slot] for slot in current_slots]
    except KeyError:
        return None
    if not full_day:
        positions.sort()

    direction = rng.choice([-1, 1])
    duration = appliance["duration"]

    if appliance.get("interruptible", False):
        selected_index = rng.randrange(len(positions))
        new_position = positions[selected_index] + direction

        if full_day:
            new_position %= HORIZON_SLOTS
        elif not 0 <= new_position < len(allowed_slots):
            return None

        new_positions = positions.copy()
        new_positions[selected_index] = new_position

        if len(set(new_positions)) != len(new_positions):
            return None

        if not full_day:
            new_positions.sort()

    else:
        new_positions = [
            position + direction for position in positions
        ]

        if full_day:
            new_positions = [
                position % HORIZON_SLOTS for position in new_positions
            ]
        elif any(
            position < 0 or position >= len(allowed_slots)
            for position in new_positions
        ):
            return None

        if len(new_positions) != duration:
            return None

        consecutive = list(range(new_positions[0], new_positions[0] + duration))
        if full_day:
            consecutive = [position % HORIZON_SLOTS for position in consecutive]
        if new_positions != consecutive:
            return None

    neighbor[appliance_id] = [
        allowed_slots[position] for position in new_positions
    ]

    return neighbor


def local_search(
    schedule,
    appliances,
    prices,
    solar,
    base_load,
    config=None,
    max_attempts=20,
    random_seed=None,
):
    """Improve a schedule using local search. Lower fitness is better."""

    if len(prices) != HORIZON_SLOTS:
        raise ValueError(
            "The current project requires exactly 24 hourly slots."
        )

    rng = random.Random(random_seed)

    best_schedule = deepcopy(schedule)

    best_metrics = calculate_fitness(
        best_schedule,
        appliances,
        prices,
        solar,
        base_load,
        config=config,
    )

    for _ in range(max_attempts):
        candidate = _create_neighbor(
            best_schedule,
            appliances,
            rng,
        )

        if candidate is None:
            continue

        violations = validate_schedule(
            candidate,
            appliances,
            horizon_slots=HORIZON_SLOTS,
        )

        if violations:
            continue

        candidate_metrics = calculate_fitness(
            candidate,
            appliances,
            prices,
            solar,
            base_load,
            config=config,
        )

        if candidate_metrics["fitness"] < best_metrics["fitness"]:
            best_schedule = candidate
            best_metrics = candidate_metrics

    return best_schedule, best_metrics


def run_memetic_algorithm(
    appliances,
    prices,
    solar,
    base_load,
    population_size=50,
    generations=100,
    mutation_rate=0.1,
    crossover_rate=0.8,
    elite_size=2,
    tournament_size=3,
    config=None,
    random_seed=None,
    local_search_rate=0.2,
    local_search_attempts=20,
):
    """Run the Memetic Algorithm using GA operators and local search."""

    validate_parameters(
        population_size,
        generations,
        mutation_rate,
        crossover_rate,
        elite_size,
        tournament_size,
    )

    if (
        isinstance(local_search_rate, bool)
        or not isinstance(local_search_rate, Real)
        or not math.isfinite(local_search_rate)
        or not 0 <= local_search_rate <= 1
    ):
        raise ValueError(
            "local_search_rate must be between 0 and 1."
        )

    if (
        isinstance(local_search_attempts, bool)
        or not isinstance(local_search_attempts, Integral)
        or local_search_attempts < 1
    ):
        raise ValueError(
            "local_search_attempts must be a positive integer."
        )

    start_time = perf_counter()

    horizon_slots = len(prices)

    if horizon_slots != HORIZON_SLOTS:
        raise ValueError(
            "The current project requires exactly 24 hourly slots."
        )

    if len(solar) != horizon_slots or len(base_load) != horizon_slots:
        raise ValueError(
            "Prices, solar, and base load must have the same length."
        )
    _validate_hourly_config(config)

    rng = random.Random(random_seed)

    # Step 1: Initialize the population.
    population = initialize_population(
        appliances,
        population_size,
        horizon_slots,
        rng,
    )

    history = []
    best_schedule = None
    best_result = None

    # Step 2: Evolution process.
    for generation in range(generations):

        results = evaluate_population(
            population,
            appliances,
            prices,
            solar,
            base_load,
            config,
        )

        fitness_scores = [
            result["fitness"] for result in results
        ]

        ranked_indices = sorted(
            range(len(population)),
            key=lambda index: fitness_scores[index],
        )

        generation_best_index = ranked_indices[0]
        generation_best_fitness = fitness_scores[
            generation_best_index
        ]

        # Save the best solution found so far.
        if (
            best_result is None
            or generation_best_fitness < best_result["fitness"]
        ):
            best_schedule = {
                appliance_id: slots.copy()
                for appliance_id, slots
                in population[generation_best_index].items()
            }

            best_result = results[generation_best_index].copy()

        history.append(best_result["fitness"])

        if generation == generations - 1:
            break

        # Step 3: Elitism.
        new_population = []

        for index in ranked_indices[:elite_size]:
            new_population.append({
                appliance_id: slots.copy()
                for appliance_id, slots in population[index].items()
            })

        # Step 4: Selection, crossover, mutation, and local search.
        while len(new_population) < population_size:

            parent1 = selection(
                population,
                fitness_scores,
                tournament_size,
                rng,
            )

            parent2 = selection(
                population,
                fitness_scores,
                tournament_size,
                rng,
            )

            child = crossover(
                parent1,
                parent2,
                crossover_rate,
                rng,
            )

            child = mutation(
                child,
                appliances,
                mutation_rate,
                horizon_slots,
                rng,
            )

            if rng.random() < local_search_rate:
                child, _ = local_search(
                    child,
                    appliances,
                    prices,
                    solar,
                    base_load,
                    config=config,
                    max_attempts=local_search_attempts,
                    random_seed=rng.randint(0, 2**32 - 1),
                )

            new_population.append(child)

        population = new_population

    runtime_seconds = perf_counter() - start_time

    return {
        "best_schedule": best_schedule,
        "best_fitness": best_result["fitness"],
        "best_metrics": best_result,
        "fitness_history": history,
        "generations": generations,
        "population_size": population_size,
        "runtime_seconds": runtime_seconds,
    }


def optimize_day(
    date,
    population_size=50,
    generations=100,
    mutation_rate=0.1,
    crossover_rate=0.8,
    elite_size=2,
    tournament_size=3,
    config=None,
    random_seed=None,
    local_search_rate=0.2,
    local_search_attempts=20,
):
    """Load one daily scenario and optimize its appliance schedule."""

    appliances, prices, solar, base_load = load_data(date)

    return run_memetic_algorithm(
        appliances=appliances,
        prices=prices,
        solar=solar,
        base_load=base_load,
        population_size=population_size,
        generations=generations,
        mutation_rate=mutation_rate,
        crossover_rate=crossover_rate,
        elite_size=elite_size,
        tournament_size=tournament_size,
        config=config,
        random_seed=random_seed,
        local_search_rate=local_search_rate,
        local_search_attempts=local_search_attempts,
    )
