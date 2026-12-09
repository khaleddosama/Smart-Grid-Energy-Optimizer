
import random
import math

from collections.abc import Mapping
from numbers import Integral, Real

from core.fitness import calculate_fitness
from data.data_loader import load_data


# Generate the operating time slots for one appliance.
def create_gene(appliance, horizon_slots=24, rng=None):
    if rng is None:
        rng = random

    duration = appliance["duration"]
    start = appliance.get("earliest_start", 0)
    end = appliance.get("latest_end", horizon_slots)

    # Calculate the available operating window.
    window_length = (end - start) % horizon_slots or horizon_slots
    full_day = window_length == horizon_slots

    if duration > window_length:
        raise ValueError(
            "Appliance duration cannot exceed its operating window."
        )

    if appliance.get("interruptible", False):
        available_phases = list(range(window_length))

        selected_phases = sorted(
            rng.sample(available_phases, duration)
        )
        if full_day and len(selected_phases) > 1:
            # Rotate without changing the cyclic order of execution.
            first = rng.randrange(len(selected_phases))
            selected_phases = selected_phases[first:] + selected_phases[:first]

        return [
            (start + phase) % horizon_slots
            for phase in selected_phases
        ]

    # Generate consecutive time slots for non-interruptible appliances.
    start_count = window_length if full_day else window_length - duration + 1
    possible_starts = list(range(start_count))
    selected_start = rng.choice(possible_starts)

    return [
        (start + selected_start + offset) % horizon_slots
        for offset in range(duration)
    ]


# Generate one complete schedule containing all appliances.
def create_chromosome(appliances, horizon_slots=24, rng=None):
    if rng is None:
        rng = random

    chromosome = {}

    for appliance_id, appliance in appliances.items():
        chromosome[appliance_id] = create_gene(
            appliance, horizon_slots, rng
        )

    return chromosome


# Generate the initial population.
def initialize_population(
    appliances, population_size, horizon_slots=24, rng=None
):
    if rng is None:
        rng = random

    return [
        create_chromosome(appliances, horizon_slots, rng)
        for _ in range(population_size)
    ]


# Select the best parent using tournament selection.
def selection(population, fitness_scores, tournament_size=3, rng=None):
    if rng is None:
        rng = random

    candidates = rng.sample(
        range(len(population)),
        min(tournament_size, len(population))
    )

    winner = min(
        candidates,
        key=lambda index: fitness_scores[index]
    )

    return population[winner]


# Combine two parent chromosomes to create a child.
def crossover(parent1, parent2, crossover_rate=0.8, rng=None):
    if rng is None:
        rng = random

    if rng.random() > crossover_rate:
        return {
            appliance_id: slots.copy()
            for appliance_id, slots in parent1.items()
        }

    child = {}

    for appliance_id in parent1:
        if rng.random() < 0.5:
            child[appliance_id] = parent1[appliance_id].copy()
        else:
            child[appliance_id] = parent2[appliance_id].copy()

    return child


# Randomly change the operating time of some appliances.
def mutation(
    chromosome,
    appliances,
    mutation_rate=0.1,
    horizon_slots=24,
    rng=None
):
    if rng is None:
        rng = random

    mutated = {
        appliance_id: slots.copy()
        for appliance_id, slots in chromosome.items()
    }

    for appliance_id, appliance in appliances.items():
        if rng.random() < mutation_rate:
            mutated[appliance_id] = create_gene(
                appliance, horizon_slots, rng
            )

    return mutated


# Calculate the fitness score for every chromosome.
def evaluate_population(
    population,
    appliances,
    prices,
    solar,
    base_load,
    config=None
):
    results = [
        calculate_fitness(
            chromosome,
            appliances,
            prices,
            solar,
            base_load,
            config
        )
        for chromosome in population
    ]

    return results


# Validate the Genetic Algorithm parameters.
def validate_parameters(
    population_size,
    generations,
    mutation_rate,
    crossover_rate,
    elite_size,
    tournament_size
):
    integer_parameters = {
        "population_size": population_size,
        "generations": generations,
        "elite_size": elite_size,
        "tournament_size": tournament_size
    }

    for name, value in integer_parameters.items():
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"{name} must be an integer.")

    if population_size < 2:
        raise ValueError("Population size must be at least 2.")

    if generations < 1:
        raise ValueError("Generations must be at least 1.")

    if not 1 <= elite_size < population_size:
        raise ValueError(
            "Elite size must be between 1 and population size - 1."
        )

    if not 1 <= tournament_size <= population_size:
        raise ValueError(
            "Tournament size must be between 1 and population size."
        )

    rates = {
        "mutation_rate": mutation_rate,
        "crossover_rate": crossover_rate
    }

    for name, value in rates.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{name} must be a finite number between 0 and 1.")


def _validate_hourly_config(config):
    if not isinstance(config, Mapping):
        return

    for name, required in (("slot_duration_hours", 1.0),
                           ("planning_horizon_hours", 24.0)):
        if name in config:
            value = config[name]
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or value != required):
                raise ValueError(f"{name} must be {required} for 24 hourly slots.")


# Run the complete Genetic Algorithm.
def run_genetic_algorithm(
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
    random_seed=None
):
    # Validate the algorithm parameters.
    validate_parameters(
        population_size,
        generations,
        mutation_rate,
        crossover_rate,
        elite_size,
        tournament_size
    )

    # Create an independent random generator for this run.
    rng = random.Random(random_seed)

    # Check the planning horizon.
    horizon_slots = len(prices)

    if horizon_slots != 24:
        raise ValueError(
            "The current project requires exactly 24 hourly slots."
        )

    if len(solar) != horizon_slots or len(base_load) != horizon_slots:
        raise ValueError(
            "Prices, solar, and base load must have the same length."
        )
    _validate_hourly_config(config)

    # Step 1: Create the initial population.
    population = initialize_population(
        appliances,
        population_size,
        horizon_slots,
        rng
    )

    fitness_history = []
    best_schedule = None
    best_result = None

    # Step 2: Repeat the evolution process.
    for generation in range(generations):

        # Evaluate the current population.
        results = evaluate_population(
            population,
            appliances,
            prices,
            solar,
            base_load,
            config
        )

        fitness_scores = [
            result["fitness"] for result in results
        ]

        # Rank chromosomes from best to worst.
        ranked_indices = sorted(
            range(len(population)),
            key=lambda index: fitness_scores[index]
        )

        generation_best_index = ranked_indices[0]
        generation_best_fitness = fitness_scores[generation_best_index]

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

        # Store the best fitness found so far.
        fitness_history.append(best_result["fitness"])

        # Do not create an unevaluated population after the final generation.
        if generation == generations - 1:
            break

        # Step 3: Keep the best chromosomes unchanged (Elitism).
        new_population = []

        for index in ranked_indices[:elite_size]:
            new_population.append({
                appliance_id: slots.copy()
                for appliance_id, slots in population[index].items()
            })

        # Step 4: Create new chromosomes using genetic operators.
        while len(new_population) < population_size:

            parent1 = selection(
                population,
                fitness_scores,
                tournament_size,
                rng
            )

            parent2 = selection(
                population,
                fitness_scores,
                tournament_size,
                rng
            )

            child = crossover(
                parent1,
                parent2,
                crossover_rate,
                rng
            )

            child = mutation(
                child,
                appliances,
                mutation_rate,
                horizon_slots,
                rng
            )

            new_population.append(child)

        # Replace the old population with the new generation.
        population = new_population

    # Return the best schedule and its performance results.
    return {
        "best_schedule": best_schedule,
        "best_fitness": best_result["fitness"],
        "best_metrics": best_result,
        "fitness_history": fitness_history,
        "generations": generations,
        "population_size": population_size
    }


# Load the data for a selected day and run the Genetic Algorithm.
def optimize_day(
    date,
    population_size=50,
    generations=100,
    mutation_rate=0.1,
    crossover_rate=0.8,
    elite_size=2,
    tournament_size=3,
    config=None,
    random_seed=None
):
    appliances, prices, solar, base_load = load_data(date)

    return run_genetic_algorithm(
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
        random_seed=random_seed
    )
