"""Desktop interface for running and comparing appliance schedule optimizers."""

import sys
import tkinter as tk
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from time import perf_counter
from tkinter import ttk

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.genetic_algorithm import run_genetic_algorithm
from algorithms.memetic_algorithm import run_memetic_algorithm
from core.constraints import validate_schedule
from core.fitness import calculate_fitness
from data.data_loader import load_data
from experiments.run_experiments import SCENARIO_DATES, create_baseline


ALGORITHMS = {"GA": run_genetic_algorithm, "MA": run_memetic_algorithm}
COMPARE_BOTH = "Compare Both"
FIELDS = (
    ("Scenario date", SCENARIO_DATES[0], SCENARIO_DATES),
    ("Algorithm", "GA", (*ALGORITHMS, COMPARE_BOTH)),
    ("Population size", "50", ()),
    ("Generations", "100", ()),
    ("Random seed", "42", ()),
)


def read_settings(population, generations, seed):
    settings = {}
    for key, label, value in (
        ("population_size", "population size", population),
        ("generations", "generations", generations),
        ("random_seed", "random seed", seed),
    ):
        try:
            settings[key] = int(value)
        except ValueError:
            raise ValueError(f"Enter a whole number for {label}.") from None

    if settings["population_size"] < 3:
        raise ValueError("Population size must be at least 3 for the default algorithm settings.")
    if settings["generations"] < 1:
        raise ValueError("Generations must be at least 1.")
    return settings


def evaluate_selection(date, mode, settings):
    """Return metrics and displayable schedule rows for the selected mode."""
    data = load_data(date)
    appliances, prices, _, _ = data
    metrics_by_method = {}
    schedule_rows = []

    methods = (mode,)
    if mode == COMPARE_BOTH:
        baseline = create_baseline(appliances, len(prices))
        metrics_by_method["Baseline"] = calculate_fitness(baseline, *data)
        methods = tuple(ALGORITHMS)

    for method in methods:
        optimizer = ALGORITHMS[method]
        started = perf_counter()
        result = optimizer(*data, **settings)
        runtime = perf_counter() - started

        schedule = result["best_schedule"]
        violations = validate_schedule(schedule, appliances, horizon_slots=len(prices))
        metrics_by_method[method] = {
            **result["best_metrics"],
            "fitness": result["best_fitness"],
            "runtime_seconds": runtime,
            "is_valid": not violations,
        }
        for appliance_id, slots in schedule.items():
            name = appliances.get(appliance_id, {}).get("name") or appliance_id
            hours = ", ".join(f"{slot:02d}:00" for slot in slots)
            schedule_rows.append((method, name, hours))

    return metrics_by_method, schedule_rows


def evaluate_in_background(date, mode, settings, results):
    # The worker sends results back through the queue. Tk widgets stay on the main thread.
    try:
        results.put(evaluate_selection(date, mode, settings))
    except Exception as error:
        results.put(error)


def create_table(parent, columns, height):
    table = ttk.Treeview(parent, columns=[name for name, _ in columns],
                         height=height, show="headings")
    for name, width in columns:
        table.heading(name, text=name, anchor="w")
        table.column(name, width=width, anchor="w")
    return table


def fill_tables(metrics_table, schedule_table, metrics_by_method, schedule_rows):
    for method, metrics in metrics_by_method.items():
        runtime = metrics.get("runtime_seconds")
        metrics_table.insert("", "end", values=(
            method,
            f"{metrics['fitness']:.5f}",
            f"{metrics['total_cost_eur']:.4f}",
            f"{metrics['peak_grid_demand_kw']:.4f}",
            "-" if runtime is None else f"{runtime:.4f}",
            "Valid" if metrics["is_valid"] else "Invalid",
        ))
    for row in schedule_rows:
        schedule_table.insert("", "end", values=row)


def build_gui(root):
    root.title("Smart Grid Energy Optimizer")
    root.geometry("820x530")
    root.minsize(700, 450)
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)

    content = ttk.Frame(root, padding=16)
    content.grid(sticky="nsew")
    content.columnconfigure(0, weight=1)
    content.rowconfigure(4, weight=1)

    inputs = ttk.LabelFrame(content, text="Optimization inputs", padding=10)
    inputs.grid(row=0, column=0, sticky="ew")
    variables = {}
    input_widgets = []
    for column, (label, default, choices) in enumerate(FIELDS):
        inputs.columnconfigure(column, weight=1)
        ttk.Label(inputs, text=label).grid(row=0, column=column, sticky="w", padx=5)
        variable = tk.StringVar(master=root, value=default)
        variables[label] = variable
        if choices:
            widget = ttk.Combobox(inputs, textvariable=variable, values=choices,
                                  width=14, state="readonly")
        else:
            widget = ttk.Entry(inputs, textvariable=variable, width=12)
        widget.grid(row=1, column=column, sticky="ew", padx=5, pady=(4, 0))
        input_widgets.append(widget)

    buttons = ttk.Frame(content)
    buttons.grid(row=1, column=0, sticky="w", pady=(10, 0))
    status = tk.StringVar(master=root)
    ttk.Label(content, textvariable=status, wraplength=650).grid(
        row=2, column=0, sticky="w", pady=8
    )

    results_box = ttk.LabelFrame(content, text="Results", padding=8)
    results_box.grid(row=3, column=0, sticky="ew", pady=(0, 10))
    results_box.columnconfigure(0, weight=1)
    metrics_table = create_table(results_box, (
        ("Method", 100), ("Best fitness", 105), ("Cost (EUR)", 105),
        ("Peak (kW)", 105), ("Runtime (s)", 105), ("Validity", 90),
    ), height=3)
    metrics_table.grid(row=0, column=0, sticky="ew")

    schedule_box = ttk.LabelFrame(content, text="Appliance schedules", padding=8)
    schedule_box.grid(row=4, column=0, sticky="nsew")
    schedule_box.columnconfigure(0, weight=1)
    schedule_box.rowconfigure(0, weight=1)
    schedule_table = create_table(schedule_box, (
        ("Method", 90), ("Appliance", 180), ("Operating hours (slot starts)", 300),
    ), height=8)
    scrollbar = ttk.Scrollbar(schedule_box, orient="vertical", command=schedule_table.yview)
    schedule_table.configure(yscrollcommand=scrollbar.set)
    schedule_table.grid(row=0, column=0, sticky="nsew")
    scrollbar.grid(row=0, column=1, sticky="ns")

    def clear_results():
        for table in (metrics_table, schedule_table):
            table.delete(*table.get_children())

    def reset():
        for label, default, _ in FIELDS:
            variables[label].set(default)
        clear_results()
        status.set("")
        results_box.configure(text="Results")

    def set_running(running):
        state = "disabled" if running else "!disabled"
        for widget in (*input_widgets, *buttons.winfo_children()):
            widget.state((state,))

    def finish_run(results, date, settings):
        try:
            outcome = results.get_nowait()
        except Empty:
            root.after(50, finish_run, results, date, settings)
            return

        set_running(False)
        if isinstance(outcome, Exception):
            status.set(f"Optimization failed. {outcome}")
            return

        metrics_by_method, schedule_rows = outcome
        fill_tables(metrics_table, schedule_table, metrics_by_method, schedule_rows)
        status.set(f"Completed for {date} | Population {settings['population_size']} | "
                   f"Generations {settings['generations']} | Seed {settings['random_seed']}")

    def start_run(compare=False):
        clear_results()
        results_box.configure(text="Results")
        try:
            settings = read_settings(variables["Population size"].get(),
                                     variables["Generations"].get(), variables["Random seed"].get())
        except ValueError as error:
            status.set(str(error))
            return

        if compare:
            variables["Algorithm"].set(COMPARE_BOTH)
        mode = variables["Algorithm"].get()
        date = variables["Scenario date"].get()
        if mode == COMPARE_BOTH:
            results_box.configure(text="Comparison")
        target = "GA and MA" if mode == COMPARE_BOTH else mode
        status.set(f"Running {target} for {date}...")
        set_running(True)
        results = Queue()
        Thread(target=evaluate_in_background, args=(date, mode, settings, results),
               daemon=True).start()
        root.after(50, finish_run, results, date, settings)

    for column, (label, command) in enumerate((
        ("Run Optimization", start_run),
        ("Compare Algorithms", lambda: start_run(compare=True)),
        ("Reset", reset),
    )):
        ttk.Button(buttons, text=label, command=command).grid(row=0, column=column, padx=(0, 8))


if __name__ == "__main__":
    root = tk.Tk()
    build_gui(root)
    root.mainloop()
