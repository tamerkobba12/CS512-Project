"""make_variants_figure.py - plots/4_bpso_variants.png: the BPSO as written in the slides against the code's two additions.

Runs MainMLR.py's BPSO three extra times with the same seed (42), switching the additions off:
  As in the slides            MAX_VELOCITY = inf, RESTART_STUCK = False
  Restart stuck rows only     MAX_VELOCITY = inf, RESTART_STUCK = True
  Both (final code)           MAX_VELOCITY = 1,   RESTART_STUCK = True
Nothing is written to the output csv files of MainMLR.py (the models go to memory only), so plot_results.py is not affected.
Takes about 15 minutes per version.   Run from src/Training:  python make_variants_figure.py
"""
import contextlib
import csv
import io
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plot_results as pr

HERE = Path(__file__).resolve().parent
SOURCE = (HERE / "MainMLR.py").read_text().replace("\nmain()\n", "\n")    # the classes only, without running main()
VERSIONS = {"As in the slides": (np.inf, False), "Restart stuck rows only": (np.inf, True), "Both (final code)": (1.0, True)}
COLORS = ["#898781", "#1baf7a", "#2a78d6"]
GA_BEST = 0.31      # Project 1 genetic algorithm


def run_version(max_velocity, restart):
    module = {"__name__": "bpso_variant", "__file__": str(HERE / "MainMLR.py")}
    exec(compile(SOURCE, "MainMLR.py", "exec"), module)
    module.update(MAX_VELOCITY=max_velocity, RESTART_STUCK=restart)        # the two switches
    np.random.seed(42)
    data = module["FromDataFileMLR"].DataFromFile().getAllOfTheData()
    numOfFea = data[0].shape[1]
    swarm = module["BPSO"](50, numOfFea)
    fileW = csv.writer(io.StringIO())
    model = module["mlr"].MLR()
    population = swarm.Create_A_Population(50, numOfFea)
    _, fitness = swarm.analyzer.validate_model(model, fileW, population, *data)
    swarm.CreateInitialVelocity(50, numOfFea)
    swarm.LocalBestM, swarm.LocalBestM_Fit = population.copy(), fitness.copy()
    swarm.FindGlobalBestRow()
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        return swarm.PerformOneThousndIterations(50, numOfFea, population, fitness, model, fileW, *data)


history = {name: run_version(*switches) for name, switches in VERSIONS.items()}
list(map(lambda item: print(f"{item[0]}: best fitness at the end {item[1][-1]:.3f}"), history.items()))

fig, ax = plt.subplots(figsize=(9.5, 4.8))
fig.subplots_adjust(left=0.09, right=0.975, top=0.80, bottom=0.14)
list(map(lambda item, color: ax.plot(np.arange(2, len(item[1]) + 2), item[1], color=color,
                                     linewidth=2 if "final" in item[0] else 1.6,
                                     label=f"{item[0]}  (end {item[1][-1]:.2f})"), history.items(), COLORS))
ax.axhline(GA_BEST, color=pr.MUTED, linestyle=(0, (4, 3)), linewidth=0.9)
ax.text(1000, GA_BEST + 0.01, f"Project 1 GA: {GA_BEST}", ha="right", va="bottom", fontsize=8.5, color=pr.INK2)
ax.set_xlabel("Generation")
ax.set_ylabel("Global best fitness")
ax.set_xlim(0, 1000)
ax.legend(loc="upper right")
ax.set_title("Global best fitness per generation (lower is better)")
(HERE / "plots").mkdir(exist_ok=True)
pr.finish(fig, "Why the two additions were needed",
          "Same seed (42) and settings; only the velocity cap and the restart of stuck rows differ",
          "4_bpso_variants.png", HERE / "plots")
print("Saved plots/4_bpso_variants.png")
