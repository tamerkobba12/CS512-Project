# Drug IC50 QSAR: Data Preprocessing and BPSO Feature Selection

Project 2: build linear QSAR models that predict drug potency (IC50) from molecular descriptors, using
binary particle swarm optimization (BPSO) to choose which descriptors each model uses. Project 1 used a
genetic algorithm (GA) for the same job; the preprocessing and the model are unchanged.

## Team

- Tamer Al Kobba
- Kyle Bertrand
- Mitchell Itzaina

## Status

| Part | Status |
|---|---|
| Data preprocessing (steps 1-12 of the cleaning guide) | Done |
| BPSO (feature selection and model fitting) | Done |
| Results and plots | Done (see [Results](#results)) |
| Write-up | Done (Project 2 report) |

## Project layout

```
Project/
  README.md
  requirements.txt
  data/
    raw/drugs_Data_Original.xlsx
    processed/                  the six files made by preprocessing.py
  src/
    preprocessing.py            cleans the data and writes data/processed
    Training/
      MainMLR.py                the BPSO (from the instructor's starter code)
      mlr.py                    multiple linear regression (the template's, unchanged)
      FromDataFileMLR.py        reads the six files in data/processed
      FromFinessFileMLR.py      fits each model, computes R2, Q2 and the fitness
      plot_results.py           metrics and plots for the best model
      make_variants_figure.py   figure 4: the BPSO as in the slides against the two additions
```

## How to run

```
pip install -r requirements.txt
cd src
python preprocessing.py         # writes the six files to data/processed
cd Training
python MainMLR.py               # runs the BPSO, writes a timestamped csv here and prints the best model
python plot_results.py          # metrics and plots of the best model, saved in plots/
python make_variants_figure.py  # optional, about 45 minutes: plots/4_bpso_variants.png
```

Run `MainMLR.py` and `plot_results.py` from `src/Training`: the BPSO output file is written to the folder you run it
from, and `plot_results.py` uses the newest one there. Useful options of `plot_results.py`:
`python plot_results.py <file>.csv` (a specific output file), `--min-all 0.7` (a stricter bar for all four values),
`--no-show` (save the figures without opening windows).

The full pipeline was checked with Python 3.13, pandas 3.0.5, NumPy 2.5.3, scikit-learn 1.9.1 and matplotlib 3.11.2.

## Data preprocessing

`src/preprocessing.py` reads `drugs_Data_Original.xlsx` (712 molecules, IC50 plus 5,270 descriptors) and
follows the cleaning guide: convert non-numeric values to NaN, remove rows with no IC50, remove columns with more than 50% NaN,
remove duplicates, remove constant and near-constant columns, IQR outliers to NaN, median imputation, standardization.
It also converts IC50 (nM) to pIC50 (`9 - log10(IC50 in nM)`), sorts by pIC50 and splits the data
(for every 4 rows: rows 1-2 to train, row 3 to validation, row 4 to test). The code uses NumPy, pandas and scikit-learn
functions on whole columns instead of Python loops wherever it can.

It creates the six files the instructor's `FromDataFileMLR.py` reads, in `data/processed/`:

| File | Content |
|---|---|
| `Train-Data.csv`, `Validation-Data.csv`, `Test-Data.csv` | the standardized descriptors (train mean 0, SD 1) |
| `Train-pIC50.csv`, `Validation-pIC50.csv`, `Test-pIC50.csv` | pIC50, one column, not scaled |

None of the six files has a header row (the instructor's format).

| Stage | Molecules | Descriptors |
|---|---|---|
| Raw | 712 | 5,270 |
| Remove molecules with no descriptors | 377 | 5,270 |
| Remove rows with missing/censored IC50 | 317 | 5,270 |
| Remove columns with more than 50% NaN | 317 | 3,818 |
| Remove duplicate rows | 294 | 3,818 |
| Remove constant / near-constant columns | 294 | 1,997 |
| Remove columns with no variation after outlier removal | 294 | 1,679 |
| Remove highly correlated columns (\|r\| > 0.95) | 294 | 751 |

Final sizes: train 148, validation 73, test 73 molecules, each with 751 descriptors.

### Where the code differs from the cleaning guide

Marked `ADDED` / `CHANGED` in the code.

1. **Excel input and ID columns.** The data is an `.xlsx`; "No." and "NAME" are identifiers, so they are dropped.
2. **Molecules with no descriptors are removed first (step 2b).** 335 of the 712 molecules have every descriptor missing.
   Left in, step 4 would delete 5,269 of the 5,270 descriptors (about half of every column is NaN because of those rows).
3. **The split happens before steps 7-9.** The outlier limits, medians, means and SDs are calculated on the training rows only, then
   applied to validation and test, so no information from them leaks into the preprocessing (as the guide recommends).
4. **Columns with no variation after imputation are removed.** After outliers become NaN and are imputed, 318 columns are constant in the
   training data. They cannot be scaled and would break the regression.
5. Fixed an indentation error in step 6b of the guide's sample code.
6. **Highly correlated columns are removed (step 8b).** Two descriptors that move almost together carry the same information, and a
   linear model can give them huge opposite coefficients that cancel on the training molecules but give a wild prediction for a
   molecule where the two differ. Of every group of such descriptors, the first one (in column order) is kept. The correlation is
   measured on the training molecules only. The limit is `CORRELATION_LIMIT` in `preprocessing.py`: 0.95 keeps 751 descriptors
   (0.9 would keep 582).

Items 2, 3 and 6 are our choices, not in the guide. Confirm them with the instructor.

## BPSO

The BPSO is in `src/Training/MainMLR.py`, filled in from the instructor's starter code (`Project2Files-BPSO-ForStudents`)
and the project slides. Every step works on whole NumPy matrices instead of loops over rows and columns.

| Part | What it does |
|---|---|
| Model | Multiple linear regression (`mlr.py`) on the selected descriptors, fitted on the training molecules |
| Population | 50 rows (particles) of 0/1 flags over the 751 descriptors |
| First population | As in Project 1: every descriptor has a 1.5% chance of being selected and a row has 5 to 15 descriptors |
| Velocity matrix | 50 x 751, random numbers between 0 and 1 to start |
| Local best matrix | Starts as the first population; row i is replaced when the new row i has a lower fitness |
| Global best row | The row of the local best matrix with the lowest fitness |
| Alpha | Starts at 0.5 and goes down by (0.5 - 0.33) / 1000 every generation; p = 0.5 (1 + alpha) |
| New population | For every element: velocity <= alpha keeps the old value; alpha < velocity <= p takes the local best value; p < velocity <= 1 takes the global best value; otherwise the old value |
| New velocity | abs(0.9 velocity + 2 r1 (local best - population) + 2 r2 (global best - population)), r1 and r2 new random numbers for every element |
| Generations | 1,000 populations in total (the first plus 999 new ones) |
| Fitness, scores, final model | Unchanged from Project 1 (`FromFinessFileMLR.py`, `pickBestModel`) |

The numbers are constants at the top of `MainMLR.py` (`NUM_ITERATIONS`, `ALPHA_START`, `ALPHA_END`, `C1`, `C2`,
`INERTIA_WEIGHT`, `MIN_FEATURES`, `MAX_FEATURES`, `EPS`). The seed is fixed (`np.random.seed(42)` in `main()`).

### Where the code differs from the starter code and the slides

Marked `ADDED` in the code.

1. **The velocity is capped at 1 (`MAX_VELOCITY`).** Where a row differs from its local best or the global best, the velocity
   formula keeps adding up to 2 + 2 every generation, so the velocity grows far above 1 (a median of about 10 after 60 generations).
   The slides' last rule ("otherwise keep the old value") then keeps that bit unchanged forever. Run exactly as in the slides,
   the swarm stopped changing after 26 generations at a fitness of 0.78.
2. **A row that did not change in a generation, or has no descriptors, restarts (`RESTART_STUCK`).** It gets a new random row
   (5 to 15 descriptors, as in the first population) and new random velocities; its local best row is kept, so it is still pulled
   back toward it. With only the cap, every row soon equals the global best row, the velocity falls to 0 and nothing changes again.
3. `getAValidrow` and `Create_A_Population` draw the number of descriptors (5 to 15, with the binomial chances of the template's
   draw-again loop) and then place them at random, for all rows at once. The result has the same distribution as the template's loop.
4. `createANewPopulation` returns the number of changed bits as well (the starter's loop expects two values), and the generations run
   through `map` over `OneIteration` (steps 5-7 of the slides).
5. `pickBestModel` and the 0.6 / 0.5 requirements are the same as in Project 1.

To run the slides' version unchanged, set `MAX_VELOCITY = np.inf` and `RESTART_STUCK = False`.

| Version (seed 42, 1,000 generations) | Global best fitness at the end |
|---|---|
| As in the slides | 0.78 (no change after generation 26) |
| Velocity cap only | 0.59 (no change after generation 8) |
| Restart of stuck rows only | 0.64 |
| Both (the code) | 0.23 |
| Project 1 GA, for comparison | 0.31 |

### A problem in the template's fitness code (not changed)

In `validate_model`, `cv_predict` refits the model 148 times (leave-one-out), and the validation and test predictions are made
after it, so they come from the last leave-one-out fit (147 molecules) instead of the fit on all 148. It changes R2 of the final
model's test set from 0.70 (refit on all 148, `plot_results.py`) to 0.71 (the output file). To fix it, move the two lines
`Yhat_validation = ...` and `Yhat_test = ...` above the `cv_predict` line. Project 1 has the same issue.

## Results

Run with seed 42 (1,000 generations, 31,980 models written; 11,541 different models reach 0.6 on all four values).
The output file has fewer rows than Project 1 because the same row is written once per generation and many particles share rows.

**Final model: 34 descriptors, fitness 0.23**

| | Training | Validation | Test |
|---|---|---|---|
| Molecules | 148 | 73 | 73 |
| R2 (R2pred for validation and test) | 0.94 | 0.91 | 0.70 |
| Q2 (leave-one-out) | 0.91 | | |
| RMSE | 0.33 | 0.37 | 0.67 |
| MAE | 0.25 | 0.29 | 0.51 |
| Pearson r | 0.97 | 0.96 | 0.85 |

Descriptors (0-based column positions in the processed data files):
20, 62, 128, 154, 216, 238, 248, 299, 355, 358, 398, 402, 409, 410, 432, 461, 491, 507, 529, 586, 592, 594, 613, 621,
637, 638, 646, 652, 681, 682, 690, 716, 735, 749.

`plot_results.py` writes `1_metrics.png`, `2_observed_vs_predicted.png`, `3_bpso_progress.png`, `model_metrics.csv` and
`predictions.csv` in `plots/`. `make_variants_figure.py` writes `4_bpso_variants.png`: it runs the BPSO again with the additions switched off
(the versions in the table above; about 15 minutes per version) and does not touch the output csv files.

### Notes

- **Compared with Project 1**, the BPSO model fits training and validation better (R2 0.94 / 0.91 against 0.91 / 0.86) but the test
  result is the same (0.70 against 0.71), with 34 descriptors instead of 25. The lower fitness mostly reflects a better fit to the
  validation molecules, which are part of the fitness.
- **34 descriptors for 148 training molecules** is about 4 molecules per descriptor, on the low side for MLR.
- **A few test molecules cause much of the test error.** Test molecule 62 (observed 7.85, predicted 5.32) is 19% of the squared test
  error; without it the R2 of test would be 0.76. The most potent test molecules (pIC50 of 7.5 or more, 13 molecules) are predicted
  0.49 too low on average.
