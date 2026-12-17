# Reproducing the retrospective analysis

From the repository root with Python 3.11.9 in a fresh virtual environment, run

    python -m pip install -r analysis/requirements.txt
    python analysis/run.py
    python analysis/verify.py

Use a new checkout for each run. The script refuses to overwrite analysis/results. Reference CSVs are in analysis/reference. No internet connection is needed after installing dependencies. A CPU run on the development machine took about a minute. No GPU is required.

The 245 rows share one split (seed 42, 171 training and 74 test rows). split.csv identifies the test set by fold −1 and the five shuffled inner validation folds by 0–4. Within every fold the model fits standardisation, univariate F regression selection of 30 features and RBF SVR on the fitting rows only. The objective is mean validation R². C and gamma are log-scaled over [0.1,100] and [0.0001,1]. Epsilon is linear over [0.001,0.5].

PSO is assigned to Milky, Oxidized and Fresh, SA to Cooked and a simplified leader-following AFSA variant to Fatty and Sweet. These are prespecified choices. Each search evaluates eight initial candidates and six rounds of eight proposals with seed 42. Preference uses the 48-point grid in run.py. These finite searches do not establish global optimality. Each selected pipeline is refitted on 171 rows. The test partition has been used in earlier project work. This is retrospective internal evaluation, with no external cohort.

metrics.csv lists selected parameters, mean inner CV R² (cv), test R² (r2), RMSE and MAE in score units. Per-target search files give candidate evaluations in order and fold scores. pred files contain raw, unclipped predictions and observations. The locally generated joblib files store fitted evaluation pipelines. Permutation SHAP explains the unbounded SVR output on the 30 selected standardised variables using 12 training background rows and five permutations per test sample. shap files contain the base value and additive contributions in score units. importance files summarise mean absolute contributions. These associations do not imply causality.

The release contains a new reanalysis. The web predictor uses different fixed parameters and was refitted on all rows. Web optimisation repeatedly queries its validation set. Neither web output is an independent estimate of these models' performance.
