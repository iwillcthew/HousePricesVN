"""Run the grid-search trainers defined in Models.ipynb and save test metrics."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import warnings


NOTEBOOK = Path(__file__).with_name("Models.ipynb")
REGIONS = ("all", "hn", "sg")
COLUMNS = (
    "region", "setting", "model", "candidates", "cv_folds", "cv_scoring",
    "cv_score", "best_params", "mae", "rmse", "mape_pct", "r2", "warnings",
)
TRAINERS = {}
SPLITS = {}


def initialize():
    import matplotlib

    from run_experiments import DATA, SEED, TARGET, prepare_features

    matplotlib.use("Agg")
    scope = dict(DATA=DATA, SEED=SEED, TARGET=TARGET, prepare_features=prepare_features)
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook["cells"]):
        if "grid-definitions" in cell["metadata"].get("tags", []):
            code = compile("".join(cell["source"]), f"{NOTEBOOK.name} cell {index}", "exec")
            exec(code, scope)
    TRAINERS.update((trainer.__name__, trainer) for trainer in scope["model_trainers"])
    TRAINERS["data_proc"] = scope["data_proc"]


def run_one(region, setting, trainer):
    from collections import Counter

    import matplotlib.pyplot as plt
    from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
    from sklearn.model_selection import GridSearchCV

    from run_experiments import read_split

    key = (region, setting)
    if key not in SPLITS:
        SPLITS[key] = TRAINERS["data_proc"](setting, *read_split(region))
    x_train, y_train, x_test, y_test = SPLITS[key]
    with warnings.catch_warnings(record=True) as reported, redirect_stdout(io.StringIO()):
        warnings.simplefilter("always")
        fitted = TRAINERS[trainer](x_train, x_test, y_train, y_test)
        predictions = fitted.predict(x_test)
    plt.close("all")
    search = fitted if isinstance(fitted, GridSearchCV) else None
    model = search.best_estimator_ if search is not None else fitted
    return {
        "region": region, "setting": setting, "model": type(model).__name__,
        "candidates": len(search.cv_results_["params"]) if search is not None else 1,
        "cv_folds": search.n_splits_ if search is not None else 0,
        "cv_scoring": (search.refit if isinstance(search.scoring, list) else search.scoring)
        if search is not None else "",
        "cv_score": search.best_score_ if search is not None else "",
        "best_params": json.dumps(search.best_params_, sort_keys=True) if search is not None else "{}",
        "mae": mean_absolute_error(y_test, predictions),
        "rmse": mean_squared_error(y_test, predictions) ** 0.5,
        "mape_pct": 100 * mean_absolute_percentage_error(y_test, predictions),
        "r2": r2_score(y_test, predictions),
        "warnings": json.dumps(Counter(w.category.__name__ for w in reported), sort_keys=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--region", nargs="+", choices=REGIONS, default=REGIONS)
    parser.add_argument("--setting", nargs="+", type=int, choices=range(1, 5), default=(1, 2, 3, 4))
    parser.add_argument("--out", type=Path, default=NOTEBOOK.parents[1] / "results" / "metrics_grid.csv")
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    initialize()

    from run_experiments import read_split

    settings = list(dict.fromkeys(args.setting))
    tasks = []
    # Start the slowest searches first so their folds overlap with smaller fits.
    priority = ["train_svm", "train_catboost_regression", "train_random_forest"]
    trainer_names = priority + [name for name in TRAINERS if name not in (*priority, "data_proc")]
    for region in args.region:
        representatives = {}
        inputs = {}
        train, test = read_split(region)
        for setting in settings:
            features = TRAINERS["data_proc"](setting, train, test)
            equivalent = next((key for key, value in inputs.items()
                               if (features[0].shape == value[0].shape
                                   and (features[0] == value[0]).all()
                                   and (features[2] == value[2]).all())), None)
            if equivalent is None:
                inputs[setting] = features
                representatives[setting] = [setting]
            else:
                representatives[equivalent].append(setting)
        for setting, equivalents in representatives.items():
            tasks.extend((region, setting, trainer, equivalents) for trainer in trainer_names)

    tasks.sort(key=lambda task: (trainer_names.index(task[2]), REGIONS.index(task[0])))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        stream.flush()
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
            futures = {pool.submit(run_one, region, setting, trainer): equivalents
                       for region, setting, trainer, equivalents in tasks}
            for future in as_completed(futures):
                row = future.result()
                equivalents = futures[future]
                writer.writerows(row | {"setting": setting} for setting in equivalents)
                stream.flush()
                print(f"{row['region']} {equivalents} {row['model']} R²={row['r2']:.4f}", flush=True)


if __name__ == "__main__":
    main()
