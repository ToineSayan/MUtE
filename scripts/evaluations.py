#!/usr/bin/python
"""Evaluate erasure models (utility, concept probing, downstream accuracy, fairness) on several datasets.

Run from the repository root, e.g. `python -m scripts.evals`.
"""
import copy
import random
import time

import numpy as np
import pandas as pd
import torch

import erasers
from configs import load_config
from data.utils import load_data
from eval.erasure import nonlinear_probing
from eval.fairness import TPR_corr_coef, multiclass_demographic_parity, multiclass_TPR_RMS, train_clfs
from eval.utility import utility_MSE

DATASETS = ["GloVe", "DIAL", "biasbios", "jigsaw"]
MODELS = ["original", "LEACE","MUtE", "KRaM", "FaRM", "nonLEOPARD", "TACO", "constant"]

# Hyperparameter swept for the rank-based models: name of the init parameter and values per dataset
RANK_SWEEPS = {
    "nonLEOPARD": {
        "param": "rank",
        "values": {
            "GloVe": [50, 100, 150, 200, 225, 250, 298],
            "biasbios": [10, 50, 100, 200, 400, 700, 767],
            "DIAL": [5, 10, 20, 50, 100, 200, 299],
            "jigsaw": [10, 20, 50, 100, 200, 300, 400, 508],
        },
    },
    "TACO": {
        "param": "n_concepts_to_remove",
        "values": {
            "GloVe": [2, 10, 50, 100, 150, 199],
            "biasbios": [1, 10, 30, 50, 75, 99],
            "DIAL": [1, 10, 30, 50, 75, 99],
            "jigsaw": [4, 10, 30, 50, 75, 99],

        },
    },
}

# Models evaluated without a YAML config: model name -> eraser class in `erasers` (no init parameters)
CONFIGLESS_MODELS = {"original": "Identity", "LEACE": "LEACE", "constant": "Constant"}
# Data source passed to `load_data` and seed for config-less models (same as in the YAML configs)
DATA_SOURCES = {"GloVe": "GloVe", "biasbios": "biasbios", "DIAL": "deepmoji", "jigsaw": "jigsaw"}
DEFAULT_SEED = 42

N_PROBING = 10
# GPU probes (TorchMLPClassifier) when available, scikit-learn MLPClassifier otherwise
ACCELERATE = torch.cuda.is_available()
PRINT_WIDTH = 30
RESULT_COLUMNS = [
    "model", "rank", "dataset", "utility_MSE", "utility_val_MSE", "utility_decoder_params", "fit_time", "transform_time",
    "z_train_acc", "z_test_acc", "z_train_std", "z_test_std",
    "y_train_acc", "y_test_acc", "y_train_std", "y_test_std",
    "dp_mean", "dp_std", "tpr_rms_mean", "tpr_rms_std", "tpr_corr_mean", "tpr_corr_std",
]
FAIRNESS_KEYS = [
    "y_train_acc", "y_test_acc", "y_train_std", "y_test_std",
    "dp_mean", "dp_std", "tpr_rms_mean", "tpr_rms_std", "tpr_corr_mean", "tpr_corr_std",
]

OUTPUT_SUFFIX = "results" 


def set_seed(seed):
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_batch_size(dataset):
    return 8192 if dataset == "biasbios" else 1024


def default_config(dataset, eraser_name):
    return {
        "dataset": DATA_SOURCES[dataset],
        "erasure_model": {"name": eraser_name},
        "erasure_model_init_params": {},
        "seed": DEFAULT_SEED,
    }


def build_configs(dataset, models):
    """Load one config per model, expanding rank-based models into one config per swept value."""
    configs = []
    for model in models:
        if model in CONFIGLESS_MODELS:
            configs.append(default_config(dataset, CONFIGLESS_MODELS[model]))
            continue
        config = load_config(config_path=f"configs/{dataset}_{model}.yml")
        sweep = RANK_SWEEPS.get(model)
        if sweep is None:
            configs.append(config)
            continue
        for value in sweep["values"][dataset]:
            cfg = copy.deepcopy(config)
            cfg["erasure_model_init_params"][sweep["param"]] = value
            configs.append(cfg)
    return configs


def get_rank(config):
    sweep = RANK_SWEEPS.get(config["erasure_model"]["name"])
    return None if sweep is None else config["erasure_model_init_params"][sweep["param"]]


def build_erasure_model(config, x, z):
    model_name = config["erasure_model"]["name"]
    model_cls = getattr(erasers, model_name)
    init_params = config["erasure_model_init_params"]
    if model_name == "nonLEOPARD":
        return model_cls(**init_params, X_init=x, Z_init=z)
    return model_cls(**init_params)


def fit_and_transform(erasure_model, x, z, x_val, x_test):
    start = time.time()
    erasure_model.fit(x, z)
    fit_time = time.time() - start

    start = time.time()
    x_ = erasure_model.transform(x)
    transform_time = time.time() - start

    x_val_ = None if x_val is None else erasure_model.transform(x_val)
    x_test_ = erasure_model.transform(x_test)
    return x_, x_val_, x_test_, {"fit_time": fit_time, "transform_time": transform_time}


def print_header(title):
    print(f"\n{'Evaluation':<{PRINT_WIDTH}}: {title}")


def print_result(text):
    print(f"{'erased':<{PRINT_WIDTH}}: {text}")


def print_accuracies(train_acc, test_acc, train_std, test_std):
    print_result(f"train: {train_acc*100:.2f} ({train_std*100:.2f}), test: {test_acc*100:.2f} ({test_std*100:.2f})")


def evaluate_utility(x, x_, x_val, x_val_, x_test, x_test_, batch_size):
    """Decoder fitted on train, hyperparameters selected on validation, MSE reported on test."""
    u_mse, details = utility_MSE(
        x, x_, x_val, x_val_, x_test, x_test_, batch_size=batch_size, max_iter=200, return_details=True,
    )
    print_header("Utility MSE ↓ (held-out)")
    print_result(f"test: {u_mse:.6f}, val: {details['val_MSE']:.6f}, decoder: {details['best_params']}")
    return {
        "utility_MSE": u_mse,
        "utility_val_MSE": details["val_MSE"],
        "utility_decoder_params": str(details["best_params"]),
    }


def evaluate_concept_probing(x_, z, x_test_, z_test, seed, batch_size):
    print_header("Probing accuracy  ↓ (nonlinear probe)")
    train_acc, test_acc, train_std, test_std = nonlinear_probing(
        x_, z, x_test_, z_test, nprobing=N_PROBING, random_state=seed, batch_size=batch_size, max_iter=100,
        accelerate=ACCELERATE,
    )
    print_accuracies(train_acc, test_acc, train_std, test_std)
    return {"z_train_acc": train_acc, "z_test_acc": test_acc, "z_train_std": train_std, "z_test_std": test_std}


def evaluate_downstream_and_fairness(x_, y, x_test_, y_test, z_test, seed, batch_size):
    if y.size == 0:
        return dict.fromkeys(FAIRNESS_KEYS)

    print_header("Probing accuracy for predicting y ↓ (nonlinear probe)")
    (train_acc, test_acc, train_std, test_std), clfs = train_clfs(
        x_, y, x_test_, y_test, ntrain=N_PROBING, max_iter=100, ignore_warnings=True,
        return_clfs=True, random_state=seed, batch_size=batch_size, accelerate=ACCELERATE,
    )
    print_accuracies(train_acc, test_acc, train_std, test_std)

    print_header("Demographic Parity ↓")
    dp_mean, dp_std = multiclass_demographic_parity(x_test_, y_test, z_test, clfs)
    print_result(f"{dp_mean:.4f} ({dp_std:.4f})")

    print_header("TPR-Gap RMS ↓")
    rms_mean, rms_std = multiclass_TPR_RMS(x_test_, y_test, z_test, clfs)
    print_result(f"{rms_mean:.4f} ({rms_std:.4f})")

    print_header("TPR-Gap correlation coefficient ↓")
    corr_mean, corr_std = TPR_corr_coef(x_test_, y_test, z_test, 0, 1, clfs)
    print_result(f"{corr_mean:.4f} ({corr_std:.4f})")

    return dict(zip(FAIRNESS_KEYS, [
        train_acc, test_acc, train_std, test_std,
        dp_mean, dp_std, rms_mean, rms_std, corr_mean, corr_std,
    ]))


def evaluate_config(config, dataset, data, seed):
    x, z, y, x_val, x_test, z_test, y_test = data
    batch_size = get_batch_size(dataset)
    print(config)

    result = {"model": config["erasure_model"]["name"], "rank": get_rank(config), "dataset": dataset}

    erasure_model = build_erasure_model(config, x, z)
    x_, x_val_, x_test_, timings = fit_and_transform(erasure_model, x, z, x_val, x_test)
    result.update(timings)

    set_seed(seed)
    result.update(evaluate_utility(x, x_, x_val, x_val_, x_test, x_test_, batch_size)) 
    result.update(evaluate_concept_probing(x_, z, x_test_, z_test, seed, batch_size))
    result.update(evaluate_downstream_and_fairness(x_, y, x_test_, y_test, z_test, seed, batch_size)) 
    return result


def run_dataset(dataset, models=MODELS):
    configs = build_configs(dataset, models)
    # All configs of a dataset share the same seed and data source
    # seed = configs[-1].get("seed")
    seed = 42
    set_seed(seed)
    for c in configs:
        c["seed"] = seed


    x, z, y, x_val, z_val, _, x_test, z_test, y_test, _, _ = load_data(configs[-1]["dataset"])
    data = (x, z, y, x_val, x_test, z_test, y_test)
    print(f"Majority class z (target): {np.bincount(z).argmax()} (proportion: {np.bincount(z).max() / len(z):.4f})")
    if y.any():
        print(f"Majority class y (downstream): {np.bincount(y).argmax()} (proportion: {np.bincount(y).max() / len(y):.4f})")

    output_path = f"./outputs/{dataset}_{OUTPUT_SUFFIX}.csv"
    results = []
    for config in configs:
        results.append(evaluate_config(config, dataset, data, seed))
        # Save after each config so partial results survive an interruption
        pd.DataFrame(results, columns=RESULT_COLUMNS).to_csv(output_path, index=False)
    return pd.DataFrame(results, columns=RESULT_COLUMNS)


def main():
    for dataset in DATASETS:
        print(f"\n{'=' * 70}\nDataset: {dataset}\n{'=' * 70}")
        run_dataset(dataset)


if __name__ == "__main__":
    main()
