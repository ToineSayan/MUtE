from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier
from eval.mlpclassifier import TorchMLPClassifier
from statistics import mean, stdev
import os
import warnings
from random import shuffle
import numpy as np
import math
from collections import Counter
from joblib import Parallel, delayed, parallel_config
from scipy.stats import entropy


def _fit_and_score(clf, x, y, x_test, y_test, ignore_warnings):
    with warnings.catch_warnings(action="ignore" if ignore_warnings else "all"):
        clf.fit(x, y)
    return clf, clf.score(x, y), clf.score(x_test, y_test)


def fit_probes(make_clf, seeds, x, y, x_test, y_test, ignore_warnings=True, n_jobs=None):
    """Fit one probe per seed and return (clfs, train_scores, test_scores).

    Probes are fitted in parallel worker processes (joblib/loky), each limited to
    `cpu_count // n_jobs` BLAS threads to avoid oversubscription. `n_jobs=None` uses one
    worker per probe (capped at the CPU count); `n_jobs=1` fits sequentially in-process.
    Each probe is seeded independently, so results match a sequential run with the same number of
    BLAS threads (a different thread count only changes floating-point summation order).
    """
    seeds = list(seeds)
    n_cpus = os.cpu_count() or 1
    n_jobs = min(len(seeds), n_cpus) if n_jobs is None else min(n_jobs, len(seeds))
    if n_jobs <= 1:
        results = [_fit_and_score(make_clf(seed), x, y, x_test, y_test, ignore_warnings) for seed in seeds]
    else:
        with parallel_config(backend="loky", inner_max_num_threads=max(1, n_cpus // n_jobs)):
            results = Parallel(n_jobs=n_jobs)(
                delayed(_fit_and_score)(make_clf(seed), x, y, x_test, y_test, ignore_warnings) for seed in seeds
            )
    clfs, scores_train, scores_test = map(list, zip(*results))
    return clfs, scores_train, scores_test


def summarize_scores(scores_train, scores_test):
    if len(scores_train) > 1:
        return mean(scores_train), mean(scores_test), stdev(scores_train), stdev(scores_test)
    return scores_train[0], scores_test[0], 0.0, 0.0


def linear_probing(x, y, x_test, y_test, nprobing=1, max_iter=20, ignore_warnings=True, random_state=None):
    scores_train, scores_test = [], []
    for i in range(nprobing):
        seed = random_state + i if random_state is not None else None
        with warnings.catch_warnings(action="ignore" if ignore_warnings else "all"):
            clf = SGDClassifier(max_iter=max_iter, early_stopping=True, random_state=seed).fit(x, y)
        scores_train.append(clf.score(x, y))
        scores_test.append(clf.score(x_test, y_test))
    return (mean(scores_train), mean(scores_test), stdev(scores_train), stdev(scores_test)) if nprobing > 1 else (scores_train[0], scores_test[0], 0.0, 0.0)

def nonlinear_probing(x, y, x_test, y_test, nprobing=1, max_iter=20, ignore_warnings=True, random_state=None, batch_size=256, accelerate=False, n_jobs=None):
    """MLP probes of y from x. On CPU, the `nprobing` probes are fitted in parallel (see `fit_probes`);
    with `accelerate=True` they run sequentially on the GPU, which they share."""
    def make_clf(seed):
        clf_cls = TorchMLPClassifier if accelerate else MLPClassifier
        return clf_cls(max_iter=max_iter, early_stopping=True, random_state=seed, batch_size=batch_size)

    seeds = [random_state + i if random_state is not None else None for i in range(nprobing)]
    _, scores_train, scores_test = fit_probes(
        make_clf, seeds, x, y, x_test, y_test, ignore_warnings=ignore_warnings, n_jobs=1 if accelerate else n_jobs,
    )
    return summarize_scores(scores_train, scores_test)


def mdl(x, y, max_iter=1000, ignore_warnings=True):
    if len(x) < 1001:
        raise ValueError("MDL evaluation requires at least 1000 samples.")
    nsamples = len(x)
    indices = np.random.permutation(nsamples)
    ratios = [0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.125, 0.25, 0.5, 1]
    block_indices = [indices[:int(r * nsamples)] for r in ratios]
    nlabels = len(np.unique(y))
    # compute the number of bits required for the first transmission
    score = len(block_indices[0]) * math.log(nlabels, 2)

    for i, indices in enumerate(block_indices[:-1]):
        x_train, y_train = x[indices], y[indices]
        
        with warnings.catch_warnings(action="ignore" if ignore_warnings else "always"):
            clf = MLPClassifier(max_iter=max_iter)
            clf.fit(x_train, y_train)

        next_indices = block_indices[i + 1]
        x_test, y_test = x[next_indices], y[next_indices]

        y_pred = clf.predict_proba(x_test)

        for y_gold, y_pred in zip(y_test, y_pred):
            try:
                score -= math.log(y_pred[y_gold], 2)
            except:
                pass
    return (score / 1024)  # output the MDL in Kbits
        


def privacy(x, y, max_iter=500, random_state=0):
    vals = np.array(list(Counter(y).values()))
    p_y = vals/sum(vals)
    hy = entropy(p_y, base=2) # entropy of Z

    # def get_mi(samples, A, HA):
    # clf = MLPClassifier(random_state=random_state, max_iter=max_iter, hidden_layer_sizes=hidden_layer_sizes)
    clf = MLPClassifier(random_state=random_state, max_iter=max_iter)
    # clf = MLPClassifier(random_state=0, max_iter=max_iter, hidden_layer_sizes=(5,))
    clf.fit(x, y)
    print("Privacy score:", clf.score(x, y))
    
    hyx = np.mean([entropy(y_pred, base=2) for y_pred in clf.predict_proba(x)])
    Izx = hy - hyx
    return max(Izx, 0)


