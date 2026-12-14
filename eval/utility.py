from sklearn.model_selection import ParameterGrid
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import NearestNeighbors
import numpy as np
from scipy.stats import spearmanr, pearsonr

DEFAULT_DECODER_GRID = {
    "hidden_layer_sizes": [(100,), (256,)],
    "alpha": [1e-5, 1e-4, 1e-3, 1e-2],
}


def _mse(x, x_pred):
    return float(((x - x_pred) ** 2).mean())


def utility_MSE(x, fx, x_val, fx_val, x_test, fx_test, param_grid=None, max_iter=500, batch_size=256,
                random_state=0, val_fraction=0.1, return_details=False):
    """Held-out reconstruction error of x from its erased representation f(x).

    A decoder (MLPRegressor) is fitted on the training pair (fx, x) for each hyperparameter setting of
    `param_grid`; the setting with the lowest MSE on the validation pair (fx_val, x_val) is selected, and its
    MSE on the test pair (fx_test, x_test) is reported.
    If no validation pair is given (x_val or fx_val is None), a `val_fraction` of the training pairs is held
    out for validation and the decoders are fitted on the remaining ones.
    """
    param_grid = DEFAULT_DECODER_GRID if param_grid is None else param_grid

    if x_val is None or fx_val is None:
        perm = np.random.default_rng(random_state).permutation(len(x))
        n_val = max(1, int(round(val_fraction * len(x))))
        val_idx, train_idx = perm[:n_val], perm[n_val:]
        x, fx, x_val, fx_val = x[train_idx], fx[train_idx], x[val_idx], fx[val_idx]

    best_val_mse, best_params, best_decoder = np.inf, None, None
    for params in ParameterGrid(param_grid):
        decoder = MLPRegressor(max_iter=max_iter, random_state=random_state, batch_size=batch_size, n_iter_no_change=20, **params)
        decoder.fit(fx, x)
        val_mse = _mse(x_val, decoder.predict(fx_val))
        if val_mse < best_val_mse:
            best_val_mse, best_params, best_decoder = val_mse, params, decoder

    test_mse = _mse(x_test, best_decoder.predict(fx_test))
    if return_details:
        return test_mse, {"val_MSE": best_val_mse, "best_params": best_params}
    return test_mse

def neighborhood_overlap(x, fx, k=0.5):
    n_neighbors = int(k * len(x))
    nbrs_x = NearestNeighbors(n_neighbors=n_neighbors).fit(x)
    nbrs_fx = NearestNeighbors(n_neighbors=n_neighbors).fit(fx)
    _, indices_x = nbrs_x.kneighbors(x)
    _, indices_fx = nbrs_fx.kneighbors(fx)
    overlap = []
    for i in range(len(x)):
        overlap.append(len(set(indices_x[i]) & set(indices_fx[i])) / n_neighbors)
    return np.clip(sum(overlap) / len(overlap), 0.0, 1.0)



def similarity_correlation(x1, x2, y_sim):
    cosine = np.sum(x1 * x2, axis=1)/(np.linalg.norm(x1, axis=1)*np.linalg.norm(x2, axis=1))
    return spearmanr(cosine, y_sim).statistic, pearsonr(cosine, y_sim).statistic