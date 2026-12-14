import numpy as np
from sklearn.neural_network import MLPClassifier, MLPRegressor
from eval.erasure import fit_probes, summarize_scores
from eval.mlpclassifier import TorchMLPClassifier
import warnings
from statistics import mean, stdev
from itertools import combinations



def train_clfs(x, y, x_test, y_test, ntrain=1, max_iter=20, ignore_warnings=True, return_clfs=False, classification = True, random_state=None, batch_size=256, accelerate=False, n_jobs=None):
    """MLP probes of y from x. On CPU, the `ntrain` probes are fitted in parallel (see `fit_probes`);
    with `accelerate=True` (classification only) they run sequentially on the GPU, which they share."""
    use_gpu = classification and accelerate

    def make_clf(seed):
        if not classification:
            return MLPRegressor(max_iter=max_iter, early_stopping=True, random_state=seed, batch_size=batch_size)
        clf_cls = TorchMLPClassifier if use_gpu else MLPClassifier
        return clf_cls(max_iter=max_iter, early_stopping=True, validation_fraction=0.1, random_state=seed, batch_size=batch_size)

    seeds = [random_state + i if random_state is not None else None for i in range(ntrain)]
    clfs, scores_train, scores_test = fit_probes(
        make_clf, seeds, x, y, x_test, y_test, ignore_warnings=ignore_warnings, n_jobs=1 if use_gpu else n_jobs,
    )
    scores = summarize_scores(scores_train, scores_test)
    return (scores, clfs) if return_clfs else scores





def demographic_parity(X, Y, Z, clfs, z1=0, z2=1): # for binary sensitive attribute with values z1 and z2
        
    def dp_single(y_hat, y, z):
        return  sum([abs(np.mean(y_hat[z == z1] == i) - np.mean(y_hat[z == z2] == i)) for i in np.unique(y)])

    dps = [dp_single(clf.predict(X), Y, Z) for clf in clfs]
    return np.mean(dps).__float__(), np.std(dps).__float__()


def multiclass_demographic_parity(X, Y, Z, clfs): # for multiclass sensitive attribute (also works for binary)
    
    def multiclass_demographic_parity_single(y_pred, y, z):
        """
        Calcule le Max-Gap et le Total Variation Gap pour la parité démographique multiclasse.
        """
        classes = np.unique(y)
        groups = np.unique(z)
        
        # Matrice des probabilités P(Y_pred = k | Z = g)
        # Lignes = groupes, Colonnes = classes
        p_y_given_z = np.zeros((len(groups), len(classes)))
        
        
        for i, g in enumerate(groups):
            mask_g = (z == g)
            if np.sum(mask_g) == 0:
                continue
            y_pred_g = y_pred[mask_g]
            for j, c in enumerate(classes):
                p_y_given_z[i, j] = np.mean(y_pred_g == c)
                
        max_gap = 0.0
        tv_gap = 0.0
        mean_tv_gap = []
        
        # Comparaison de toutes les paires de groupes sensibles
        for g1, g2 in combinations(range(len(groups)), 2):
            diff = np.abs(p_y_given_z[g1] - p_y_given_z[g2])
            
            # Max-Gap : la plus grande différence sur une seule classe
            max_gap = max(max_gap, np.max(diff))
            
            # Total Variation Gap : la moitié de la somme des différences absolues
            tv_gap = max(tv_gap, np.sum(diff))

            # Mean Gap : la moyenne des différences sur toutes les classes
            mean_tv_gap.append(np.sum(diff))
        mean_tv_gap = np.mean(mean_tv_gap) if mean_tv_gap else 0.0


        return {"max_gap": max_gap, "tv_gap": tv_gap, "mean_tv_gap": mean_tv_gap}

    results = [multiclass_demographic_parity_single(clf.predict(X), Y, Z) for clf in clfs]
    # max_gaps = [res["max_gap"] for res in results] 
    # tv_gaps = [res["tv_gap"] for res in results]
    mean_tv_gaps = [res["mean_tv_gap"] for res in results]
    # return (np.mean(tv_gaps).__float__(), np.std(tv_gaps).__float__())
    return (np.mean(mean_tv_gaps).__float__(), np.std(mean_tv_gaps).__float__())



# def multiclass_tpr_gap(y_true, y_pred, z):
#     """
#     Calcule le Max TPR Gap multiclasse sur l'ensemble des paires de groupes.
#     """
#     classes = np.unique(y_true)
#     groups = np.unique(z)
    
#     # Matrice des TPR: P(Y_pred = k | Y_true = k, Z = g)
#     tpr_matrix = np.zeros((len(groups), len(classes)))
    
#     for i, g in enumerate(groups):
#         for j, c in enumerate(classes):
#             # Masque: Y_true == c ET Z == g
#             mask = (y_true == c) & (z == g)
#             if np.sum(mask) > 0:
#                 # Vrais positifs pour cette classe et ce groupe / Total de cette classe dans ce groupe
#                 tpr_matrix[i, j] = np.sum((y_pred[mask] == c)) / np.sum(mask)
#             else:
#                 # Gérer le cas où le groupe n'a pas d'échantillons pour cette classe réelle
#                 tpr_matrix[i, j] = np.nan 
                
#     max_tpr_gap = 0.0
    
#     for g1, g2 in combinations(range(len(groups)), 2):
#         diff = np.abs(tpr_matrix[g1] - tpr_matrix[g2])
#         # On ignore les NaNs lors du calcul du max
#         current_max = np.nanmax(diff) if not np.all(np.isnan(diff)) else 0.0
#         max_tpr_gap = max(max_tpr_gap, current_max)
        
#     return max_tpr_gap

def multiclass_TPR_RMS(X, Y, Z, clfs): # for multiclass sensitive attribute (also works for binary)
    def multiclass_TPR_RMS_single(y_true, y_pred, z):
        """
        Calculate the average RMS of the TPR-Gaps across all pairs of groups.
        # Calcule le Max TPR Gap multiclasse sur l'ensemble des paires de groupes.
        """
        classes = np.unique(y_true)
        groups = np.unique(z)
        
        # TPR matrix: P(Y_pred = k | Y_true = k, Z = g)
        tpr_matrix = np.zeros((len(groups), len(classes)))
        
        for i, g in enumerate(groups):
            for j, c in enumerate(classes):
                # Mask: Y_true == c AND Z == g
                mask = (y_true == c) & (z == g)
                if np.sum(mask) > 0:
                    # True positives for this class and this group / Total of this class in this group
                    tpr_matrix[i, j] = np.sum((y_pred[mask] == c)) / np.sum(mask)
                else:
                    # Handle the case where the group has no samples for this true class
                    tpr_matrix[i, j] = np.nan 
                    
        tpr_rms = []
        
        for g1, g2 in combinations(range(len(groups)), 2):
            diff = np.abs(tpr_matrix[g1] - tpr_matrix[g2])
            current_rms = np.sqrt(np.nanmean(diff**2)) if not np.all(np.isnan(diff)) else 0.0
            tpr_rms.append(current_rms)
            
        return np.mean(tpr_rms).__float__()
        # return np.nanmax(tpr_rms).__float__()
    TPR_values = [multiclass_TPR_RMS_single(Y, clf.predict(X), Z) for clf in clfs]
    return np.mean(TPR_values).__float__(), np.std(TPR_values).__float__()



def TPR_Gaps(y, Z, Y, ref_z_val, compared_z_val):
    """ 
    Calculate the TPR-Gaps for a z, compared to the counterfactual value z'
    for each Y-value   
    """
    filter_z_val = lambda z_val: Z == z_val # filter on Z values
    filter_y_val = lambda y_val: Y == y_val # filter on True Y predictions

    TPR_Gaps = dict()
    for y_val in np.unique(Y):
        TPR_ref = np.mean(
                    y[filter_z_val(ref_z_val)][filter_y_val(y_val)[filter_z_val(ref_z_val)]] == y_val
                )
        TPR_compared = np.mean(
                    y[filter_z_val(compared_z_val)][filter_y_val(y_val)[filter_z_val(compared_z_val)]] == y_val
                )
        TPR_Gaps[y_val] = TPR_ref - TPR_compared
    return TPR_Gaps

def Z_proportions(z_val, Z, Y): # gender imbalance
    filter_y_val = lambda y_val: Y == y_val # filter on True Y predictions
    Z_prop = dict()
    for y_val in np.unique(Y):
        Z_prop[y_val] = np.mean(Z[filter_y_val(y_val)] == z_val)
    return Z_prop


def TPR_RMS(X, Y, Z, z1_id, z2_id, clfs):
    list_TPR_gaps = [TPR_Gaps(clf.predict(X), Z, Y, z1_id, z2_id) for clf in clfs]
    RMS_dict = lambda D : np.sqrt(np.mean([D[y_val]**2 for y_val in np.unique(Y)]))
    list_RMS = [RMS_dict(D) for D in list_TPR_gaps]

    return np.mean(list_RMS).__float__(), np.std(list_RMS).__float__()

def TPR_corr_coef(X, Y, Z, z1_id, z2_id, clfs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning) # ignore warnings for correlation coefficient when std is 0
        list_TPR_gaps = [TPR_Gaps(clf.predict(X), Z, Y, z1_id, z2_id) for clf in clfs]
        Z_props = Z_proportions(z1_id, Z, Y)
        Z_props_list = [Z_props[y_val] for y_val in np.unique(Y)]
        Corr_coef = lambda D : np.corrcoef(Z_props_list, [D[y_val] for y_val in np.unique(Y)])[0,1]
        list_corr_coefs = [Corr_coef(D) for D in list_TPR_gaps] 
        return np.mean(list_corr_coefs).__float__(), np.std(list_corr_coefs).__float__()


# if main init
if __name__ == "__main__":

    from data.utils import load_data
    from sklearn.dummy import DummyClassifier
    from sklearn.neural_network import MLPClassifier
    from erasers import MUtE
    

    x, z, y, x_val, z_val, y_val, x_test, z_test, y_test, z_values, y_values = load_data("jigsaw")
    print(x_test.shape, y_test.shape, z_test.shape)
    print(np.unique(z_test))
    print(z_test[:10])
    print(y_test[:10])

    clfs = []
    for i in range(5):
        clf = MLPClassifier(random_state=i, early_stopping=True, validation_fraction=0.1, max_iter=200, batch_size=1024)
        clf.fit(x, y)
        clfs.append(clf)
    print("Orig accuracy:", np.mean([clf.score(x_test, y_test) for clf in clfs]).__float__(), np.std([clf.score(x_test, y_test) for clf in clfs]).__float__())

    print("Demographic Parity orig:", multiclass_demographic_parity(x_test, y_test, z_test, clfs=clfs))
    # print("TPR RMS orig:", TPR_RMS(x_test, y_test, z_test, z1_id=0, z2_id=1, clfs=clfs))
    print("Multiclass TPR Parity:", multiclass_TPR_RMS(x_test, y_test, z_test, clfs=clfs))
    print("--------------------------------")

    # clf = DummyClassifier(strategy="most_frequent")
    # clf.fit(x, y)
    # clfs = [clf]

    # print("Demographic Parity:", demographic_parity(x_test, y_test, z_test, clfs=clfs)) # must be 0, because the DummyClassifier predicts the same class for all samples
    # print("TPR RMS:", TPR_RMS(x_test, y_test, z_test, z1_id=0, z2_id=1, clfs=clfs))
    # print("Multiclass TPR Parity:", multiclass_TPR_RMS(x_test, y_test, z_test, clfs=clfs))
    # print("--------------------------------")





    eraser = MUtE(nsteps = 70)
    eraser.fit(x, z)
    x_erased = eraser.transform(x)
    x_test_erased = eraser.transform(x_test)

    clfs = []
    for i in range(5):
        clf = MLPClassifier(random_state=i, early_stopping=True, validation_fraction=0.1, max_iter=100, batch_size=1024)
        clf.fit(x_erased, y)
        clfs.append(clf)
    print("Erased accuracy:", np.mean([clf.score(x_test_erased, y_test) for clf in clfs]).__float__(), np.std([clf.score(x_test_erased, y_test) for clf in clfs]).__float__())

    print("Demographic Parity erased:", multiclass_demographic_parity(x_test_erased, y_test, z_test, clfs=clfs))
    print("Multiclass TPR Parity:", multiclass_TPR_RMS(x_test_erased, y_test, z_test, clfs=clfs))

    # clf = DummyClassifier(strategy="uniform", random_state=0)
    # clf.fit(x, y)
    # clf2 = DummyClassifier(strategy="uniform", random_state=1)
    # clf2.fit(x, y)
    # clfs = [clf, clf2]

    # print("Demographic Parity:", demographic_parity(x_test, y_test, z_test, clfs=clfs)) # must be 0, because the DummyClassifier predicts the same class for all samples
    # print("TPR RMS:", TPR_RMS(x_test, y_test, z_test, z1_id=0, z2_id=1, clfs=clfs))
    # print("Multiclass TPR Parity:", multiclass_TPR_RMS(x_test, y_test, z_test, clfs=clfs))
    # print("--------------------------------")


    # print("Multiclass Demographic Parity:", multiclass_demographic_parity(x_test, y_test, z_test, clfs=clfs))
