"""Archived vectorized patient bootstrap."""
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

def estimates(y, p):
    return np.array([roc_auc_score(y, p), average_precision_score(y, p), brier_score_loss(y, p)])


def bootstrap_indices(y, count, seed):
    rng = np.random.default_rng(seed)
    n, p = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    return np.c_[rng.choice(n, (count, len(n))), rng.choice(p, (count, len(p)))]


def bootstrap_scores(y, p, indices):
    # The bootstrap statistic uses midranks for tied AUC scores and
    # threshold groups for AP. Here it is applied to the same sampled records.
    pp, yy = p[indices], y[indices]
    n1 = yy.sum(axis=1)
    auc = ((rankdata(pp, axis=1) * yy).sum(axis=1) - n1 * (n1+1)/2)/(n1*(yy.shape[1]-n1))
    order = np.argsort(-pp, axis=1, kind="stable")
    sorted_p, sorted_y = np.take_along_axis(pp, order, axis=1), np.take_along_axis(yy, order, axis=1)
    last = np.c_[sorted_p[:, :-1] != sorted_p[:, 1:], np.ones(len(pp), bool)]
    ranks = np.arange(1, pp.shape[1]+1)
    end = np.minimum.accumulate(np.where(last, ranks, pp.shape[1])[:, ::-1], axis=1)[:, ::-1]
    precision = np.take_along_axis(np.cumsum(sorted_y, axis=1), end-1, axis=1)/end
    ap = (precision * sorted_y).sum(axis=1)/n1
    return np.c_[auc, ap, ((pp-yy)**2).mean(axis=1)]
