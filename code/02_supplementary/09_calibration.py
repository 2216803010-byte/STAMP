"""Regenerate the calibration estimates reported for Ridge and Bayesian STAMP."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from _context import RIDGE, RUN


def calibration_values(labels, probabilities):
    scores = logit(np.clip(probabilities, 1e-6, 1 - 1e-6))
    fit = LogisticRegression(penalty=None, max_iter=5000).fit(scores[:, None], labels)
    return np.array([fit.intercept_[0], fit.coef_[0, 0], labels.mean() / probabilities.mean()])


def read_predictions(path, score, expected):
    frame = pd.read_csv(path).set_index('pid', verify_integrity=True).sort_index()
    if len(frame) != expected or set(frame.label) != {0, 1} or not frame[score].between(0, 1).all():
        raise ValueError(f'Unexpected calibration inputs in {path.name}')
    return frame


def calibrate(ridge, bayes, output):
    rng = np.random.default_rng(20261018)
    rows = []
    for role, expected in [('development', 301), ('evaluation', 75)]:
        frame = read_predictions(ridge / f'ridge_{role}.csv', 'full', expected)
        labels, probabilities = frame.label.to_numpy(), frame.full.to_numpy()
        point = calibration_values(labels, probabilities)
        indices = rng.integers(0, len(labels), (1000, len(labels)))
        sampled = [calibration_values(labels[i], probabilities[i]) for i in indices
                   if 0 < labels[i].sum() < len(i)]
        lo, hi = np.quantile(sampled, [.025, .975], axis=0)
        for metric, value, lower, upper in zip(('Intercept', 'Slope', 'OE'), point, lo, hi, strict=True):
            rows.append(dict(model='Ridge', role=role.title(), n=expected, metric=metric,
                             value=value, lo=lower, hi=upper))

    for role, expected in [('development', 301), ('evaluation', 75)]:
        frame = read_predictions(bayes / f'bayes_{role}.csv', 'probability', expected)
        matched = read_predictions(ridge / f'ridge_{role}.csv', 'full', expected)
        pd.testing.assert_series_equal(frame.label, matched.label)
        slope = calibration_values(frame.label.to_numpy(), frame.probability.to_numpy())[1]
        rows.append(dict(model='Bayesian', role=role.title(), n=expected, metric='Slope',
                         value=slope, lo=None, hi=None))
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ridge-dir', type=Path, default=RIDGE)
    parser.add_argument('--bayes-dir', type=Path, default=RUN / 'bayes_301_75')
    parser.add_argument('--output', type=Path, default=RUN / 'stats_301_75/calibration.csv')
    args = parser.parse_args()
    calibrate(args.ridge_dir, args.bayes_dir, args.output)
