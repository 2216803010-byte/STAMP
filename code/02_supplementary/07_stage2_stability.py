"""Summarize Stage 2 coefficient signs and repeated development OOF predictions."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _context import RIDGE, RUN, PATIENT_SUMMARIES, SETTINGS, write_json


def summarize(ridge, output):
    model = json.loads((ridge / 'model_parameters.json').read_text(encoding='utf-8'))['stage2']
    if model['names'] != PATIENT_SUMMARIES:
        raise ValueError('Unexpected Stage 2 summary order')
    repeats = list(range(SETTINGS['n_outer_repeats']))
    folds = set(range(SETTINGS['n_outer_folds']))
    expected_folds = {(r, f) for r in repeats for f in folds}
    coefficients = pd.read_csv(ridge / 'outer_stage2_coefficients.csv').set_index(['repeat', 'fold'], verify_integrity=True)
    if set(coefficients.index) != expected_folds or list(coefficients) != PATIENT_SUMMARIES:
        raise ValueError('The outer Stage 2 coefficient table is incomplete')
    matrix = coefficients.to_numpy(float)
    final = np.asarray(model['coefficients'], dtype=float)
    if not np.isfinite(matrix).all() or not np.isfinite(final).all():
        raise ValueError('Non-finite coefficient in a Stage 2 fit')
    agreements = (np.sign(matrix) == np.sign(final)).sum(axis=0)

    by_fold = pd.read_csv(ridge / 'ridge_by_fold.csv')
    if set(zip(by_fold.repeat, by_fold.fold, strict=True)) != expected_folds or by_fold.groupby('pid').label.nunique().max() != 1:
        raise ValueError('Unexpected outer-fold predictions')
    probabilities = by_fold.pivot(index='pid', columns='repeat', values='full')
    if list(probabilities) != repeats or probabilities.shape[0] != model_patient_count(ridge):
        raise ValueError('Unexpected repeated OOF patient coverage')
    if not probabilities.apply(lambda s: s.between(0, 1)).all().all():
        raise ValueError('Every patient must have one finite probability per repeat')
    ranks = probabilities.corr(method='spearman')
    pairwise = pd.DataFrame([dict(repeat_1=a + 1, repeat_2=b + 1, spearman=ranks.loc[a, b]) for a, b in combinations(repeats, 2)])
    within_patient = probabilities.std(axis=1, ddof=1)
    q1, median, q3 = within_patient.quantile([.25, .5, .75])
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'summary': PATIENT_SUMMARIES, 'final_coefficient': final,
                  'sign_agreement': agreements, 'outer_fits': len(coefficients)}).to_csv(output / 'stage2_sign_agreement.csv', index=False)
    pairwise.to_csv(output / 'repeat_spearman.csv', index=False)
    result = dict(patients=len(probabilities), repeats=len(repeats), outer_fits=len(coefficients),
                  spearman_min=float(pairwise.spearman.min()), spearman_max=float(pairwise.spearman.max()),
                  within_patient_probability_sd_median=float(median),
                  within_patient_probability_sd_q1=float(q1), within_patient_probability_sd_q3=float(q3))
    write_json(output / 'stage2_stability.json', result)
    print(json.dumps(result, indent=2))


def model_patient_count(ridge):
    return len(pd.read_csv(ridge / 'ridge_development.csv', usecols=['pid']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ridge-dir', type=Path, default=RIDGE)
    parser.add_argument('--output', type=Path, default=RUN / 'stage2_stability')
    args = parser.parse_args()
    summarize(args.ridge_dir, args.output)
