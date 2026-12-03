"""Decision curves and Bayesian posterior-width review."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from _context import RUN, RIDGE
OUT = RUN / "decision_301_75"

def decision_curve(evaluation):
    y, p = evaluation.label.to_numpy(), evaluation.full.to_numpy()
    pt = np.arange(5,81)/100
    weight = pt/(1-pt)
    contributions = np.where(y[:,None]==1, 1, -weight)
    stamp_benefit = contributions * (p[:,None]>=pt)
    idx = np.random.default_rng(20261018).integers(0,len(y),(1000,len(y)))
    f = pd.DataFrame(dict(threshold=pt, NB_STAMP=stamp_benefit.mean(axis=0), NB_all=contributions.mean(axis=0), NB_none=0.))
    for name, values in [("NB_STAMP",stamp_benefit),("DeltaNB_vs_all",stamp_benefit-contributions),("DeltaNB_vs_none",stamp_benefit)]:
        low, high = np.quantile(values[idx].mean(axis=1), [.025,.975], axis=0)
        f[name] = values.mean(axis=0)
        f[name+"_L95"], f[name+"_U95"] = low, high
    f.to_csv(OUT / "dca.csv", index=False)


def posterior_review(bayes):
    frame = pd.read_csv(bayes / 'bayes_evaluation.csv').query("model == 'full'").sort_values('width', kind='stable')
    rows = []
    for coverage in [1.,.95,.90,.85,.80,.75,.70]:
        n = round(len(frame)*coverage)
        subset = frame.iloc[:n]
        accuracy = subset.probability.ge(.5).eq(subset.label).mean()
        rows.append(dict(role='Evaluation',n=n,coverage=n/len(frame),error=1-accuracy))
    pd.DataFrame(rows).to_csv(OUT / 'posterior_review.csv', index=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bayes-dir",type=Path,default=RUN/"bayes_301_75")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    decision_curve(pd.read_csv(RIDGE/"ridge_evaluation.csv").sort_values("pid"))
    posterior_review(args.bayes_dir)
    print(OUT)
