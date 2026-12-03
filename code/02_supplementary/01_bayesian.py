"""Run the archived 3x5 Bayesian specification on the verified 301/75 cohort."""
import argparse
import os
from io import BytesIO
from zipfile import ZipFile

from _context import RIDGE, RUN, SEED, load_cohort, input_path, write_json
from _context import (
    outer_folds,
    extraction_metadata, features_path, load_cells, label_map,
    checksum,
)

CACHE = RUN / "bayes_cache"
CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("PYTENSOR_FLAGS", f"base_compiledir={CACHE / 'pytensor'},cxx=")
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "mpl"))
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import platformdirs

user_cache_dir = platformdirs.user_cache_dir
platformdirs.user_cache_dir = lambda appname=None, *a, **k: (
    str(CACHE / "arviz") if appname == "arviz" else user_cache_dir(appname, *a, **k)
)
import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from _bayes_methods import CELL_FEATURES, PATIENT_FEATURES, fit_cell_model, patient_table
from _stats import bootstrap_indices, bootstrap_scores, estimates


def read_draw(path, archive=None):
    source = path if archive is None else BytesIO(archive.read("Reproducibility/results/bayes_301_75/" + path.name))
    return np.load(source, allow_pickle=False)


def full_draws(x,y,seed,n):
    with pm.Model():
        alpha=pm.Normal("alpha",0.0,2.5)
        beta=pm.Normal("beta",0.0,1.0,shape=x.shape[1])
        log_odds=alpha+pm.math.dot(x,beta)
        if n==2000:
            p=pm.Deterministic("p_development",pm.math.sigmoid(log_odds))
            pm.Bernoulli("observed",p=p,observed=y)
        else:
            pm.Bernoulli("observed",logit_p=log_odds,observed=y)
        idata=pm.sample(draws=n,tune=n,chains=4,cores=4,nuts_sampler="numpyro",
                        target_accept=.95,random_seed=seed,progressbar=False)
    rh=az.rhat(idata,var_names=["alpha","beta"])
    eb=az.ess(idata,var_names=["alpha","beta"],method="bulk")
    et=az.ess(idata,var_names=["alpha","beta"],method="tail")
    return idata.posterior.alpha.values,idata.posterior.beta.values,dict(
        rhat=max(float(rh.alpha),float(rh.beta.max())),
        bulk=min(float(eb.alpha),float(eb.beta.min())),
        tail=min(float(et.alpha),float(et.beta.min())),
        divergent=int(idata.sample_stats.diverging.sum()),
    )


def draw(x, y, v, seed, n, destination, pids, matched_ridge):
    version = "pymc_numpyro_final" if n == 2000 else "pymc_numpyro_outer"
    if destination.exists():
        with np.load(destination) as saved:
            assert np.array_equal(saved["pids"], pids)
            matched=("sampler" in saved and str(saved["sampler"])==version)
        if matched or version=="pymc_numpyro_outer":
            return
    a, b, diagnostics = full_draws(x, y, seed, n)
    probs = expit(a.reshape(-1, 1) + b.reshape(-1, x.shape[1]) @ v.T)
    temporary = destination.with_suffix(".partial")
    with temporary.open("wb") as file:
        np.savez_compressed(
            file, pids=pids, probs=probs, alpha=a, beta=b, n_train=len(y),
            matched_ridge=matched_ridge, sampler=version, **diagnostics,
        )
    temporary.replace(destination)
    print(f"Saved {destination.name}", flush=True)


def generate(train, valid, labels, seed, n, prefix, ridge_seed, out):
    y = np.asarray([labels[p] for p in train.index])
    scaler = StandardScaler().fit(train[PATIENT_FEATURES])
    x, v = scaler.transform(train[PATIENT_FEATURES]), scaler.transform(valid[PATIENT_FEATURES])
    from _bayes_methods import new_ridge_patient_model
    ridge = new_ridge_patient_model(ridge_seed).fit(train[PATIENT_FEATURES], y)
    comparison = ridge.predict_proba(valid[PATIENT_FEATURES])[:, 1]
    draw(x, y, v, seed, n, out / f"{prefix}_full.npz", valid.index.to_numpy(dtype=str), comparison)


def make_tables(cohorts, out, archive=None):
    diagnostics = []
    for role, prefixes, count in [("development", [f"fold{i:02}" for i in range(15)], 3),
                                  ("evaluation", ["final"], 1)]:
        values = {}
        for prefix in prefixes:
            with read_draw(out / f"{prefix}_full.npz", archive) as fit:
                diagnostics.append(dict(role=role, fold=prefix, model='full',
                    n_train=int(fit["n_train"]), n_valid=len(fit["pids"]),
                    rhat=float(fit["rhat"]), bulk=float(fit["bulk"]), tail=float(fit["tail"]),
                    divergent=int(fit["divergent"])))
                for i, pid in enumerate(fit["pids"]):
                    values.setdefault(pid, []).append((fit["probs"][:, i], fit["matched_ridge"][i]))
        assert set(values) == set(cohorts[role].index)
        assert all(len(draws) == count for draws in values.values())
        rows = []
        for pid, samples in sorted(values.items()):
            p = np.concatenate([a for a, _ in samples])
            lo, hi = np.percentile(p, [2.5, 97.5])
            rows.append(dict(pid=pid, label=int(cohorts[role].loc[pid,"label"]), model='full', probability=p.mean(),
                             lo=lo, hi=hi, width=hi-lo,
                             matched_ridge=np.mean([r for _, r in samples])))
        pd.DataFrame(rows).to_csv(out / f"bayes_{role}.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out / "diagnostics.csv", index=False)
    with read_draw(out / "final_full.npz", archive) as fit:
        b = np.column_stack([fit["alpha"].ravel(), fit["beta"].reshape(-1, 10)])
    lo, hi = np.quantile(b, [0.025, 0.975], axis=0)
    pd.DataFrame(dict(variable=["intercept", *PATIENT_FEATURES], mean=b.mean(axis=0),
        sd=b.std(axis=0, ddof=1), median=np.median(b, axis=0), lo=lo, hi=hi)
    ).to_csv(out / "coefficients.csv", index=False)


def report_performance(out):
    performance,concordance = [],[]
    for role in ("development","evaluation"):
        posterior = pd.read_csv(out/f"bayes_{role}.csv").query("model == 'full'").set_index("pid").sort_index()
        ridge = pd.read_csv(RIDGE/f"ridge_{role}.csv",index_col="pid").loc[posterior.index]
        pd.testing.assert_series_equal(posterior.label,ridge.label)
        y,p = posterior.label.to_numpy(),posterior.probability.to_numpy()
        auc,ap,brier = estimates(y,p)
        indices = bootstrap_indices(y,5000,SEED)
        samples = np.concatenate([bootstrap_scores(y,p,part)[:,0] for part in np.array_split(indices,10)])
        lo,hi = np.quantile(samples,[.025,.975])
        performance.append(dict(split=role.title(),model="bayes",n=len(y),events=int(y.sum()),auc=auc,ap=ap,brier=brier,lo=lo,hi=hi))
        comparison = posterior.matched_ridge if role=="development" else ridge.full
        row = dict(role=role.title(),pearson=pearsonr(p,comparison).statistic,
                   spearman=spearmanr(p,comparison).statistic,ridge_auc=estimates(y,comparison)[0])
        if role == "evaluation":
            correct = posterior.probability.ge(.5).eq(ridge.label)
            near = posterior.probability.sub(.5).abs().le(.1)
            row.update(correct_width=posterior.width[correct].median(),
                       incorrect_width=posterior.width[~correct].median(),n_near=int(near.sum()),
                       n_cross=int((near&posterior.lo.le(.5)&posterior.hi.ge(.5)).sum()))
        concordance.append(row)
    pd.DataFrame(performance).to_csv(out/"patient_ci.csv",index=False)
    pd.DataFrame(concordance).to_csv(out/"concordance.csv",index=False)


def refit(out, cohorts):
    cells = load_cells('development')
    labels = label_map(cells)
    ids = cohorts["development"].index.to_numpy(str)
    y = np.asarray([labels[p] for p in ids])
    assert len(ids) == 301
    thresholds = []
    for oi, (tr, va) in enumerate(outer_folds(ids, y, SEED, n_repeats=3)):
        prefix = f"fold{oi:02}"
        tr_ids, va_ids = ids[tr], ids[va]
        train_cells = cells[cells.pid.isin(tr_ids)].reset_index(drop=True)
        valid_cells = cells[cells.pid.isin(va_ids)].reset_index(drop=True)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 1000 + oi)
        scores = np.full(len(train_cells), np.nan)
        for ii, (itr, iva) in enumerate(cv.split(np.zeros(len(tr)), y[tr])):
            training = train_cells[train_cells.pid.isin(tr_ids[itr])]
            valid_mask = train_cells.pid.isin(tr_ids[iva])
            cell = fit_cell_model(training, labels, SEED + 10000 + 100 * oi + ii)
            scores[valid_mask] = cell.decision_function(train_cells.loc[valid_mask, CELL_FEATURES])
        assert np.isfinite(scores).all()
        threshold = np.percentile(scores[train_cells.label.eq(0)], 95)
        thresholds.append({"fold":prefix, "threshold":threshold})
        train = patient_table(train_cells, scores, list(tr_ids), threshold)
        cell = fit_cell_model(train_cells, labels, SEED + 20000 + oi)
        valid = patient_table(valid_cells, cell.decision_function(valid_cells[CELL_FEATURES]), list(va_ids), threshold)
        generate(train, valid, labels, SEED + 30000 + oi, 1000, prefix, SEED+oi, out)
    train = pd.read_csv(RIDGE / "final_development_summaries.csv", index_col="pid").sort_index()
    valid = pd.read_csv(RIDGE / "final_evaluation_summaries.csv", index_col="pid").sort_index()
    assert set(train.index) == set(ids) and set(valid.index) == set(cohorts["evaluation"].index)
    generate(train, valid, labels, SEED, 2000, "final", SEED, out)
    make_tables(cohorts,out)
    pd.DataFrame(thresholds).to_csv(out / "thresholds.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--from-archive", action="store_true", help="Rebuild summaries from the 16 archived full-model posterior fits")
    mode.add_argument("--refit", action="store_true", help="Run the original four-chain sampling")
    args = parser.parse_args()
    cohorts = {r:load_cohort(r) for r in ("development","evaluation")}
    if args.from_archive:
        if not extraction_metadata()["origin"].startswith(("archived", "controlled-access")):
            raise ValueError("Use a run directory prepared from the archived paper feature values")
        out = RUN / "bayes_301_75"
        out.mkdir(parents=True,exist_ok=True)
        with ZipFile(input_path("archive")) as archive:
            make_tables(cohorts,out,archive)
            (out/"thresholds.csv").write_bytes(archive.read("Reproducibility/results/bayes_301_75/thresholds.csv"))
        write_json(out/"provenance.json",{"origin":"archived posterior draws","fits":16})
    else:
        signature = checksum(features_path("development")) + checksum(features_path("evaluation"))
        out = RUN / "bayes_refit" / signature
        out.mkdir(parents=True,exist_ok=True)
        refit(out,cohorts)
        write_json(out/"provenance.json",{"origin":"new four-chain fits","fits":16})
    report_performance(out)
    print(out)


if __name__ == "__main__":
    main()
