"""Reconcile the fixed cohort against the clinical registry; export only aggregates."""
import json
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
from scipy.stats import beta, binomtest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

from _context import RIDGE, RUN, SETTINGS, iecv_source_rounds, manifest, input_path
from _stats import bootstrap_scores

OUT = RUN / "clinical_301_75"
CLINICAL = input_path("clinical_validation")
AUDIT = input_path("clinical_audit")
CYTOLOGY = ["NHGUC", "AUC", "SHGUC", "HGUC"]
ORDINAL = dict(zip(CYTOLOGY, range(4), strict=True))
SPECTRUM = ["Normal", "Benign_non_inflammatory", "Inflammatory_reactive", "RCC", "LGUC", "HGUC"]


def read_inputs():
    tabs = manifest()
    map_ = pd.concat([t.assign(role=role) for role, t in tabs.items()])
    map_["clinical_id"] = pd.to_numeric(map_.clinical_id, errors="raise").astype(int)
    assert map_.index.is_unique and map_.clinical_id.is_unique
    registry = pd.read_excel(input_path("clinical_book")).set_index("ID")
    joined = pd.read_csv(AUDIT / "_joined.csv").set_index("ID")
    source = pd.read_csv(input_path("iecv") / "00_source_mapping_425.csv").set_index("ID")
    for table in [registry, joined, source]:
        assert table.index.is_unique
    dev = pd.read_csv(RIDGE / "ridge_development.csv").set_index("pid")
    test = pd.read_csv(RIDGE / "ridge_evaluation.csv").set_index("pid")
    cohort = map_.copy()
    cohort["age"] = pd.to_numeric(cohort.clinical_id.map(registry["染色片子歸檔_H"]), errors="coerce")
    cohort["sex"] = cohort.clinical_id.map(registry["染色片子歸檔_G"]).str.strip()
    cohort_sources = cohort.clinical_id.map(source.source_3hospital)
    _, aliases = iecv_source_rounds(cohort_sources)
    cohort["source"] = cohort_sources.map(aliases)
    cohort["cytology"] = cohort.clinical_id.map(joined.cytology)
    cohort["group"] = cohort.clinical_id.map(joined.group)
    cohort["grade"] = cohort.clinical_id.map(joined.grade).where(cohort.label.eq(1))
    cohort["probability"] = pd.concat([dev.full, test.full])
    assert cohort.probability.notna().all()
    return cohort


def baseline(group):
    n = len(group)
    positives = group[group.label.eq(1)]
    rows = []

    def categorical(series, cats, eligible=None):
        observed = int(series.isin(cats).sum())
        eligible = len(series) if eligible is None else eligible
        rows.append(f"{observed}/{eligible}")
        for category in cats:
            count = int(series.eq(category).sum())
            rows.append(f"{count} ({100 * count / observed:.1f})")
        rows.append(str(eligible-observed))

    def continuous(series):
        q1, med, q3 = series.quantile([.25, .5, .75])
        rows.extend([f"{med:.1f} ({q1:.1f}--{q3:.1f})", f"{series.count()}/{n}", str(n-series.count())])

    continuous(group.age)
    categorical(group.sex, ["男", "女"])
    categorical(group.source, ["A", "B", "C", "Other"])
    categorical(group.label, [0, 1])
    categorical(group.cytology, CYTOLOGY)
    categorical(positives.grade, ["LGUC", "HGUC"])
    continuous(group.n_cells)
    dapi = np.where(group.dapi_available_cells.eq(group.n_cells), "all",
                    np.where(group.dapi_available_cells.eq(0), "none", "some"))
    categorical(pd.Series(dapi), ["all", "some", "none"])
    return rows


def youden_cutoff(y, scores):
    fpr, tpr, thresholds = roc_curve(y, scores)
    best = np.argmax(tpr - fpr)
    return float(thresholds[best])


def read_stamp_predictions(path, *columns):
    probability = "STAMPProbability"
    header = pd.read_csv(path, nrows=0).columns
    if probability not in header:
        candidates = [name for name in header if re.fullmatch(r"[A-Z][0-9]+Probability", name)]
        if len(candidates) != 1:
            raise ValueError(f"Expected one STAMP probability column in {path.name}")
        probability = candidates[0]
    table = pd.read_csv(path, usecols=["PatientID", "TrueLabel", probability, *columns])
    return table.rename(columns={probability: "STAMPProbability"}).set_index("PatientID", verify_integrity=True)


def paired_audit(cohort):
    fixed_predictions = read_stamp_predictions(CLINICAL / '00_source_audit/clinical_v2_patient_manifest.csv', 'Split')
    reference = read_stamp_predictions(CLINICAL / '04_combination/test75_combination_predictions.csv', 'cyt_ordinal')
    dev, test = (cohort.loc[cohort.role.eq(role)].set_index('clinical_id') for role in ('development', 'evaluation'))
    assert set(fixed_predictions.index[fixed_predictions.Split.eq('development')]) == set(dev.index)
    assert set(fixed_predictions.index[fixed_predictions.Split.eq('test75')]) == set(test.index)

    # Apply the same four-category eligibility and ordinal coding in both cohorts.
    d = dev.loc[dev.cytology.isin(CYTOLOGY)].sort_index()
    assert len(d) == 248
    archived_dev = fixed_predictions.loc[d.index]
    np.testing.assert_array_equal(d.label, archived_dev.TrueLabel)
    assert archived_dev.STAMPProbability.between(0, 1).all()
    threshold = youden_cutoff(d.label, archived_dev.STAMPProbability)

    eligible = test.loc[test.cytology.isin(CYTOLOGY)]
    assert len(eligible) == 59 and set(eligible.index) == set(reference.index)
    pairs = eligible.loc[reference.index]
    truth = pairs.label.eq(1)
    ordinal = pairs.cytology.map(ORDINAL)
    np.testing.assert_array_equal(pairs.label, reference.TrueLabel)
    np.testing.assert_array_equal(ordinal, reference.cyt_ordinal)
    np.testing.assert_allclose(pairs.probability, reference.STAMPProbability, atol=1e-9, rtol=0)
    assert (int(truth.sum()), int((~truth).sum())) == (36, 23)
    cyto = ordinal.ge(2)
    model = pairs.probability.ge(SETTINGS["clinical_threshold"])
    c1, c2 = model.eq(truth), cyto.eq(truth)
    counts = [int(m.sum()) for m in [c1 & c2, c1 & ~c2, ~c1 & c2, ~c1 & ~c2]]
    positives, negatives = int(truth.sum()), int((~truth).sum())
    reference_counts = {
        "stamp": {"true_positive": int((model & truth).sum()), "true_negative": int((~model & ~truth).sum())},
        "binary_cytology": {"true_positive": int((cyto & truth).sum()), "true_negative": int((~cyto & ~truth).sum())},
    }
    discordant = counts[1] + counts[2]
    mcnemar = binomtest(counts[1], discordant).pvalue if discordant else 1.0
    x_dev = np.column_stack([logit(archived_dev.STAMPProbability.clip(1e-9, 1-1e-9)), d.cytology.map(ORDINAL)])
    meta = LogisticRegression(penalty=None, max_iter=20000).fit(x_dev, d.label)
    x_test = np.column_stack([logit(pairs.probability.clip(1e-9, 1-1e-9)), ordinal])
    combined = meta.predict_proba(x_test)[:,1]
    analyses = {"Frozen STAMP":pairs.probability.to_numpy(),"Cytology ordinal":ordinal.to_numpy(),"Combined":combined}
    rng = np.random.RandomState(20261018)
    indices = rng.choice(len(truth),(5000,len(truth)),replace=True)
    y = truth.to_numpy(dtype=int)
    indices = indices[np.ptp(y[indices],axis=1)>0]
    rows = []
    for name,p in analyses.items():
        sample = bootstrap_scores(y,p,indices)
        alo,ahi = np.quantile(sample[:,0],[.025,.975])
        rows.append(dict(model=name,ROC_AUC=roc_auc_score(y,p),AP=average_precision_score(y,p),
                         Brier=brier_score_loss(y,p) if name!="Cytology ordinal" else np.nan,
                         auc_lo=alo,auc_hi=ahi))
    metrics = pd.DataFrame(rows).set_index("model")
    metrics.to_csv(OUT/"paired_roc.csv")
    thresholds = [n / 10 for n in range(1, 10)]
    table = []
    for cut in thresholds:
        pred = pairs.probability.ge(cut)
        tp, tn = int((pred & truth).sum()), int((~pred & ~truth).sum())
        table.append(dict(threshold=cut, sensitivity=tp / positives, specificity=tn / negatives,
                          true_positive=tp, true_negative=tn, false_negative=positives - tp, false_positive=negatives - tn))
    pd.DataFrame(table).to_csv(OUT/"threshold_sensitivity.csv",index=False)
    low = test[test.label.eq(1) & test.cytology.isin(["NHGUC","AUC"])]
    detected = int(low.probability.ge(SETTINGS["clinical_threshold"]).sum())
    lo, hi = beta.ppf([.025, .975], detected + .5, len(low) - detected + .5)
    return {"paired_development": len(d), "evaluation_paired": len(pairs), "paired_cells": int(pairs.n_cells.sum()),
            "manuscript_youden_cutoff_rounded": round(threshold, 3), "reference_threshold": SETTINGS['clinical_threshold'],
            "reference_counts": reference_counts, "mcnemar": mcnemar, "correctness": counts,
            "rescue": {"n": len(low), "detected": detected, "lo": lo, "hi": hi}}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cohort = read_inputs()
    groups = [cohort, *[cohort[cohort.role.eq(r)] for r in ["development","evaluation"]]]
    result = dict(zip(["Overall","Development","Evaluation"], map(baseline, groups)))
    labels = ["Age, median (IQR)","Age observed","Age missing"]
    for name,values in [("Sex",["Male","Female"]),("Source",["A","B","C","Other"]),("Outcome",["Negative","Positive"]),
                        ("Cytology",CYTOLOGY),("Grade",["LGUC","HGUC"])]:
        labels.extend([name+" observed",*values,name+" missing"])
    labels.extend(["Cells, median (IQR)","Cell count observed","Cell count missing",
                   "DAPI observed","All","Some","None","DAPI missing"])
    table = pd.DataFrame({"Characteristic":labels, **result})
    table.to_csv(OUT / "baseline.csv", index=False)
    audit = paired_audit(cohort)
    assert audit["paired_cells"] == 1594
    (OUT / "paired_audit.json").write_text(json.dumps(audit, indent=2))
    sp = cohort[cohort.group.isin(SPECTRUM) & ~(cohort.group.eq("HGUC") & cohort.label.eq(0))]
    groups = sp.groupby('group').probability
    spectrum = pd.DataFrame({"N": groups.size(), "median": groups.median(), "Q1": groups.quantile(.25), "Q3": groups.quantile(.75)}).loc[SPECTRUM]
    spectrum.to_csv(OUT / 'clinical_spectrum.csv', index_label='group')
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
