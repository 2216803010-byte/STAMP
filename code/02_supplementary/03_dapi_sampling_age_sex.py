"""DAPI-complete comparison, cell sampling analysis, and age/sex sensitivity."""
from importlib import import_module
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from _context import OUT_STATS as OUT, RUN, SEED, input_path, load_cohort
from _context import (
    paired_bootstrap,
    outer_folds,
    load_cells, label_map,
    FEATURES, K17_FEATURES,
    metrics,
    summarize_fold,
    fit_patient_model,
)
from _stats import estimates

read_inputs = import_module("05_clinical_comparison").read_inputs


def dapi():
    cells = load_cells("development")
    labels = label_map(cells)
    selected = load_cohort("development")
    source_map = input_path("patient_source")
    archived_source = pd.read_csv(source_map).drop_duplicates("patient_id").set_index("patient_id").source
    assert set(selected.index) <= set(archived_source.index)
    predictors = {"Full 20":FEATURES, "K17-only 12":K17_FEATURES}
    cohort = selected[selected.dapi_available_cells.eq(selected.n_cells)]
    subset = cells[cells.pid.isin(cohort.index)]
    pts = subset.drop_duplicates("pid")
    ids = pts.pid.to_numpy()
    y = np.asarray([labels[p] for p in ids])
    strata = pd.factorize(pts.pid.map(archived_source).astype(str) + "__" + pts.label.astype(str))[0]
    expected = (199,100,3956)
    assert (len(ids),y.sum(),len(subset))==expected
    records = []
    for k,(tr,va) in enumerate(outer_folds(ids,strata,SEED)):
        train_ids, valid_ids = ids[tr].tolist(),ids[va].tolist()
        train,valid = subset[subset.pid.isin(train_ids)],subset[subset.pid.isin(valid_ids)]
        entry = pd.DataFrame({"pid":valid_ids,"label":y[va],"repeat":k//5})
        for name, features in predictors.items():
            a,b,*_ = summarize_fold(train,valid,labels,train_ids,valid_ids,features,SEED+1000+k)
            m = fit_patient_model(a,labels,seed=SEED)
            entry[name] = m.predict_proba(b)[:,1]
        records.append(entry)
    folds = pd.concat(records)
    consensus = folds.groupby(["pid","label"],as_index=False)[list(predictors)].mean()
    rows = [dict(model=name, level='consensus', repeat=-1, **metrics(consensus.label,consensus[name]))
            for name in predictors]
    perf = pd.DataFrame(rows).drop(columns=['mean_predicted', 'observed_rate'])
    folds.to_csv(OUT / "dapi_folds.csv",index=False)
    consensus.to_csv(OUT / "dapi_consensus.csv",index=False)
    perf.to_csv(OUT / "dapi_complete_performance.csv",index=False)
    diff = paired_bootstrap(consensus.label,{name:consensus[name] for name in predictors},
                            [("Full 20","K17-only 12")],n_boot=5000,seed=SEED)
    diff.to_csv(OUT / "dapi_within_complete_paired.csv",index=False)


def age_sex():
    cohort = read_inputs()
    dev,ev = [cohort[cohort.role.eq(role)].sort_index().copy() for role in ("development","evaluation")]
    labels = dev.label.to_numpy()
    midpoint = dev.age.median()
    for frame in [dev,ev]:
        frame["age_x"] = frame.age.fillna(midpoint)-midpoint
        frame["male"] = frame.sex.eq("男").astype(float)
        frame["logit"] = logit(frame.probability.clip(1e-6,1-1e-6))
    specs = [("A: age + sex",["age_x","male"]),("B: STAMP only",["logit"]),("C: STAMP + age + sex",["logit","age_x","male"])]
    perf, coef = [], []
    for name, cols in specs:
        m = LogisticRegression(penalty=None,max_iter=5000,tol=1e-10).fit(dev[cols],labels)
        d,e = [estimates(f.label,m.predict_proba(f[cols])[:,1]) for f in [dev,ev]]
        perf.append(dict(model=name,dev_AUC=d[0],hold_AUC=e[0]))
        for term,c in zip(cols,m.coef_[0]):
            coef.append(dict(model=name,term=term,coef=c))

    pd.DataFrame(perf).to_csv(OUT/"age_sex.csv",index=False)
    pd.DataFrame(coef).to_csv(OUT/"age_sex_coef.csv",index=False)


def cell_sampling():
    directory = input_path("sampling_data")
    features = ["Beta0_AUC_Density","Beta1_AUC_Density","H0_MaxP","H1_MaxP","K17_Polarization",
                "K17_DepthEnrichment","HighK17_Continuity","HighK17_ContinuityChange",
                "LargestEnclosedRegion_MaxFraction","SecondaryMesh_AreaFraction_AUC"]
    cells = pd.read_csv(directory/"cell_features_multicell.csv",usecols=["PatientID",*features])
    groups = [g[features].to_numpy() for _,g in cells.groupby("PatientID") if len(g)>=10]
    assert len(groups)==30
    anchor = pd.read_csv(directory/"subsampling_stability.csv")
    anchor = anchor[anchor.N_Cells.isin([3,5,8])][["N_Cells","Feature","Summary","MedianSpearman"]]
    functions = {"median": lambda x: np.median(x,axis=-1),
                 "iqr": lambda x: np.diff(np.percentile(x,[25,75],axis=-1),axis=0)[0],
                 "q90": lambda x: np.percentile(x,90,axis=-1)}
    rows = []
    for n in (1,2,4,6,7,9,10):
        rng = np.random.default_rng(20261008+n)
        for index,name in enumerate(features):
            for method,aggregate in functions.items():
                if n==1 and method=="iqr":
                    rows.append((n,name,method,np.nan))
                    continue
                values = [g[:,index] for g in groups]
                target = np.asarray([aggregate(g) for g in values])
                # Preserve the source RNG order: one independent draw per patient in each replicate.
                sampled = [[rng.choice(len(g),n,replace=False) for g in values] for _ in range(200)]
                draws = np.array([aggregate(g[np.asarray(indices)]) for g,indices in zip(values,zip(*sampled))]).T
                rho = [spearmanr(target,sample).statistic for sample in draws]
                rows.append((n,name,method,float(np.nanmedian(rho))))
    details = pd.concat([anchor,pd.DataFrame(rows,columns=anchor.columns)],ignore_index=True)
    result = details.groupby(["N_Cells","Summary"]).MedianSpearman.agg(MedianAcrossFeatures="median",N_Features="count").reset_index()
    reference = pd.read_csv(input_path("final_revision_data")/"cell_sampling.csv")
    pd.testing.assert_frame_equal(result,reference,atol=1e-12,rtol=0)
    result.to_csv(OUT/"cell_sampling.csv",index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    dapi()
    age_sex()
    cell_sampling()
    print(OUT)
