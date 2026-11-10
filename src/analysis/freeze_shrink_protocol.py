"""Fix population blending, empty-history and minority-category diagnostic settings."""

from shrink_common import *

O.mkdir(exist_ok=True)
(O / "temp").mkdir(exist_ok=True)
assert not (O / "protocol.json").exists(), "Protocol exists: do not silently reselect or tune"
p = dict(
    primary="nDCG10",
    secondary="AUC",
    additional=["MRR", "nDCG5", "rank_changes"],
    kappa_grid=[0, 0.5, 1, 2, 5, 10],
    variants=["raw", "normalized"],
    baseline_zero=(
        "kappa=0 is EXACT original scores for all histories, including empty history "
        "zero score; no0/0. Empty-only fallback separate."
    ),
    normalization=(
        "Within each complete impression, float64 zscore with population std(ddof0); "
        "exactly zero std -> all zero. No labels used. kappa0 uses original scores "
        "rather than zscore."
    ),
    histories="Count nonPAD clicks, retain duplicates, cap50 as existing input",
    reference_pool=(
        "EXACT existing M500 equal-weight training-user pool from signal_attribution "
        "protocol; no resampling"
    ),
    reference_M=500,
    history_groups=["H=0", "H=1-5", "H=6-10", "H=11-20", "H=21-49", "H=50"],
    selection=dict(
        objective="Highest overall internal-validation impression-macro nDCG10",
        per_variant="Choose kappa on entire fixed grid; exact ties choose smaller kappa.",
        overall=(
            "Compare original, empty-only fallback, and per-variant winners. Exact score "
            "ties prefer original then fallback then raw then normalized. Selection by "
            "point estimates only, before bootstrap/minority analysis. Freeze once; no "
            "finer grid or subsequent tuning."
        ),
        recommendation=(
            "Report point winner and incremental effect vs empty-only fallback, including"
            " long-history harms; do not replace selection after CIs."
        ),
    ),
    bootstrap=dict(
        unit="user cluster, paired",
        replicates=1500,
        seed=7402026,
        qualification=(
            "Same internal data used for selection and evaluation: exploratory, "
            "conditional CIs, not selection-adjusted/confirmatory; no multiple comparison"
            " correction."
        ),
    ),
    popularity=dict(
        source=(
            "Training-period candidate click counts only, aggregate all training events "
            "before earliest validation impression"
        ),
        observed="News exposed in training candidate logs; known zero = exposed but no logged clicks",
        missing=(
            "News absent from training candidate exposure logs; missing flag saved "
            "separately, numerical ranking fallback0 (ties observed zero). Not evidence "
            "of observed zero popularity."
        ),
        score="log1p(training click count), not smoothed CTR; no popularity hyperparameter tuning",
        empty_comparison=(
            "Report official argsort metrics and expected uniformly-random tie-break "
            "metrics for popularity."
        ),
    ),
    random_empty=dict(
        primary=(
            "Exact expected metrics under uniformly random ranking, conditional on each "
            "original impression labels and candidate count."
        ),
        seeded_supplement=7412026,
    ),
    minority=dict(
        primary=(
            "Clicked candidate whose category occurs zero or one time in nonempty "
            "available history"
        ),
        exclude_empty_primary=True,
        strata=["count0", "count1", "count>=2 reference group"],
        impression_metric=(
            "Original full-label MIND nDCG10 on impressions containing at least one "
            "minority click; do not relabel other clicks negative."
        ),
        candidate_metrics=[
            "reciprocal rank",
            "Hit10",
            "rank; negative rank difference is improvement",
        ],
        comparison="Full trained MINER vs cached preexisting shared-content-attention intervention",
        uncertainty=(
            "Paired user-cluster bootstrap; contrast minority vs majority RR using common"
            " user resampling."
        ),
        not_used_to_select_shrinkage=True,
    ),
    execution=dict(
        no_training=True,
        no_architecture_change=True,
        no_official_dev=True,
        no_deployment=True,
        do_not_modify_old_reports=True,
    ),
    scales=(
        "Record raw score means/stds/quantiles and within-impression std for s,f and "
        "their ratio; report effective standardized blending n*sd_s vs kappa*sd_f."
    ),
    created_before_new_results=True,
)
p["input_fingerprints"] = {
    str(f): sha(f)
    for f in [
        S / "protocol.json",
        S / "coverage_scores.npz",
        S / "coverage_shared.npz",
        R / "validation_epoch5.npz",
        R / "best.json",
    ]
}
save("protocol.json", p)
save("protocol.sha.json", dict(sha256=sha(O / "protocol.json")))
data = read(D / "full_data.json")
old = read(S / "protocol.json")
ev = data["events"]["validation"]
train = data["events"]["train"]
ref = [train[i] for i in old["reference_train_event_indices"]]
assert len(ref) == 500 and len(set(old["reference_users"])) == 500
maxref = max(e["time"] for e in ref)
mintime = min(e["time"] for e in ev)
maxtrain = max(e["time"] for e in train)
assert maxref < mintime and maxtrain < mintime
save(
    "temporal_and_reference_check.json",
    dict(
        reference_train_indices=old["reference_train_event_indices"],
        reference_users=old["reference_users"],
        references=500,
        max_reference_event_time=maxref,
        max_training_event_time=maxtrain,
        earliest_validation_event_time=mintime,
        all_references_precede_all_validation=True,
        all_popularity_events_precede_all_validation=True,
        individual_history_times=(
            "Histories supplied as preceding clicks by prepared MIND behavior records; "
            "individual click timestamps not separately available. No future histories "
            "constructed."
        ),
        reference_weighting=old["reference_design"],
    ),
)
print("FROZEN", p["kappa_grid"], maxref, "<", mintime, flush=True)
