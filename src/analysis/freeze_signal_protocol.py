"""Fix internal-validation samples and training-period reference users for attribution."""

from signal_common import *
from collections import defaultdict
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--with-trajectory", action="store_true", help="Also select initial and epoch checkpoints for the optional cross-epoch diagnostic")
args = parser.parse_args()

O.mkdir(exist_ok=True)
(O / "temp").mkdir(exist_ok=True)
assert not (O / "protocol.json").exists(), "Protocol already frozen; never silently reselect sample"
data = read(D / "full_data.json")
ev = data["events"]["validation"]
train = data["events"]["train"]
cats = np.load(D / "news_category.npy")
rng = np.random.default_rng(7312026)
selected = rng.choice(len(ev), 2048, replace=False).tolist()
trajectory = selected[:512]
candidate_rng = np.random.default_rng(7322026)
chosen = {str(i): int(candidate_rng.integers(len(ev[i]["c"]))) for i in selected}
byuser = defaultdict(list)
for i, e in enumerate(train):
    byuser[e["user"]].append(i)
rr = np.random.default_rng(7332026)
users = np.array(sorted(byuser))
picked = rr.choice(users, 500, replace=False)
reference = [int(rr.choice(byuser[u])) for u in picked]
allcand = sorted({c for i in selected for c in ev[i]["c"]})
trajnews = sorted({x for i in trajectory for x in ev[i]["h"] + [ev[i]["c"][chosen[str(i)]]]})
checkpoints = []
if args.with_trajectory:
    checkpoints = [
        dict(epoch=0, manifest=str(next((R / "checkpoints").glob("initial_step0000*.manifest.json"))))
    ]
    for e in range(1, 6):
        checkpoints.append(
            dict(
                epoch=e,
                manifest=str(next((R / "checkpoints").glob(f"epoch{e}_verified*.manifest.json"))),
            )
        )
p = dict(
    frozen_before_new_result_computation=True,
    primary="nDCG10",
    secondary="AUC",
    metrics_order=["AUC", "MRR", "nDCG5", "nDCG10"],
    seed_sample=7312026,
    seed_candidates=7322026,
    seed_references=7332026,
    seed_bootstrap=7302026,
    bootstrap_reps=1500,
    bootstrap_unit="user, paired resampling of complete user clusters",
    sample_design=(
        "Simple random sample without replacement of 2048 internal-validation "
        "impressions, independent of labels and previous errors"
    ),
    sample_indices=selected,
    trajectory_indices=trajectory,
    candidate_positions=chosen,
    reference_train_event_indices=reference,
    reference_users=picked.tolist(),
    reference_design=(
        "Equal probability distinct training users; one training impression selected "
        "uniformly within each user; first 200 nested within 500; not impression "
        "weighted"
    ),
    reference_M=[200, 500],
    history_groups=["H=0", "H=1-5", "H=6-10", "H=11-20", "H=21-49", "H=50"],
    category_count_groups=["D=0", "D=1", "D=2-3", "D=4-6", "D>=7"],
    unique_validation_candidates=len(allcand),
    candidate_ids=allcand,
    trajectory_news_ids=trajnews,
    checkpoints=checkpoints,
    empty_history=(
        "Full,uniform,category,mean-interest zero scores; population score may rank "
        "even on empty histories, report separately"
    ),
    cost_rule=(
        "M500 x 128-candidate head-only probe; if projected population scoring "
        "exceeds 900 seconds, stop and report tradeoff before continuing; no "
        "outcome-based downselection"
    ),
    scope=(
        "All scoring interventions on identical 2048 impressions; trajectories on "
        "same nested512 impressions with one label-blind candidate each; B uses "
        "label-blind candidate of all nonempty A impressions"
    ),
    no_official_dev=True,
    no_training=True,
)
save("protocol.json", p)
save("protocol.sha.json", dict(sha256=sha(O / "protocol.json")))


def dist(ii, events):
    h = [len(events[i]["h"]) for i in ii]
    cc = [c for i in ii for c in cats[events[i]["h"]]]
    counter = np.bincount(cc, minlength=19)
    return dict(
        n=len(ii),
        empty=int(sum(x == 0 for x in h)),
        history_mean=float(np.mean(h)),
        history_quantiles=np.quantile(h, [0, 0.25, 0.5, 0.75, 0.95, 1]).tolist(),
        category_counts_by_history_occurrence=counter.tolist(),
        distinct_history_categories_mean=float(
            np.mean([len(set(cats[events[i]["h"]])) for i in ii])
        ),
    )


save(
    "sampling_metadata.json",
    dict(
        reference500=dist(reference, train),
        reference200=dist(reference[:200], train),
        evaluation=dist(selected, ev),
        trajectory=dist(trajectory, ev),
        category_index=data["catids"],
        reference_time_min=min(train[i]["time"] for i in reference),
        reference_time_max=max(train[i]["time"] for i in reference),
        raw_candidates=sum(len(ev[i]["c"]) for i in selected),
        unique_candidates=len(allcand),
        trajectory_unique_news=len(trajnews),
        theoretical_reference_interest_MiB=500 * 19 * 32 * 768 * 4 / 2**20,
        approx_population_matching_FLOPs=4 * 500 * 32 * 768 * len(allcand),
        final_vectors_reused=True,
    ),
)
print(json.dumps(read(O / "sampling_metadata.json"), ensure_ascii=False))
