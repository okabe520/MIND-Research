"""Fixed-checkpoint external temporal evaluation on MIND-small November 15."""

import argparse
import csv
import datetime as dt
import gc
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from project_paths import resolve

METHODS = ['full', 'simplified', 'category', 'shared']
METRICS = ['AUC', 'MRR', 'nDCG@5', 'nDCG@10']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding='utf-8')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 2**20), b''):
            h.update(block)
    return h.hexdigest()


def checkpoints():
    result = {}
    for kind, alias in [('full', 'fullbert_run'), ('simplified', 'simplified_run')]:
        run = Path(resolve('assets/' + alias))
        best = read(run / 'best.json')
        path = run / 'checkpoints' / best['file']
        if digest(path) != best['sha256']:
            raise ValueError(f'Checkpoint hash mismatch: {path}')
        result[kind] = dict(path=str(path), sha256=best['sha256'], epoch=best['epoch'])
    return result


def validation_metrics(a):
    """Bind Step 10 scores and the selected simplified validation to both local models."""
    import numpy as np
    from project_paths import best_predictions

    selected = checkpoints()
    source = a.validation_dir / 'summary.json'
    if not source.is_file():
        raise FileNotFoundError(f'Missing {source}. Complete README Step 10: python run.py compare --device cuda --out outputs/scoring-comparison')
    summary = read(source)
    if summary.get('checkpoint_sha256') != selected['full']['sha256']:
        raise ValueError('Step 10 results do not identify the selected Full-BERT model. Run Step 10 with the current registered run before external evaluation.')
    n = len(read(resolve('assets/frozen/full_data.json'))['events']['validation'])
    if summary.get('split') != 'internal validation only' or summary.get('impressions') != n:
        raise ValueError('Step 10 must evaluate the complete internal validation set; omit --limit.')
    if summary.get('metrics_order') != METRICS:
        raise ValueError('Unexpected Step 10 metric order; rerun Step 10 with the current command.')
    validation = {k: summary['metrics'][k] for k in ['full', 'category', 'shared']}
    predictions = Path(best_predictions(resolve('assets/simplified_run')))
    if not predictions.is_file():
        raise FileNotFoundError(f'Missing {predictions}. Complete and register the simplified run in README Step 9.')
    with np.load(predictions) as saved:
        metrics = saved['metrics']
        if metrics.shape != (n, 4) or not np.isfinite(metrics).all():
            raise ValueError('Selected simplified-model validation must contain one finite four-metric row per impression.')
        validation['simplified'] = metrics.mean(0).tolist()
    if any(np.asarray(v).shape != (4,) or not np.isfinite(v).all() for v in validation.values()):
        raise ValueError('Step 10 must contain finite full/category/shared validation metrics.')
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / 'internal_validation.json'
    save(target, dict(metrics=validation, checkpoint_sha256={k: v['sha256'] for k, v in selected.items()}))
    print('Saved four-method internal-validation metrics for the two selected local models: ' + str(target))


def freeze(a):
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / 'protocol.json'
    if target.exists():
        raise FileExistsError(f'{target} exists; reuse it with --stage check, or choose a new output directory')
    selected = checkpoints()
    old = read(ROOT / 'results/04_simplified_training/analysis/main_results.json')['methods']
    shared = read(ROOT / 'results/03_head_analysis/coverage_shared_summary.json')[0]['shared_metrics']
    validation = dict(full=old['original_full'], simplified=old['simplified_learned'],
                      category=old['original_category'], shared=shared)
    if a.validation_json:
        prepared = read(a.validation_json)
        validation = prepared['metrics']
        if prepared.get('checkpoint_sha256') != {k: v['sha256'] for k, v in selected.items()}:
            raise ValueError('Validation metrics belong to different selected models. Rerun --stage validation before freezing the external evaluation.')
        if set(validation) != set(METHODS) or any(len(v) != 4 for v in validation.values()):
            raise ValueError('--validation-json must map full/simplified/category/shared to four metrics in AUC/MRR/nDCG5/nDCG10 order')
    else:
        for kind, folder in [('full', '01_fullbert'), ('simplified', '04_simplified_training')]:
            expected = read(ROOT / 'results' / folder / 'best.json')['sha256']
            if selected[kind]['sha256'] != expected:
                raise ValueError('Recorded validation belongs to different checkpoints. Run --stage validation, then freeze with --validation-json outputs/external_temporal_20191115/internal_validation.json before accessing external labels.')
    inputs = Path(resolve('assets/fullbert_inputs'))
    frozen = Path(resolve('assets/frozen'))
    files = [frozen / 'full_data.json', frozen / 'news_category.npy', frozen / 'category_glove.npy',
             inputs / 'title_ids.npy', inputs / 'title_masks.npy', frozen / 'raw/MINDsmall_dev.zip']
    save(target, dict(
        frozen_utc=dt.datetime.now(dt.timezone.utc).isoformat(), checkpoints=selected,
        input_sha256={str(p): digest(p) for p in files},
        methods=dict(full='Native weighted MINER', simplified='Native independently trained category pooling',
                     category='Category pooling with Full-BERT encoder and learned lambda',
                     shared='Mean content logits across the 32 Full-BERT codes; unchanged category bias'),
        validation=validation,
        metrics_order=METRICS, split='MIND-small Dev, November 15, 2019',
        history='Last 50 news IDs, in original order; empty history gives zero scores',
        candidates='All original candidates and labels, in original order; no sampling or filtering',
        metric_definition='Impression macro; sklearn AUC; mean reciprocal rank over all positives; binary nDCG; NumPy argsort(scores)[::-1] ties',
        precision='BERT BF16 on CUDA, news vectors and ranking FP32; TF32 disabled; eval mode',
        batch_size=128, scoring_batch_size=16, seed=20261112,
        paired_intervals=dict(unit='User-cluster bootstrap, impression-weighted resampled denominator',
                              replicates=1500, seed=20261112, coverage=0.95,
                              limitation='Exploratory, conditional on these checkpoints; no training-seed uncertainty or multiplicity correction'),
        prior_label_use='November 15 labels were evaluated in early Frozen-BERT fixed/adaptive-K experiments on 2026-10-24 (73,152 impressions). This is an external temporal evaluation, not an untouched blind test. Current selected checkpoints were selected on November 14 internal validation; no retraining or tuning here.',
        original_results_sha256={str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / 'results').rglob('*')) if p.is_file()},
    ))
    print('Saved fixed models, scoring rules and validation metrics: ' + str(target), flush=True)


def events_with_mapping(data, labels):
    """Read IDs/timestamps first; label suffixes are decoded only for evaluation."""
    ids = data['ids']
    events = []
    with zipfile.ZipFile(resolve('assets/frozen/raw/MINDsmall_dev.zip')) as z:
        with io.TextIOWrapper(z.open('behaviors.tsv'), encoding='utf-8') as f:
            for line in f:
                impression, user, timestamp, history, candidates = line.rstrip('\r\n').split('\t')
                date = dt.datetime.strptime(timestamp, '%m/%d/%Y %I:%M:%S %p')
                if date.date() != dt.date(2019, 11, 15):
                    raise ValueError('Unexpected Dev date: ' + timestamp)
                pairs = [s.rsplit('-', 1) for s in candidates.split()]
                e = dict(id=impression, u=user, h=[ids[x] for x in history.split()[-50:]],
                         c=[ids[x[0]] for x in pairs])
                if len(set(e['c'])) != len(e['c']) or not e['c']:
                    raise ValueError('Empty or duplicate candidate set: ' + impression)
                if labels:
                    e['labels'] = [int(x[1]) for x in pairs]
                    if not set(e['labels']) <= {0, 1} or not 0 < sum(e['labels']) < len(e['labels']):
                        raise ValueError('Undefined binary impression metrics: ' + impression)
                events.append(e)
    if len({e['id'] for e in events}) != len(events):
        raise ValueError('Duplicate impression IDs')
    return events


def shared_scores(c, head, cache, hi, ci, cat, shared_attention):
    # Same equation as tools/evaluate.py and analysis/signal_coverage_shared.py.
    valid = hi != 0
    safe = valid.clone()
    safe[~safe.any(-1), 0] = True
    base = shared_attention(cache['Z'][hi])
    logit = base[:, None] + head.lam * head.similarity[cat[ci][:, :, None], cat[hi][:, None, :]]
    weights = logit.masked_fill(~safe[:, None], -c.torch.inf).softmax(-1)
    return (weights * c.torch.einsum('bhd,bcd->bch', cache['V'][hi], cache['V'][ci])).sum(-1)


def load_model(c, kind, checkpoint):
    m = c.m
    if kind == 'simplified':
        spec = importlib.util.spec_from_file_location('temporal_simplified', ROOT / 'src/simplified/miner.py')
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    d = Path(resolve('assets/frozen'))
    model = m.FullMINER(c.torch.from_numpy(c.np.load(d / 'news_category.npy')).long(),
                        c.torch.from_numpy(c.np.load(d / 'category_glove.npy')), checkpointing=False)
    state = c.torch.load(checkpoint['path'], map_location='cpu', weights_only=False, mmap=True)
    model.load_state_dict(state['model'], strict=True)
    del state
    gc.collect()
    return model.cuda().eval().requires_grad_(False)


def encode(c, model, ids, ti, tm):
    v = c.np.zeros((len(ids) + 1, 768), c.np.float32)
    for start in range(0, len(ids), 128):
        ix = ids[start:start + 128]
        with c.torch.autocast('cuda', dtype=c.torch.bfloat16):
            out = model.bert(input_ids=c.torch.from_numpy(ti[ix]).long().cuda(),
                             attention_mask=c.torch.from_numpy(tm[ix]).long().cuda()).last_hidden_state[:, 0]
        v[start + 1:start + 1 + len(ix)] = out.float().cpu().numpy()
    if not c.np.isfinite(v).all():
        raise ValueError('Nonfinite encoded news')
    return c.torch.from_numpy(v).cuda()


def check_or_evaluate(a):
    protocol = read(a.out / 'protocol.json')
    if (a.out / 'summary.json').exists():
        raise FileExistsError('Completed evaluation exists; inspect saved outputs instead of overwriting them')
    for p, expected in protocol['input_sha256'].items():
        if digest(p) != expected:
            raise ValueError('Input changed after freeze: ' + p)
    if checkpoints() != protocol['checkpoints']:
        raise ValueError('Selected checkpoints changed after freeze')
    if a.stage == 'evaluate' and not (a.out / 'check.json').exists():
        raise ValueError('Run --stage check first; it performs unlabeled inference and estimates cost')
    os.environ['MINER_INFERENCE_BENCH_OUT'] = str(a.out)
    sys.path.insert(0, str(ROOT / 'src/analysis'))
    import inference_bench_common as c
    from shared_attention import SharedAttention
    torch, np = c.torch, c.np
    env = c.safe_environment()
    torch.manual_seed(protocol['seed'])
    np.random.seed(protocol['seed'])
    begin = time.perf_counter()
    data = read(resolve('assets/frozen/full_data.json'))
    events = events_with_mapping(data, labels=a.stage == 'evaluate')
    del data
    inputs = Path(resolve('assets/fullbert_inputs'))
    ti = np.load(inputs / 'title_ids.npy', mmap_mode='r')
    tm = np.load(inputs / 'title_masks.npy', mmap_mode='r')
    if ti.shape != tm.shape or ti.shape[1] != 20:
        raise ValueError('Expected matching title token/mask arrays with length 20; run prepare first')
    all_ids = np.array(sorted({x for e in events for x in e['h'] + e['c']}), np.int64)
    if all_ids.max() >= len(ti):
        raise ValueError('Test news lack title tokens; regenerate prepare assets from both ZIPs')
    work = c.workload(events if a.stage == 'evaluate' else events[:16])
    cat = torch.from_numpy(work['cats']).long().cuda()
    predictions, timing, checks = {}, {}, {}
    with torch.inference_mode():
        for kind in ['full', 'simplified']:
            t = time.perf_counter()
            model = load_model(c, kind, protocol['checkpoints'][kind])
            encode_start = time.perf_counter()
            V = encode(c, model, work['ids'], ti, tm)
            torch.cuda.synchronize()
            enc_seconds = time.perf_counter() - encode_start
            head = model.head
            shared_attention = SharedAttention(head.codes).eval() if kind == 'full' else None
            # Free the encoder before ranking; retained head uses the exact loaded weights.
            del model
            gc.collect()
            torch.cuda.empty_cache()
            cache = c.prepare('A' if kind == 'full' else 'B', head, V)
            methods = ['full', 'category', 'shared'] if kind == 'full' else ['simplified']
            pred = {k: [None] * work['n'] for k in methods}
            score_start = time.perf_counter()
            max_error = 0.0
            for batch, (ix, h, candidates, lengths) in enumerate(work['batches']):
                hi, ci = h.cuda(), candidates.cuda()
                scores = {}
                if kind == 'full':
                    scores['full'] = c.match_A(head, cache, c.history_A(head, cache, hi, cat), ci, cat)
                    scores['category'] = c.match_B(head, cache, c.history_B(head, cache, hi, cat), ci, cat)
                    scores['shared'] = shared_scores(c, head, cache, hi, ci, cat, shared_attention)
                else:
                    scores['simplified'] = c.match_B(head, cache, c.history_B(head, cache, hi, cat), ci, cat)
                if a.stage == 'check':
                    # Native head equivalence, including an explicit all-PAD history.
                    for hh in [hi, torch.zeros_like(hi)]:
                        ref = head(V[hh], V[ci], cat[hh], cat[ci], hh != 0)[0]
                        fast = (c.match_A(head, cache, c.history_A(head, cache, hh, cat), ci, cat)
                                if kind == 'full' else c.match_B(head, cache, c.history_B(head, cache, hh, cat), ci, cat))
                        torch.testing.assert_close(fast, ref, atol=0.0005, rtol=0.00002)
                        max_error = max(max_error, (fast - ref).abs().max().item())
                        if not hh.any():
                            assert torch.count_nonzero(fast) == 0
                            if kind == 'full':
                                assert torch.count_nonzero(shared_scores(c, head, cache, hh, ci, cat, shared_attention)) == 0
                for method, value in scores.items():
                    if not torch.isfinite(value).all():
                        raise ValueError('Nonfinite scores: ' + method)
                    arr = value.cpu().numpy()
                    for i, row, n in zip(ix, arr, lengths):
                        pred[method][i] = row[:n].copy()
                if batch % 500 == 0:
                    print(f'{kind}: scored {batch}/{len(work["batches"])} batches', flush=True)
            torch.cuda.synchronize()
            timing[kind] = dict(encode_seconds=enc_seconds, ranking_seconds=time.perf_counter() - score_start,
                                total_seconds=time.perf_counter() - t, encoded_news=len(work['ids']))
            checks[kind] = dict(native_score_max_abs_error=max_error, all_pad_zero=True)
            predictions.update(pred)
            del head, V, cache, scores, pred
            gc.collect()
            torch.cuda.empty_cache()
    resources = dict(peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
                     peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20, current=c.resources())
    if a.stage == 'check':
        save(a.out / 'check.json', dict(unlabeled=True, impressions=len(events), users=len({e['u'] for e in events}),
             required_news=len(all_ids), pipeline_check_impressions=work['n'], checks=checks, timing=timing,
             environment=env, resources=resources,
             estimated_full_encode_seconds=sum(t['encode_seconds'] / t['encoded_news'] * len(all_ids) for t in timing.values()),
             note='Small unlabeled throughput check; startup overhead makes the time estimate approximate. No metrics computed.'))
        print(json.dumps(read(a.out / 'check.json'), indent=2), flush=True)
        return
    offsets = np.r_[0, np.cumsum([len(e['c']) for e in events])]
    np.savez_compressed(a.out / 'scores.npz', offsets=offsets,
                        impression_ids=np.array([e['id'] for e in events]), users=np.array([e['u'] for e in events]),
                        candidate_news=np.concatenate([e['c'] for e in events]), labels=np.concatenate([e['labels'] for e in events]),
                        **{k: np.concatenate(v) for k, v in predictions.items()})
    metrics = {}
    for k in METHODS:
        print('Computing impression metrics: ' + k, flush=True)
        metrics[k] = np.array([c.m.official_metrics(e['labels'], s) for e, s in zip(events, predictions[k])])
    np.savez_compressed(a.out / 'metrics.npz', **metrics)
    _, user_index = np.unique([e['u'] for e in events], return_inverse=True)
    counts = np.bincount(user_index)
    # Resample the same users for all contrasts and metrics, retaining each user's impressions.
    differences = np.concatenate([metrics['full'] - metrics[k] for k in METHODS[1:]], axis=1)
    sums = np.zeros((len(counts), differences.shape[1]))
    np.add.at(sums, user_index, differences)
    rng = np.random.default_rng(protocol['paired_intervals']['seed'])
    boot = []
    for _ in range(protocol['paired_intervals']['replicates']):
        sampled = rng.integers(0, len(counts), len(counts))
        boot.append(sums[sampled].sum(0) / counts[sampled].sum())
    ci = np.quantile(boot, [0.025, 0.975], axis=0).reshape(2, 3, 4)
    means = {k: v.mean(0).tolist() for k, v in metrics.items()}
    pairs = {k: dict(full_minus_method=(metrics['full'] - metrics[k]).mean(0).tolist(),
                     ci95=ci[:, i, :].T.tolist()) for i, k in enumerate(METHODS[1:])}
    with (a.out / 'comparison.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['method'] + [s + '_' + m for m in METRICS for s in ['validation', 'external', 'external_minus_validation']])
        for k in METHODS:
            row = [k]
            for j in range(4):
                val, test = protocol['validation'][k][j], means[k][j]
                row.extend([val, test, test - val])
            w.writerow(row)
    # Preserve checkpoints and every original result byte-for-byte.
    for cp in protocol['checkpoints'].values():
        assert digest(cp['path']) == cp['sha256'], 'Checkpoint changed during inference'
    for p, expected in protocol['original_results_sha256'].items():
        assert digest(ROOT / p) == expected, 'Original result changed: ' + p
    summary = dict(split=protocol['split'], interpretation='External temporal evaluation; prior Frozen-BERT label use, not a blind test',
                   impressions=len(events), users=len(counts), candidate_occurrences=int(offsets[-1]),
                   empty_histories=sum(not e['h'] for e in events), multi_positive_impressions=sum(sum(e['labels']) > 1 for e in events),
                   required_news=len(all_ids), missing_news=0, metrics_order=METRICS, metrics=means,
                   validation=protocol['validation'], paired_comparisons=pairs, intervals=protocol['paired_intervals'],
                   timing=timing, wall_seconds=time.perf_counter() - begin, environment=env, resources=resources,
                   integrity='Selected checkpoint and all original result hashes unchanged; strict model loading; no training')
    save(a.out / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['validation', 'freeze', 'check', 'evaluate'], required=True)
    p.add_argument('--validation-json', type=Path, help='Generated internal_validation.json from --stage validation; freeze stage only')
    p.add_argument('--validation-dir', type=Path, default=Path(resolve('outputs/scoring-comparison')), help='Step 10 scoring-comparison output directory')
    p.add_argument('--out', type=Path, default=Path(resolve('outputs/external_temporal_20191115')))
    a = p.parse_args()
    if a.stage == 'validation':
        validation_metrics(a)
    elif a.stage == 'freeze':
        freeze(a)
    else:
        check_or_evaluate(a)


if __name__ == '__main__':
    main()
