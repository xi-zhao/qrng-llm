"""Recompute the post hoc revision checks from the frozen batch (no model or new timing).

With no arguments, compare the rebuilt JSON byte for byte. --out PATH writes a new
copy instead. --model LOCAL_DIR additionally runs and prints the live decoder controls;
these observations are separate from the model-free statistical archive.
"""
import argparse
from collections import Counter
from hashlib import file_digest
from itertools import count
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/qz03_qrng_raw.json'
RUN = ROOT / 'data/engineering/run-20261115'
REPLAY = RUN.parent / 'decoder-replay-20261123.json'
RESULT = RUN.parent / 'revision-checks-20261124.json'
REPLAY_SHA256 = 'a8d13d3d2f338e4f6a4e281e5e0c2ee0038cb40db4f7e3aa66bc644784e4fc3a'
ENTRIES, SOURCES = ('fixed', 'generate'), ('raw', 'QRNG', 'CSPRNG')
CLASSES = ('inside', 'crossing', 'outside')
WIDTH, N, STEPS = 32, 2000, 24
W, MARGIN, SEED, BOOT = 1 << WIDTH, 0.03, 20261115, 10000
EOS = [151645, 151643]  # generation_config.json in the seven-file model pin; checked by --model
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'code'))  # allow the project helper when invoked with python -I
from replay_archive import verify_measurements


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def verify_hash(path, expected):
    with path.open('rb') as stream:
        check(file_digest(stream, 'sha256').hexdigest() == expected, f'SHA-256 mismatch: {path}')


def frozen_inputs():
    verify_hash(REPLAY, REPLAY_SHA256)
    replay = load(REPLAY)
    manifest = RUN / 'manifest.json'
    verify_hash(manifest, replay['archive']['manifest_sha256'])
    for name, digest in load(manifest).items():
        verify_hash(RUN / name, digest)
    meta = load(RUN / 'metadata.json')
    verify_measurements(RAW, meta['input_hashes']['raw'])
    return replay['prompts'], meta


def task_data(prompts, ledger):
    """Pack across task boundaries, not one task at a time (35,000 is not a multiple of 32)."""
    tasks = load(RAW)['tasks']
    raw = np.stack([np.frombuffer(''.join(t['memory']).encode('ascii'), np.uint8) - ord('0') for t in tasks])
    ext = np.load(RUN / 'extracted_bits.npy', allow_pickle=False)
    # Each task contains five complete 7,000 -> 4,416 bit Toeplitz blocks.
    check(raw.shape == (20, 35000) and ext.shape == (20 * 22080,), 'unexpected task boundaries')
    bits = {'raw': raw, 'QRNG': ext.reshape(20, 22080)}
    groups = {}
    for source, data in bits.items():
        packed = np.packbits(data.reshape(5, -1), axis=1, bitorder='big').view('>u4')
        draws = ledger[source]['integers']
        check(np.array_equal(packed.ravel()[:len(draws)], draws), f'{source} ledger differs from bit stream')
        groups[source] = np.sort(packed.astype(np.int64), axis=1)

    check([p['prompt_index'] for p in prompts] == list(range(6)), 'expected P0 through P5')
    for i, prompt in enumerate(prompts):
        check(all(prompt['ledger_word_ranges'][s] == [i*N, (i+1)*N] for s in SOURCES),
              f'P{i} ledger windows are not the consecutive {N}-word fidelity windows')
    start, stop = prompts[0]['ledger_word_ranges']['raw'][0], prompts[-1]['ledger_word_ranges']['raw'][1]
    calibration = raw[11:]  # tasks 12 through 20, inclusive, in acquisition order
    fit_start = raw[:11].size
    check(stop * WIDTH <= fit_start, 'Bernoulli fit overlaps raw fidelity draws')
    ones = int(calibration.sum())
    fit = dict(tasks_one_based_inclusive=[12, 20], raw_bit_range=[fit_start, raw.size],
               bits=calibration.size, ones=ones, p_one=ones / calibration.size,
               fidelity_raw_word_range=[start, stop], fidelity_raw_bit_range=[start*WIDTH, stop*WIDTH],
               fidelity_raw_words=stop-start, overlap_bits=0)
    p5 = {}
    for s, data in bits.items():
        a, b = prompts[5]['ledger_word_ranges'][s]
        p5[s] = dict(word_range=[a, b], tasks_one_based_inclusive=[1+a*WIDTH//data.shape[1],
                                                                  1+(b*WIDTH-1)//data.shape[1]])
    return fit, groups, p5, raw


def word_edges(target):
    """Integer [lo, hi) cells of the archived (word + 0.5)/2**32 sampler in token-ID order."""
    p = np.asarray(target['target_float'])
    cdf = np.cumsum(p / p.sum())
    cdf[-1] = 1.0
    edges = np.r_[0, np.clip(np.ceil(cdf * W - 0.5), 0, W).astype(np.int64)]
    check(np.array_equal(np.diff(edges) / W, target['target_finite']), 'finite target disagrees with word cells')
    return edges


def bernoulli_below(cut, p):
    """P(word < cut) for 32 IID Bernoulli(p) bits, most significant first; no simulation."""
    if cut == W:
        return 1.0
    equal, below = 1.0, 0.0
    for shift in reversed(range(WIDTH)):
        if (cut >> shift) & 1:
            below += equal * (1 - p)  # first differing bit is 0 where cut has 1
            equal *= p
        else:
            equal *= 1 - p
    return below


def wilson_difference(k, q, z):
    f = k / N
    den = 1 + z*z/N
    center = (f + z*z/(2*N)) / den
    radius = z * np.sqrt(f*(1-f)/N + z*z/(4*N*N)) / den
    return max(0, center-radius) - q, min(1, center+radius) - q


def top_checks(prompts, edges, ledger, fit):
    z = norm.ppf(1 - 0.05 / (2 * len(prompts)))  # two-sided, six prompts per source and entry
    refs = {e: [] for e in ENTRIES}
    decisions = {e: {s: {c: [] for c in CLASSES} for s in SOURCES} for e in ENTRIES}
    for e in ENTRIES:
        for i, (prompt, cuts) in enumerate(zip(prompts, edges[e], strict=True)):
            t = prompt[e]
            top = int(np.argmax(t['target_float']))
            check(top == t['top_index'], f'{e} P{i}: top token differs')
            left, right = map(int, cuts[top:top+2])
            q = (right - left) / W
            expected = bernoulli_below(right, fit['p_one']) - bernoulli_below(left, fit['p_one'])
            check(bernoulli_below(right, 0.5) - bernoulli_below(left, 0.5) == q, 'uniform-word limit differs')
            for s in SOURCES:
                a, b = prompt['ledger_word_ranges'][s]
                words = np.asarray(ledger[s]['integers'][a:b], dtype=np.int64)
                k = int(np.count_nonzero((left <= words) & (words < right)))
                delta = k / N - q
                lo, hi = wilson_difference(k, q, z)
                label = ('inside' if -MARGIN <= lo and hi <= MARGIN else
                         'outside' if hi < -MARGIN or lo > MARGIN else 'crossing')
                old = t['sources'][s]
                check(len(words) == N and k == old['top_count'] and delta == old['top_diff']
                      and [lo, hi] == old['top_difference_ci95_family'] and (label == 'inside') == old['within_margin'],
                      f'{e} P{i} {s}: ledger count or Wilson interval differs from decoder replay')
                decisions[e][s][label].append(i)
                if s == 'raw':
                    refs[e].append(dict(prompt_index=i, top_token_id=t['support'][top], word_interval=[left, right],
                                        finite_top_probability=q, iid_top_probability=expected, raw_hits=k,
                                        iid_shift_pp=100*(expected-q), raw_shift_pp=100*delta))
                    if e == 'generate' and i == 2:
                        p2 = dict(hits=k, n=N, observed_probability=k/N, finite_top_probability=q,
                                  shift_pp=100*delta, interval_pp=[100*lo, 100*hi], classification=label)
    totals = {e: {c: sum(len(decisions[e][s][c]) for s in SOURCES) for c in CLASSES} for e in ENTRIES}
    totals['both'] = {c: sum(totals[e][c] for e in ENTRIES) for c in CLASSES}
    mae_pp = {e: dict(zero_shift=float(np.mean([abs(r['raw_shift_pp']) for r in refs[e]])),
                      iid_bernoulli=float(np.mean([abs(r['iid_shift_pp'] - r['raw_shift_pp']) for r in refs[e]])))
              for e in ENTRIES}
    cross = {}
    for e in ENTRIES:
        matches, exceptions = 0, []
        for wi in range(len(prompts)):
            words = np.asarray(ledger['raw']['integers'][wi*N:(wi+1)*N], dtype=np.int64)
            for r in refs[e]:
                lo, hi = r['word_interval']
                obs_pp = 100.0 * (np.count_nonzero((lo <= words) & (words < hi)) / N - r['finite_top_probability'])
                if np.sign(obs_pp) == np.sign(r['iid_shift_pp']):
                    matches += 1
                else:
                    exceptions.append(dict(window_index=wi, prompt_index=r['prompt_index'],
                                           iid_shift_pp=r['iid_shift_pp'], observed_shift_pp=float(obs_pp)))
        cross[e] = dict(matches=matches, comparisons=len(prompts) * len(prompts), exceptions=exceptions)
    identical_hits = {}
    for pi in (3, 5):
        a, b = prompts[pi]['ledger_word_ranges']['raw']
        words = np.asarray(ledger['raw']['integers'][a:b], dtype=np.int64)
        fl, fr = refs['fixed'][pi]['word_interval']
        gl, gr = refs['generate'][pi]['word_interval']
        same = bool(np.array_equal((fl <= words) & (words < fr), (gl <= words) & (words < gr)))
        check(same, f'P{pi} top-token hit indicators unexpectedly differ between entries')
        identical_hits[f'P{pi}'] = same
    iid = dict(method='Post hoc; word bits IID Bernoulli(p_one), not a hardware model. Both entries reuse the same words.',
               ranges='Zero-based and half-open except for explicitly one-based inclusive task numbers.',
               fit=fit, draws_per_prompt=N, by_entry=refs,
               matching_shift_signs={e: sum(int(np.sign(r['iid_shift_pp']) == np.sign(r['raw_shift_pp']))
                                            for r in refs[e]) for e in ENTRIES},
               mae_pp=mae_pp, cross_window_sign_matches=cross,
               p3_p5_identical_top_hits=identical_hits)
    intervals = dict(method='IID-binomial Wilson bounds minus finite top probability; Bonferroni across six prompts per source and entry.',
                     family_alpha=0.05, margin_pp=[-100*MARGIN, 100*MARGIN], counts=totals,
                     prompt_indices_by_class=decisions, p2_generate_raw=p2)
    return iid, intervals


def _disagree_words_intersection(s1, c1, s2, c2):
    m1 = {t: (int(c1[k]), int(c1[k+1])) for k, t in enumerate(s1)}
    m2 = {t: (int(c2[k]), int(c2[k+1])) for k, t in enumerate(s2)}
    same = sum(max(0, min(m1[t][1], m2[t][1]) - max(m1[t][0], m2[t][0])) for t in m1 if t in m2)
    return W - same


def _disagree_words_sweep(s1, c1, s2, c2):
    pts = sorted(set(c1.tolist()) | set(c2.tolist()))
    diff = 0
    for a, b in zip(pts[:-1], pts[1:]):
        if b <= a:
            continue
        if s1[np.searchsorted(c1[1:], a, side='right')] != s2[np.searchsorted(c2[1:], a, side='right')]:
            diff += b - a
    return diff


def uniform_word_flip_rates(prompts, edges, ledger):
    """Exact 2**32 uniform-word token-flip coverage (cross-checked by two algorithms) and 36,000-draw scan."""
    pen1_edges = [word_edges(p['penalty_one']) for p in prompts]
    comparisons = {}
    for label, other_key, other_edges in (('fixed_vs_generate', 'generate', edges['generate']),
                                          ('fixed_vs_penalty_one', 'penalty_one', pen1_edges)):
        rows = []
        for i, p in enumerate(prompts):
            s1, c1 = p['fixed']['support'], edges['fixed'][i]
            s2, c2 = p[other_key]['support'], other_edges[i]
            d_inter = _disagree_words_intersection(s1, c1, s2, c2)
            d_sweep = _disagree_words_sweep(s1, c1, s2, c2)
            check(d_inter == d_sweep, f'{label} P{i}: interval intersection and endpoint sweep disagree')
            rows.append(dict(prompt_index=i, disagree_words=int(d_inter), flip_rate=d_inter / W,
                             flip_rate_pct=100.0 * d_inter / W))
        comparisons[label] = dict(by_prompt=rows,
                                  equal_weight_mean_flip_rate=float(np.mean([r['flip_rate'] for r in rows])),
                                  equal_weight_mean_flip_rate_pct=float(np.mean([r['flip_rate_pct'] for r in rows])))
    fidelity_diffs = []
    for s in SOURCES:
        for i, p in enumerate(prompts):
            a, b = p['ledger_word_ranges'][s]
            words = np.asarray(ledger[s]['integers'][a:b], dtype=np.int64)
            sf = np.asarray(p['fixed']['support'])
            sg = np.asarray(p['generate']['support'])
            sp = np.asarray(p['penalty_one']['support'])
            tf = sf[np.searchsorted(edges['fixed'][i][1:], words, side='right')]
            tg = sg[np.searchsorted(edges['generate'][i][1:], words, side='right')]
            tp = sp[np.searchsorted(pen1_edges[i][1:], words, side='right')]
            for pos in np.nonzero(tf != tp)[0]:
                fidelity_diffs.append(dict(source=s, prompt_index=i, ledger_index=int(a + pos),
                                           word=int(words[pos]), fixed_token_id=int(tf[pos]),
                                           generate_token_id=int(tg[pos]), penalty_one_token_id=int(tp[pos])))
    return dict(method='Exact count over all 2**32 uint32 words via 1 - sum_t |I_t cap J_t| / 2**32, cross-checked by merged-endpoint sweep.',
                comparisons=comparisons,
                fidelity_draws_fixed_vs_penalty_one=dict(total_draws=len(SOURCES) * len(prompts) * N,
                                                         disagreement_count=len(fidelity_diffs),
                                                         disagreements=fidelity_diffs))


def stratified_raw_checks(raw_bits, ledger, iid):
    """Return-position and adjacent-task-group diagnostics for the raw measurement stream."""
    all_raw = np.packbits(raw_bits.ravel(), bitorder='big').view('>u4').astype(np.int64)
    test_raw = np.asarray(ledger['raw']['integers'][:6 * N], dtype=np.int64)
    check(len(all_raw) == 21875 and np.array_equal(all_raw[:len(test_raw)], test_raw),
          'packed full raw stream disagrees with 12,000-word test prefix')
    # P1 generate on all 12,000 raw test words, stratified by MSB return position (32*j mod 35)
    p1 = iid['by_entry']['generate'][1]
    lo1, hi1 = p1['word_interval']
    hits1 = (lo1 <= test_raw) & (test_raw < hi1)
    idx1 = np.arange(len(test_raw))
    p1_by_pos = {}
    for pos in range(35):
        mask = (WIDTH * idx1) % 35 == pos
        h = int(hits1[mask].sum())
        n_pos = int(mask.sum())
        p1_by_pos[pos] = dict(position=pos, hits=h, n=n_pos, rate_pct=100.0 * h / n_pos)
    p1_min = min(p1_by_pos.values(), key=lambda x: x['rate_pct'])
    p1_max = max(p1_by_pos.values(), key=lambda x: x['rate_pct'])
    # P2 generate on all 21,875 raw batch words: 35 start positions (625 each) and 5 adjacent 4-task groups (4,375 each)
    p2 = iid['by_entry']['generate'][2]
    lo2, hi2 = p2['word_interval']
    q2 = p2['finite_top_probability']
    hits2 = (lo2 <= all_raw) & (all_raw < hi2)
    idx2 = np.arange(len(all_raw))
    p2_by_pos = []
    for pos in range(35):
        mask = (WIDTH * idx2) % 35 == pos
        check(int(mask.sum()) == 625, 'expected 625 words per start position across full 21,875-word batch')
        h = int(hits2[mask].sum())
        p2_by_pos.append(dict(position=pos, hits=h, n=625, rate_pct=100.0 * h / 625))
    p2_groups = []
    for g in range(5):
        sl = hits2[g * 4375:(g + 1) * 4375]
        h = int(sl.sum())
        p2_groups.append(dict(tasks_one_based_inclusive=[1 + 4 * g, 4 + 4 * g], hits=h, n=4375,
                              shift_pp=100.0 * (h / 4375 - q2)))
    return dict(
        p1_generate_all_12000_raw=dict(
            words=len(test_raw), hits=int(hits1.sum()), hit_rate_pct=100.0 * float(hits1.mean()),
            iid_model_rate_pct=100.0 * p1['iid_top_probability'],
            position_18=p1_by_pos[18], position_21=p1_by_pos[21],
            min_position=p1_min, max_position=p1_max),
        p2_generate_full_batch_21875_raw=dict(
            words=len(all_raw), words_per_start_position=625,
            min_start_position=min(p2_by_pos, key=lambda x: x['rate_pct']),
            max_start_position=max(p2_by_pos, key=lambda x: x['rate_pct']),
            adjacent_four_task_groups=p2_groups,
            group_shift_range_pp=[min(g['shift_pp'] for g in p2_groups), max(g['shift_pp'] for g in p2_groups)]))


def grouped_cdf(edges, groups, p5):
    by_entry = {}
    for e in ENTRIES:
        errors = {}
        for s, batches in groups.items():
            errors[s] = [[float(np.max(np.abs(np.searchsorted(words, cuts[1:], side='left') / words.size
                                              - cuts[1:] / W))) for cuts in edges[e]] for words in batches]
        larger = np.asarray(errors['raw']) > np.asarray(errors['QRNG'])
        by_entry[e] = dict(cdf_max_error=errors, raw_larger=int(larger.sum()), comparisons=larger.size)
    return dict(method='Maximum absolute empirical minus finite target CDF over token-ID cutpoints. All group words reused across prompts; unequal sample sizes.',
                row_task_ranges_one_based_inclusive=[[i, i+3] for i in range(1, 21, 4)], column_prompt_indices=list(range(6)),
                words_per_group={s: x.shape[1] for s, x in groups.items()}, p5_original_windows=p5, by_entry=by_entry)


def compare_first_words(prompts, edges, ledger, rows):
    """Hold each formal external request's first word fixed across all three score paths."""
    cutpoints = {**edges, 'penalty_one': [word_edges(p['penalty_one']) for p in prompts]}
    original_changes = [0] * len(prompts)
    ablated_changes = [0] * len(prompts)
    p4_examples = []
    count_external = 0
    for row in rows:
        path = row['path']
        if path == 'native':
            continue
        i = row['prompt_index']
        word = ledger[path]['integers'][row['source_before']['draws']]
        tokens = {}
        for entry, cuts in cutpoints.items():
            index = np.searchsorted(cuts[i][1:], word, side='right')
            tokens[entry] = prompts[i][entry]['support'][index]
        check(tokens['generate'] == row['tokens'][0], f'P{i} {path}: formal first word mismatch')
        original_changes[i] += int(tokens['fixed'] != tokens['generate'])
        ablated_changes[i] += int(tokens['fixed'] != tokens['penalty_one'])
        if i == 4:
            p4_examples.append(dict(path=path, repeat=row['repeat'], word=word,
                                    midpoint=(word + 0.5) / W, token_by_entry=tokens))
        count_external += 1
    return dict(formal_external_requests=count_external, changed_fixed_vs_generate=original_changes,
                changed_fixed_vs_penalty_one=ablated_changes, p4_first_words=p4_examples)


def request_checks(prompts, edges, ledger):
    rows = [json.loads(line) for line in (RUN / 'requests.jsonl').read_bytes().splitlines()]
    blocks = {}  # insertion order of the first request in each block, as used by the original bootstrap
    for row in rows:
        blocks.setdefault((row['prompt_index'], row['repeat']), {})[row['path']] = row
    check(len(rows) == 72 and set(blocks) == {(i, r) for i in range(6) for r in range(4)}
          and all(set(b) == {'native', 'QRNG', 'CSPRNG'} for b in blocks.values()), 'incomplete formal schedule')
    ratios = {key: b['QRNG']['seconds'] / b['CSPRNG']['seconds'] for key, b in blocks.items()}
    values = np.asarray(list(ratios.values()))
    rng = np.random.default_rng(SEED)
    pooled = rng.choice(values, (BOOT, len(values))).mean(axis=1)
    mean, ci = float(values.mean()), np.quantile(pooled, [0.025, 0.975]).tolist()
    old = load(RUN / 'summary.json')['performance']['QRNG/CSPRNG']
    check(mean == old['mean_paired_latency_ratio'] and ci == old['ci95'], 'pooled latency bootstrap differs from original')
    rng = np.random.default_rng(SEED)  # separate bootstrap, P0..P5, repeat 0..3 within prompt
    by_prompt = [[ratios[i, r] for r in range(4)] for i in range(6)]
    stratified = np.mean([rng.choice(b, (BOOT, len(b))).mean(axis=1) for b in by_prompt], axis=0)
    latency = dict(estimand='Arithmetic mean of whole-request QRNG/CSPRNG seconds ratios paired by (prompt, repeat).',
                   blocks=len(blocks), pairs_per_prompt=4, mean_paired_latency_ratio=mean, bootstrap_replicates=BOOT,
                   seed=SEED, pooled_ci95=ci, within_prompt_ci95=np.quantile(stratified, [0.025, 0.975]).tolist(),
                   bootstrap='Percentile intervals. Pooled: resample 24 blocks. Stratified: resample four blocks within each of six fixed prompts.')
    tokens = [t for row in rows for t in row['tokens']]
    lengths = Counter(len(row['tokens']) for row in rows)
    historical = dict(requests=len(rows), output_tokens=len(tokens), length_counts=dict(sorted(lengths.items())),
                      eos_ids=EOS, eos_count=sum(t in EOS for t in tokens))
    return latency, historical, compare_first_words(prompts, edges, ledger, rows)


def statistics(prompts):
    ledger = load(RUN / 'source_ledger.json')
    fit, groups, p5, raw_bits = task_data(prompts, ledger)
    edges = {e: [word_edges(p[e]) for p in prompts] for e in ENTRIES}
    iid, intervals = top_checks(prompts, edges, ledger, fit)
    latency, historical, first_words = request_checks(prompts, edges, ledger)
    flip_rates = uniform_word_flip_rates(prompts, edges, ledger)
    stratified = stratified_raw_checks(raw_bits, ledger, iid)
    return dict(inputs=[str(p.relative_to(ROOT)) for p in (RAW, RUN, REPLAY)], iid_bernoulli=iid,
                interval_decisions=intervals, matched_task_groups=grouped_cdf(edges, groups, p5),
                paired_latency=latency, formal_generation=historical, formal_first_words=first_words,
                uniform_word_flip_rates=flip_rates, stratified_raw_diagnostics=stratified)


def expect_error(kind, operation, *args, **kwargs):
    try:
        operation(*args, **kwargs)
    except kind as exc:
        return str(exc)
    raise ValueError(f'expected {kind.__name__} from {operation.__name__}')


def forced_eos(runner, inputs, source):
    """Intervene only on first-step scores. Observe the real stop chain and pre-adapter return."""
    import torch
    model, prefix = runner.model, inputs['input_ids'].shape[1]
    processors, stopping, generate = model._get_logits_processor, model._get_stopping_criteria, model.generate
    observed = {}

    def force_first(input_ids, scores):
        if input_ids.shape[1] == prefix:
            scores = torch.full_like(scores, -float('inf'))
            scores[:, 151645] = 0
        return scores

    def get_processors(*args, **kw):
        chain = processors(*args, **kw)
        observed['processors_before_control'] = [type(p).__name__ for p in chain]
        chain.insert(0, force_first)  # both frozen samplers still choose from the resulting scores
        return chain

    def get_stopping(*args, **kw):
        chain = stopping(*args, **kw)
        observed['effective_eos_ids'] = kw['generation_config'].eos_token_id
        observed['stopping_criteria'] = [type(c).__name__ for c in chain]
        observed['criterion_eos_ids'] = [c.eos_token_id.tolist() for c in chain if type(c).__name__ == 'EosTokenCriteria']
        return chain

    def capture(*args, **kw):
        output = generate(*args, **kw)
        observed['output_tokens'] = output[0, prefix:].tolist()
        return output

    with (patch.object(model, '_get_logits_processor', get_processors),
          patch.object(model, '_get_stopping_criteria', get_stopping), patch.object(model, 'generate', capture)):
        observed['adapter_error'] = expect_error(RuntimeError, runner.generate, inputs, source=source, steps=STEPS, seed=SEED)
    check(observed.get('effective_eos_ids') == EOS and observed.get('criterion_eos_ids') == [EOS]
          and 'MaxLengthCriteria' in observed['stopping_criteria'] and observed.get('output_tokens') == [151645]
          and observed['adapter_error'] == 'fixed-length benchmark did not emit the requested token count',
          f'forced first EOS did not produce the frozen stop and length failure: {observed}')
    return observed


def model_controls(model, meta):
    hashes = meta['model_hashes']
    check(model.is_dir() and len(hashes) == 7, 'expected a local directory and seven pinned model files')
    for name, digest in hashes.items():
        verify_hash(model / name, digest)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_PROGRESS_BARS='1')
    sys.path.insert(0, str(RUN / 'implementation'))  # verified before importing; never use the live adapter
    import hf_adapter as adapter
    from entropy_source import BitPool, PoolExhausted

    bits = np.zeros(2 * WIDTH, dtype=np.uint8)  # synthetic, not charged to the historical batch
    with patch.object(adapter, 'time', SimpleNamespace(perf_counter=count().__next__)):
        runner = adapter.TransformersRunner(str(model), threads=meta['threads'])
        check(runner.model.generation_config.eos_token_id == EOS, 'model EOS differs from archival count IDs')
        inputs = runner.encode(load(RUN / 'prompts.json')['prompts'][0])
        native = forced_eos(runner, inputs, None)
        external = forced_eos(runner, inputs, BitPool(bits))
        pool = BitPool(bits, name='two-word control')
        before = pool.state()
        atomic_error = expect_error(PoolExhausted, pool.take_uint, STEPS)
        atomic_bits = pool.position - before['consumed_bits']
        check(pool.state() == before, 'failed bulk read changed the pool')
        generate_error = expect_error(PoolExhausted, runner.generate, inputs, source=pool, steps=STEPS)
        check(len(pool.draws) == 2 and pool.position == 64, 'failed generation did not consume exactly two words')
    return dict(model_hashes_verified=list(hashes), native=native, external=external,
                two_word_pool=dict(single_read_error=atomic_error, single_read_consumed_bits=atomic_bits,
                                   generation_error=generate_error, generation_consumed_bits=pool.position))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, help='add live controls using the seven pinned local model files')
    parser.add_argument('--out', type=Path, help='write the statistical JSON to a fresh path instead of comparing it')
    args = parser.parse_args()
    if args.out is not None:
        forbidden = [RUN, ROOT / 'model'] + ([args.model.resolve()] if args.model else [])
        check(not any(args.out.resolve().is_relative_to(p) for p in forbidden), 'output inside a frozen input directory')
        check(not args.out.exists() and not args.out.is_symlink(), f'output exists: {args.out}; choose a fresh path')
    prompts, meta = frozen_inputs()
    payload = (json.dumps(statistics(prompts), indent=2, allow_nan=False) + '\n').encode('utf-8')
    if args.out is None:
        check(payload == RESULT.read_bytes(), f'recomputed bytes differ: {RESULT}')
        print(f'Verified statistical archive byte for byte: {RESULT.name}')
    if args.model is not None:
        print(json.dumps(model_controls(args.model.resolve(), meta), indent=2, allow_nan=False))
    if args.out is not None:
        with args.out.open('xb') as stream:
            stream.write(payload)
        print(f'Wrote {args.out}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(f'revision checks failed: {exc}')
