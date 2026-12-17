"""Replay the frozen 2026-11-15 decoder on CPU and write its first-step tables.

By default compare the recomputed JSON and three tables to the archived copies.
Use --model for a different local model directory, or pass both --json-out and
--tables-dir to write new result files. The replay does not measure latency.
"""
import argparse
from contextlib import ExitStack
from functools import partial
from hashlib import file_digest
from importlib.metadata import version
from itertools import count
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'data/engineering/run-20261115'
MANIFEST_SHA256 = 'c009a0681e2b50a8ce65d4ed08e9701e3beffb511dd60e8ccfce6e8a167b39e3'
SOURCES = ('raw', 'QRNG', 'CSPRNG')
ENTRIES = ('fixed', 'generate')
N, WIDTH, STEPS = 2000, 32, 24
MARGIN = 0.03

import numpy as np
from scipy.stats import binom


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def verify_inputs(model):
    manifest = RUN / 'manifest.json'
    check(sha256(manifest) == MANIFEST_SHA256, 'run manifest differs from the 25d2341 export')
    for name, digest in load(manifest).items():
        check(sha256(RUN / name) == digest, f'archive hash mismatch: {name}')
    meta = load(RUN / 'metadata.json')
    for name, digest in meta['model_hashes'].items():
        check(sha256(model / name) == digest, f'local model hash mismatch: {name}')
    return meta


def word_range(row):
    return [row['source_before']['draws'], row['source_after']['draws']]


def ledger_words(ledger, source, row, n):
    start, stop = word_range(row)
    words = ledger[source]['integers']
    check(0 <= start <= stop <= len(words) and stop - start == n,
          f'invalid {source} ledger window [{start}, {stop}) for {n} words')
    return np.asarray(words[start:stop], dtype='>u4')


def pool(words, name):
    from entropy_source import BitPool
    # The archived BitPool reads each word most-significant bit first.
    bits = np.unpackbits(words.astype('>u4', copy=False).view(np.uint8), bitorder='big')
    return BitPool(bits, width=WIDTH, name=name)


def distribution(ids, probs):
    from entropy_source import finite_probabilities
    top = int(np.argmax(probs))
    return dict(support=ids.tolist(), target_float=probs.tolist(),
                target_finite=finite_probabilities(probs, WIDTH).tolist(),
                top_index=top, top_token_id=int(ids[top]))


def capture_callback(runner, inputs, word, name, penalty=None):
    """Observe the scores inside the frozen external processor during generate()."""
    import hf_adapter as adapter
    original_filter = adapter.filtered_distribution
    original_processors = runner.model._get_logits_processor
    distributions, settings = [], []

    def observe_filter(*args, **kwargs):
        ids, probs = original_filter(*args, **kwargs)
        distributions.append(distribution(ids, probs))
        return ids, probs

    def observe_processors(*args, **kwargs):
        chain = original_processors(*args, **kwargs)
        settings.append(dict(repetition_penalty=kwargs['generation_config'].repetition_penalty,
                             processors=[type(item).__name__ for item in chain]))
        return chain

    with ExitStack() as stack:
        stack.enter_context(patch.object(adapter, 'filtered_distribution', observe_filter))
        stack.enter_context(patch.object(runner.model, '_get_logits_processor', observe_processors))
        if penalty is not None:
            config = partial(adapter.GenerationConfig, repetition_penalty=penalty)
            stack.enter_context(patch.object(adapter, 'GenerationConfig', config))
        runner.generate(inputs, source=pool(word, name), steps=1)
    check(len(distributions) == len(settings) == 1, 'expected one first-step callback and processor chain')
    return distributions[0] | settings[0]


def float_tv(left, right):
    # The supports can differ. Align masses by vocabulary ID before subtracting.
    a = dict(zip(left['support'], left['target_float']))
    b = dict(zip(right['support'], right['target_float']))
    return 0.5 * math.fsum(abs(a.get(i, 0.0) - b.get(i, 0.0)) for i in a.keys() | b.keys())


def calibration(target, top, wilson_bounds):
    q = np.asarray(target)
    k = np.arange(N + 1)
    delta = wilson_bounds - q[top]
    accepted = k[(delta[:, 0] >= -MARGIN) & (delta[:, 1] <= MARGIN)]
    check(accepted.size and np.all(np.diff(accepted) == 1), 'unexpected ideal pass-count range')
    chance = float(binom.pmf(accepted, N, q[top]).sum())
    # Each marginal count of the multinomial vector has a Binomial(N, mass) law.
    expected_tv = 0.5 * math.fsum(np.abs(k / N - mass) @ binom.pmf(k, N, mass) for mass in q)
    return dict(q_top=float(q[top]), accepted_counts_inclusive=[int(accepted[0]), int(accepted[-1])],
                pass_probability=chance, expected_empirical_tv=expected_tv)


def measure_target(target, entry, i, archived, windows, bounds):
    from engineering import fidelity
    ids, probs = np.asarray(target['support']), np.asarray(target['target_float'])
    metrics = ('counts', 'top_diff', 'top_difference_ci95_family', 'within_margin',
               'tv_empirical_finite', 'cdf_max_error')
    sources = {}
    for name in SOURCES:
        result = fidelity(ids, probs, pool(windows[i, name], name), i, n=N)
        if entry == 'fixed':
            # The replay pool is window-local. Its cursor origin is the only difference.
            for key in result.keys() - {'source_before', 'source_after'}:
                check(result[key] == archived[i, name][key], f'P{i} {name} archived {key} differs')
        sources[name] = {key: result[key] for key in metrics}
        sources[name]['top_count'] = result['counts'][target['top_index']]
    target['sources'] = sources
    target['ideal_iid'] = calibration(target['target_finite'], target['top_index'], bounds)


def first_steps(runner, inputs, ledger, archived, requests, windows):
    from engineering import wilson
    bounds = np.asarray([wilson(k, N) for k in range(N + 1)])
    prompts = []
    for i, encoded in enumerate(inputs):
        fixed = distribution(*runner.first_distribution(encoded))
        ref = next(r for r in requests if r['prompt_index'] == i and r['path'] != 'native')
        word = ledger_words(ledger, ref['path'], ref, STEPS)[:1]
        generated = capture_callback(runner, encoded, word, ref['path'])
        ablated = capture_callback(runner, encoded, word, ref['path'], penalty=1.0)
        check(generated['repetition_penalty'] == 1.1 and ablated['repetition_penalty'] == 1.0
              and generated['processors'] == ['RepetitionPenaltyLogitsProcessor', 'ExternalSamplingProcessor']
              and ablated['processors'] == ['ExternalSamplingProcessor'], f'P{i} unexpected processor chain')
        check(fixed['support'] == ablated['support'], f'P{i} ablation did not recover fixed support')
        for entry, target in zip(ENTRIES, (fixed, generated)):
            measure_target(target, entry, i, archived, windows, bounds)
        prompts.append(dict(prompt_index=i, ledger_word_ranges={s: word_range(archived[i, s]) for s in SOURCES},
                            fixed=fixed, generate=generated, penalty_one=ablated,
                            fixed_generate_float_tv=float_tv(fixed, generated),
                            fixed_penalty_one_float_tv=float_tv(fixed, ablated)))
    return prompts


def trace_from_word(target, word):
    from entropy_source import sample_indices
    j = int(sample_indices(target['target_float'], (int(word) + 0.5) / 2**WIDTH))
    return dict(token=target['support'][j], probability=target['target_float'][j],
                top_token=j == target['top_index'], candidates=len(target['support']))


def replay_requests(runner, inputs, prompts, requests, ledger):
    schedule = load(RUN / 'schedule.json')
    expected = {(i, r, path) for i in range(6) for r in range(4) for path in ('native', 'QRNG', 'CSPRNG')}
    check(len(schedule) == len(requests) == 72 and set(map(tuple, schedule)) == expected, 'incomplete schedule')
    records = []
    for order, old in enumerate(requests):
        i, repeat, name = schedule[order]
        check([old[k] for k in ('order', 'prompt_index', 'repeat', 'path')] == [order, i, repeat, name],
              f'request {order} differs from schedule')
        record = dict(order=order, prompt_index=i, repeat=repeat, path=name)
        if name == 'native':
            seed = 20261115 + repeat * 6 + i  # frozen engineering.run schedule
            generated = runner.generate(inputs[i], steps=STEPS, seed=seed)
            record['seed'] = seed
        else:
            words = ledger_words(ledger, name, old, STEPS)
            source = pool(words, name)
            generated = runner.generate(inputs[i], source=source, steps=STEPS)
            check(source.draws == words.tolist(), f'request {order} consumed different words')
            check(len(generated['trace']) == STEPS and generated['trace'] == old['trace'],
                  f'request {order} external trace differs')
            # A fresh one-token generate call, independent of the full replay and of the score probe.
            single = runner.generate(inputs[i], source=pool(words[:1], name), steps=1)
            first = trace_from_word(prompts[i]['generate'], words[0])
            check(single['trace'] == [first] == old['trace'][:1] and single['tokens'] == old['tokens'][:1],
                  f'request {order} independent first step differs')
            record.update(ledger_word_range=word_range(old), first_word=int(words[0]), trace_exact=True,
                          single_step_trace=single['trace'][0],
                          fixed_first_token=trace_from_word(prompts[i]['fixed'], words[0])['token'])
        check(len(generated['tokens']) == STEPS and generated['tokens'] == old['tokens'],
              f'request {order} output tokens differ')
        record['tokens'] = generated['tokens']
        records.append(record)
        if (order + 1) % 18 == 0:
            print(f'{order + 1}/72 archived request sequences verified', flush=True)
    return records


def descriptive_checks(prompts, windows, tokenizer):
    from entropy_source import sample_indices
    # Cross the six fixed distributions with the six existing windows of each source.
    cells = []
    passing_by_shift = [dict.fromkeys(SOURCES, 0) for _ in prompts]
    for prompt in prompts:
        i, fixed = prompt['prompt_index'], prompt['fixed']
        cdf = np.cumsum(fixed['target_finite'])
        cuts = np.rint(cdf * 2**WIDTH).astype(np.uint64)
        top = fixed['top_index']
        min_hits, max_hits = fixed['ideal_iid']['accepted_counts_inclusive']
        for w in range(len(prompts)):
            shift = (w - i) % len(prompts)
            errors = {}
            for name in SOURCES:
                words = np.sort(windows[w, name])
                cumulative_hits = np.searchsorted(words, cuts, side='left')
                hits = int(cumulative_hits[top]) - (int(cumulative_hits[top-1]) if top else 0)
                passing_by_shift[shift][name] += int(min_hits <= hits <= max_hits)
                errors[name] = float(np.max(np.abs(cumulative_hits / N - cdf)))
                if w == i:
                    check(abs(errors[name] - fixed['sources'][name]['cdf_max_error']) < 2e-13,
                          f'P{i} {name} crossover diagonal differs')
            cells.append(dict(prompt_index=i, window_prompt_index=w, cdf_max_error=errors))
    larger = sum(e['raw'] > max(e['QRNG'], e['CSPRNG']) for e in (c['cdf_max_error'] for c in cells))
    check(larger == 36, 'fixed-window crossover ordering differs')

    fixed = prompts[3]['fixed']
    top, ids, probs = fixed['top_index'], np.asarray(fixed['support']), np.asarray(fixed['target_float'])
    order = np.argsort(-probs, kind='stable')
    target_cdf = np.cumsum(fixed['target_finite'])[top-1:top+1]
    token = tokenizer.decode([int(ids[top])])
    p3 = dict(token_id=int(ids[top]), token_text=token, endpoint_token_ids=ids[top-1:top+1].tolist(),
              finite_cdf=target_cdf.tolist(), alternate_order='descending float probability, stable ties by ID', sources={})
    for name, row in fixed['sources'].items():
        counts = np.cumsum(row['counts'])[top-1:top+1]
        offsets = counts / N - target_cdf
        u = (windows[3, name].astype(float) + 0.5) / 2**WIDTH
        winners = ids[order][sample_indices(probs[order], u)]
        check(abs(np.diff(offsets)[0] - row['top_diff']) < 1e-14, 'P3 CDF endpoints do not recover top difference')
        p3['sources'][name] = dict(cumulative_counts=counts.tolist(), empirical_minus_finite_cdf=offsets.tolist(),
                                   endpoint_difference=float(np.diff(offsets)[0]), id_order_hits=row['top_count'],
                                   probability_order_hits=int(np.count_nonzero(winners == ids[top])))
    raw = p3['sources']['raw']
    check(token.strip() == 'Lily' and (raw['id_order_hits'], raw['probability_order_hits']) == (93, 164),
          'P3 Lily order diagnostic differs')
    crossover = dict(raw_larger_than_both=larger, cells=cells, passing_by_cyclic_shift=passing_by_shift,
                     shift_definition='Prompt i uses the original window (i + shift) modulo 6')
    return dict(fixed_window_crossover=crossover, p3_fixed_order=p3)


def summarize(prompts, requests):
    external = [r for r in requests if r['path'] != 'native']
    different = [sum(r['fixed_first_token'] != r['single_step_trace']['token'] for r in external
                     if r['prompt_index'] == i) for i in range(6)]
    residual = max(p['fixed_penalty_one_float_tv'] for p in prompts)
    identical = sum(p['fixed']['target_float'] == p['penalty_one']['target_float'] for p in prompts)
    check(len(external) == 48 and sum(different) == 16 and different[4] == 8, 'first-token disagreement differs')
    check(abs(residual - 3.5710742752e-6) < 1e-10 and identical == 0, 'ablation residual differs')
    result = dict(direct_forward_exact=len(prompts), request_sequences_exact=len(requests),
                  native_seeded_exact=len(requests)-len(external), external_traces_exact=len(external),
                  independent_first_traces_exact=len(external), fixed_first_token_disagreements=sum(different),
                  disagreements_by_prompt=different, penalty_one_supports_exact=len(prompts),
                  penalty_one_float_vectors_exact=identical, max_fixed_penalty_one_float_tv=residual)
    for entry, expected_counts, expected_mean in zip(ENTRIES, ((2, 4, 4), (2, 2, 3)), (4.5443, 2.9637)):
        targets = [p[entry] for p in prompts]
        passes = {s: [i for i, t in enumerate(targets) if t['sources'][s]['within_margin']] for s in SOURCES}
        errors = [{s: t['sources'][s]['cdf_max_error'] for s in SOURCES} for t in targets]
        larger = sum(e['raw'] > max(e['QRNG'], e['CSPRNG']) for e in errors)
        mean = sum(t['ideal_iid']['pass_probability'] for t in targets)
        check(tuple(map(len, passes.values())) == expected_counts and larger == 6 and round(mean, 4) == expected_mean,
              f'{entry} pass counts, CDF ordering or ideal calibration differs')
        result[entry] = dict(passing_prompts=passes, passing_counts={s: len(passes[s]) for s in SOURCES},
                             raw_larger_cdf_than_both=larger, ideal_expected_passing_prompts=mean)
    return result


def replay(model):
    meta = verify_inputs(model)
    # Import only after verifying the frozen modules; the export also has a live code/ directory.
    sys.path.insert(0, str(RUN / 'implementation'))
    import hf_adapter as adapter
    ledger = load(RUN / 'source_ledger.json')
    requests = [json.loads(line) for line in (RUN / 'requests.jsonl').read_text().splitlines()]
    archived = {(r['prompt_index'], r['source']): r for r in load(RUN / 'fidelity.json')}
    windows = {(i, s): ledger_words(ledger, s, archived[i, s], N) for i in range(6) for s in SOURCES}
    texts = load(RUN / 'prompts.json')['prompts'][:6]
    # The frozen runner computes a rate before returning. Give only its clock synthetic ticks
    # so its model, streamer and sampler run unchanged and never read a performance clock.
    with patch.object(adapter, 'time', SimpleNamespace(perf_counter=count().__next__)):
        runner = adapter.TransformersRunner(str(model), threads=meta['threads'])
        check(runner.model.device.type == 'cpu' and str(runner.model.dtype) == 'torch.float32', 'expected CPU float32')
        inputs = [runner.encode(text) for text in texts]
        prompts = first_steps(runner, inputs, ledger, archived, requests, windows)
        print('Six fixed targets, generation callbacks and penalty ablations captured', flush=True)
        records = replay_requests(runner, inputs, prompts, requests, ledger)
        diagnostics = descriptive_checks(prompts, windows, runner.tokenizer)
    settings = {k: meta[k] for k in ('device', 'dtype', 'attention', 'threads', 'interop_threads', 'temperature',
                                      'top_p', 'width', 'steps', 'repeats', 'draws_per_prompt')}
    modules = ('engineering.py', 'entropy_source.py', 'hf_adapter.py')
    archive = dict(revision='25d2341', run='data/engineering/run-20261115', manifest_sha256=MANIFEST_SHA256,
                   implementation_hashes={name: meta['code_hashes'][name] for name in modules},
                   model='Qwen2.5-0.5B-Instruct', model_hashes=meta['model_hashes'],
                   dependencies={p: version(p) for p in meta['dependencies']}, archived_dependencies=meta['dependencies'])
    analysis = dict(sources=list(SOURCES), fixed='Original first_distribution target',
                    generate='Post hoc first generate callback, same original fidelity words in both entries',
                    ledger_word_ranges='Zero-based, half-open draw offsets in source_ledger.json',
                    sampler='32-bit midpoint inverse CDF in ascending vocabulary ID order',
                    cdf_max_error='Maximum absolute difference between empirical and finite target CDFs',
                    tv_empirical_finite='Half the sum of absolute differences between empirical and finite target masses',
                    interval='Wilson bounds with Bonferroni adjustment across six prompts per source, minus finite q_top',
                    family_alpha=0.05, family_size=6, margin=MARGIN, difference_units='probability',
                    ideal_iid='Independent uniform 32-bit words with binomial marginal counts at finite target masses',
                    full_external_trace_reference='All fields at every step compared to requests.jsonl by order',
                    native_seed='20261115 + 6 * repeat + prompt_index')
    return dict(archive=archive, settings=settings, analysis=analysis, summary=summarize(prompts, records),
                prompts=prompts, requests=records, **diagnostics)


def tabular(columns, headers, rows):
    lines = [r'\begin{tabular}{@{}' + columns + r'@{}}', r'\toprule', *headers, r'\midrule']
    lines.extend(' & '.join(row) + r' \\' for row in rows)
    return '\n'.join([*lines, r'\bottomrule', r'\end{tabular}', ''])


def tables(prompts):
    cdf, intervals, ideal = [], [], []
    for p in prompts:
        label = f"P{p['prompt_index']}"
        targets = [p[e] for e in ENTRIES]
        cdf.append([label, *(str(len(t['support'])) for t in targets),
                    *(f"{t['sources'][s]['cdf_max_error']:.4f}" for t in targets for s in SOURCES)])
        for s in SOURCES:
            row = [label, s]
            for t in targets:
                source = t['sources'][s]
                lo, hi = source['top_difference_ci95_family']
                row.extend([f"${100 * source['top_diff']:+.2f}$", f'$[{100 * lo:+.2f}, {100 * hi:+.2f}]$'])
            intervals.append(row)
        row = [label]
        for t in targets:
            a = t['ideal_iid']
            row.extend([f"{a['q_top']:.4f}", f"{100 * a['pass_probability']:.1f}", f"{a['expected_empirical_tv']:.4f}"])
        ideal.append(row)
    cdf_header = [
        r' & \multicolumn{2}{c}{候选数} & \multicolumn{3}{c}{固定前向的最大 CDF 偏差}'
        r' & \multicolumn{3}{c}{生成首步的最大 CDF 偏差} \\',
        r'\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(l){7-9}',
        r'提示 & 固定 & 生成 & raw & QRNG & CSPRNG & raw & QRNG & CSPRNG \\',
    ]
    interval_header = [
        r' & & \multicolumn{2}{c}{固定前向（百分点）} & \multicolumn{2}{c}{生成首步（百分点）} \\',
        r'\cmidrule(lr){3-4}\cmidrule(l){5-6}',
        r'提示 & 随机源 & $\Delta$ & 校正区间 & $\Delta$ & 校正区间 \\',
    ]
    ideal_header = [
        r' & \multicolumn{3}{c}{固定前向} & \multicolumn{3}{c}{生成首步} \\',
        r'\cmidrule(lr){2-4}\cmidrule(l){5-7}',
        r'提示 & $q_{\rm top}$ & 达标率（\%） & $E[\widehat{\mathrm{TV}}]$'
        r' & $q_{\rm top}$ & 达标率（\%） & $E[\widehat{\mathrm{TV}}]$ \\',
    ]
    return {'cdf': tabular('lrrrrrrrr', cdf_header, cdf), 'intervals': tabular('llrcrc', interval_header, intervals),
            'calibration': tabular('lrrrrrr', ideal_header, ideal)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT / 'model/qwen2.5-0.5b-instruct',
                        help='local directory containing the seven pinned model files')
    parser.add_argument('--json-out', type=Path, help='new JSON file, used together with --tables-dir')
    parser.add_argument('--tables-dir', type=Path, help='directory for three new tables, used with --json-out')
    args = parser.parse_args()
    if (args.json_out is None) != (args.tables_dir is None):
        parser.error('specify both --json-out and --tables-dir to write a new copy')
    model = args.model.resolve()
    verify_only = args.json_out is None
    json_path = args.json_out or ROOT / 'data/engineering/decoder-replay-20261123.json'
    table_dir = args.tables_dir or ROOT / 'paper/generated/decoder'
    paths = {'json': json_path, **{k: table_dir / f'{k}.tex' for k in ('cdf', 'intervals', 'calibration')}}
    check(len({p.resolve() for p in paths.values()}) == len(paths), 'output paths overlap')
    for path in paths.values():
        if verify_only:
            check(path.is_file(), f'missing archived result: {path}')
        else:
            check(not any(path.resolve().is_relative_to(root) for root in (RUN, model)), f'output inside input: {path}')
            check(not path.exists() and not path.is_symlink(), f'output exists: {path}; choose new output paths')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                      HF_HUB_DISABLE_PROGRESS_BARS='1')
    report = replay(model)
    contents = {'json': json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + '\n', **tables(report['prompts'])}
    if verify_only:
        for key, path in paths.items():
            check(path.read_bytes() == contents[key].encode('utf-8'), f'replayed result differs: {path}')
        print('Verified all 72 token sequences, the decoder replay JSON and all three tables.')
        return
    created = []
    try:
        for key, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x', encoding='utf-8') as stream:
                created.append(path)
                stream.write(contents[key])
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    for path in paths.values():
        print(path)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(f'replay failed: {exc}')
