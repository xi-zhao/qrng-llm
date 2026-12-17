"""Offline, non-overwriting engineering experiments and artifact verification.

Run from any directory. All models are local; no quantum API is called.
See ENGINEERING_PROTOCOL.md for the analysis fixed before this run.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import norm

from entropy_source import BitPool, SystemRandomSource, finite_probabilities, sample_indices, PoolExhausted
from replay_archive import verify_measurements

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / 'data/engineering/run-20261115'
EVIDENCE = ('entropy.json', 'transfer_grid.json', 'transfer_summary.json', 'sequences.json',
            'reextract/reextract.json', 'reextract/qsample_results.json',
            'reextract/toeplitz_seed_bits.npy', 'reextract/extracted_bits.npy',
            'ea/ea_non_iid_raw.txt')


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def load(path):
    return json.loads(Path(path).read_text())


def raw_bits(path):
    raw = load(path)
    strings = [s for task in raw['tasks'] for s in task['memory']]
    if not strings or any(len(s) != 35 or set(s) - {'0', '1'} for s in strings):
        raise ValueError('expected complete 35-bit shot records')
    return np.frombuffer(''.join(strings).encode('ascii'), dtype=np.uint8) - ord('0')


def extract(raw, seed, n_in=7000, m_out=4416):
    """Same Toeplitz map as phase1_reextract, evaluated by convolution."""
    seed = np.asarray(seed)
    raw = np.asarray(raw)
    if seed.shape != (n_in + m_out - 1,) or not np.isin(seed, (0, 1)).all():
        raise ValueError('invalid Toeplitz seed')
    if raw.ndim != 1 or not np.isin(raw, (0, 1)).all() or raw.size % n_in:
        raise ValueError('raw bits must contain complete binary blocks')
    values = fftconvolve(raw.reshape(-1, n_in).astype(np.float64),
                         seed[None, :].astype(np.float64), axes=1)
    selected = values[:, n_in - 1:n_in - 1 + m_out]
    error = float(np.max(np.abs(selected - np.rint(selected))))
    if error >= 1e-6:
        raise ArithmeticError('convolution rounding uncertainty exceeds checked tolerance')
    return (np.rint(selected).astype(np.int64) & 1).reshape(-1).astype(np.int8), error


def wilson(count, n, family=6, alpha=0.05):
    z = norm.ppf(1 - alpha / (2 * family))
    p = count / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0, center - radius)), float(min(1, center + radius))]


def fidelity(support, probs, source, prompt_index, n=2000):
    before = source.state()
    integers = source.take_uint(n)
    u = (integers.astype(float) + 0.5) / (1 << source.width)
    indices = sample_indices(probs, u)
    counts = np.bincount(indices, minlength=len(probs))
    empirical = counts / n
    target = finite_probabilities(probs, source.width)
    top = int(np.argmax(probs))
    ci = np.asarray(wilson(int(counts[top]), n)) - target[top]
    diff = float(empirical[top] - target[top])
    return dict(prompt_index=prompt_index, source=source.name, n=n, width=source.width,
                support=support.tolist(), target_float=probs.tolist(), target_finite=target.tolist(),
                counts=counts.tolist(), top_index=top, top_target=float(target[top]), top_diff=diff,
                top_difference_ci95_family=ci.tolist(), margin=0.03,
                within_margin=bool(ci[0] >= -0.03 and ci[1] <= 0.03),
                tv_empirical_finite=float(0.5 * np.abs(empirical - target).sum()),
                tv_finite_float=float(0.5 * np.abs(target - probs).sum()),
                cdf_max_error=float(np.max(np.abs(np.cumsum(empirical - target)))),
                source_before=before, source_after=source.state())


def performance_summary(rows):
    summary = {}
    for name in ('native', 'CSPRNG', 'QRNG'):
        group = [r for r in rows if r['path'] == name]
        latencies = np.array([r['seconds'] for r in group])
        summary[name] = dict(requests=len(group), tokens=sum(len(r['tokens']) for r in group),
                             total_seconds=float(latencies.sum()), median_seconds=float(np.median(latencies)),
                             p95_seconds=float(np.percentile(latencies, 95)),
                             median_ttft_seconds=float(np.median([r['ttft_seconds'] for r in group])),
                             aggregate_tokens_per_second=sum(len(r['tokens']) for r in group) / float(latencies.sum()))
        if name != 'native':
            summary[name]['sampler_fraction'] = sum(r['sampler_seconds'] for r in group) / latencies.sum()
            summary[name]['bits_per_token'] = sum(r['source_after']['consumed_bits'] - r['source_before']['consumed_bits'] for r in group) / summary[name]['tokens']
    pairs = {}
    for r in rows:
        pairs.setdefault((r['prompt_index'], r['repeat']), {})[r['path']] = r['seconds']
    rng = np.random.default_rng(20261115)
    for numerator, denominator in (('QRNG', 'CSPRNG'), ('CSPRNG', 'native'), ('QRNG', 'native')):
        ratio = np.array([p[numerator] / p[denominator] for p in pairs.values()])
        sims = rng.choice(ratio, size=(10000, len(ratio)), replace=True).mean(1)
        summary[f'{numerator}/{denominator}'] = dict(mean_paired_latency_ratio=float(ratio.mean()),
                                                  ci95=np.quantile(sims, [.025, .975]).tolist(), blocks=len(ratio))
    return summary


def run(args):
    from hf_adapter import TransformersRunner
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f'{out} exists; choose a new output directory')
    evidence = args.evidence.resolve()
    # Validate inputs before creating the output directory.
    for name in EVIDENCE:
        if not (evidence / name).is_file():
            raise FileNotFoundError(evidence / name)
    if not args.prompts.is_file():
        raise FileNotFoundError(args.prompts)
    out.mkdir(parents=True)
    start_all = time.perf_counter()
    for name in EVIDENCE:
        dst = out / 'evidence' / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(evidence / name, dst)
    (out / 'implementation').mkdir()
    for name in ('entropy_source.py', 'hf_adapter.py', 'engineering.py'):
        shutil.copy2(ROOT / 'code' / name, out / 'implementation' / name)
    shutil.copy2(ROOT / 'ENGINEERING_PROTOCOL.md', out / 'protocol.md')
    shutil.copy2(args.prompts.resolve(), out / 'prompts.json')
    metadata = dict(started_utc=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                    processor=subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip() if platform.system() == 'Darwin' else platform.processor(),
                    backend='Transformers generate + supported LogitsProcessor', device='cpu', dtype='float32',
                    threads=4, interop_threads=1, attention='sdpa', width=32, temperature=1.0, top_p=0.9,
                    steps=24, repeats=4, prompt_indices=list(range(6)), draws_per_prompt=2000,
                    dependencies={p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'torch', 'transformers', 'tokenizers', 'safetensors')},
                    input_hashes={'raw': sha(ROOT / 'data/qz03_qrng_raw.json'), 'prompts': sha(out / 'prompts.json'),
                                  'protocol': sha(out / 'protocol.md')},
                    code_hashes={p.name: sha(p) for p in (ROOT / 'code').glob('*.py')},
                    model_hashes={p.name: sha(p) for p in args.model.iterdir() if p.is_file()})
    dump(out / 'metadata.json', metadata)
    t = time.perf_counter()
    raw = raw_bits(ROOT / 'data/qz03_qrng_raw.json')
    raw_read = time.perf_counter() - t
    seed = np.load(out / 'evidence/reextract/toeplitz_seed_bits.npy', allow_pickle=False)
    t = time.perf_counter()
    ext, error = extract(raw, seed)
    extraction_seconds = time.perf_counter() - t
    archived = np.load(out / 'evidence/reextract/extracted_bits.npy', allow_pickle=False)
    if not np.array_equal(ext, archived):
        raise AssertionError('replayed extraction differs from archived phase-1 output')
    np.save(out / 'extracted_bits.npy', ext)
    t = time.perf_counter()
    qrng = BitPool.from_npy(out / 'extracted_bits.npy')
    pool_load_seconds = time.perf_counter() - t
    sources = {'raw': BitPool(raw, name='raw'), 'QRNG': qrng, 'CSPRNG': SystemRandomSource()}
    preparation = dict(raw_read_seconds=raw_read, extraction_seconds=extraction_seconds,
                       pool_load_seconds=pool_load_seconds, convolution_rounding_error=error,
                       matches_archived_output=True, raw_bits=len(raw), extracted_bits=len(ext))
    dump(out / 'preparation.json', preparation)
    prompts = load(out / 'prompts.json')['prompts'][:6]
    runner = TransformersRunner(args.model)
    t = time.perf_counter()
    inputs = [runner.encode(p) for p in prompts]
    preparation.update(model_load_seconds=runner.load_seconds, encoding_seconds=time.perf_counter() - t)
    dump(out / 'preparation.json', preparation)
    print(f'model loaded; extraction matched {len(ext)} archived bits', flush=True)
    quality = []
    for i, encoded in enumerate(inputs):
        support, probs = runner.first_distribution(encoded)
        for source in sources.values():
            quality.append(fidelity(support, probs, source, i))
        print(f'fidelity prompt {i}: {len(support)} candidates', flush=True)
    dump(out / 'fidelity.json', quality)
    warmups = []
    for path in ('native', 'CSPRNG', 'QRNG'):
        r = runner.generate(inputs[0], source=sources.get(path), seed=20261115)
        r['path'] = path
        warmups.append(r)
    dump(out / 'warmups.json', warmups)
    rng = np.random.default_rng(20261115)
    schedule = [(i, repeat, str(path)) for repeat in range(4) for i in range(6)
                for path in rng.permutation(['native', 'CSPRNG', 'QRNG'])]
    dump(out / 'schedule.json', schedule)
    rows = []
    with (out / 'requests.jsonl').open('x') as stream:
        for order, (i, repeat, path) in enumerate(schedule):
            r = runner.generate(inputs[i], source=sources.get(path), seed=20261115 + repeat * 6 + i)
            r.update(prompt_index=i, repeat=repeat, path=path, order=order)
            stream.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            rows.append(r)
            print(f'request {order + 1}/{len(schedule)} {path}: {r["seconds"]:.3f}s', flush=True)
    tiny = BitPool(np.zeros(32, dtype=np.uint8))
    tiny.uniform()
    before = tiny.state()
    try:
        tiny.uniform()
    except PoolExhausted as exc:
        exhaustion = dict(raised=True, unchanged=tiny.state() == before, message=str(exc))
    else:
        raise AssertionError('exhaustion did not raise')
    ledger = {name: dict(state=s.state(), integers=s.draws) for name, s in sources.items()}
    dump(out / 'source_ledger.json', ledger)
    summary = dict(performance=performance_summary(rows), quality_within_margin={name: sum(r['within_margin'] for r in quality if r['source'] == name) for name in sources},
                   extraction=preparation, exhaustion=exhaustion, final_sources={k: s.state() for k, s in sources.items()},
                   total_run_seconds=time.perf_counter() - start_all)
    if summary['final_sources']['QRNG']['consumed_bits'] != 403200:
        raise AssertionError('quantum bit budget did not match the fixed protocol')
    dump(out / 'summary.json', summary)
    manifest = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    dump(out / 'manifest.json', manifest)
    print(f'COMPLETE {out}', flush=True)


def verify(directory):
    manifest = load(directory / 'manifest.json')
    for name, digest in manifest.items():
        if sha(directory / name) != digest:
            raise AssertionError(f'artifact hash mismatch: {name}')
    metadata = load(directory / 'metadata.json')
    raw_path = ROOT / 'data/qz03_qrng_raw.json'
    verify_measurements(raw_path, metadata['input_hashes']['raw'])
    raw = raw_bits(raw_path)
    seed = np.load(directory / 'evidence/reextract/toeplitz_seed_bits.npy', allow_pickle=False)
    replayed, _ = extract(raw, seed)
    if not np.array_equal(replayed, np.load(directory / 'extracted_bits.npy', allow_pickle=False)):
        raise AssertionError('extracted pool does not match the raw data and seed')
    ledger = load(directory / 'source_ledger.json')
    raw_draws = ledger['raw']['integers']
    if BitPool(raw, name='raw').take_uint(len(raw_draws)).tolist() != raw_draws:
        raise AssertionError('raw draw ledger does not match source bits')
    pool = BitPool.from_npy(directory / 'extracted_bits.npy')
    qrng_draws = ledger['QRNG']['integers']
    if pool.take_uint(len(qrng_draws)).tolist() != qrng_draws:
        raise AssertionError('QRNG draw ledger does not match archived bits')
    for r in load(directory / 'fidelity.json'):
        offset = r['source_before']['draws']
        integers = np.array(ledger[r['source']]['integers'][offset:offset + r['n']], dtype=np.uint64)
        indices = sample_indices(r['target_float'], (integers.astype(float) + 0.5) / (1 << r['width']))
        counts = np.bincount(indices, minlength=len(r['counts'])).tolist()
        if counts != r['counts']:
            raise AssertionError('fidelity counts do not match draw ledger')
    rows = [json.loads(line) for line in (directory / 'requests.jsonl').read_text().splitlines()]
    if len(rows) != 72 or performance_summary(rows) != load(directory / 'summary.json')['performance']:
        raise AssertionError('performance summary does not match per-request records')
    print(f'VERIFIED {len(manifest)} file hashes, draw ledger, 18 fidelity rows and 72 request summaries')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    experiment = commands.add_parser('run')
    experiment.add_argument('--output', type=Path, default=DEFAULT_RUN)
    experiment.add_argument('--evidence', type=Path, default=DEFAULT_RUN / 'evidence')
    experiment.add_argument('--prompts', type=Path, default=DEFAULT_RUN / 'prompts.json')
    experiment.add_argument('--model', type=Path, default=ROOT / 'model/qwen2.5-0.5b-instruct')
    check = commands.add_parser('verify')
    check.add_argument('--run', type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    if args.command == 'run':
        run(args)
    else:
        verify(args.run.resolve())


if __name__ == '__main__':
    main()
