"""Build the paper's offline replay supplement from the frozen project files."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
RAW_NAME = 'data/qz03_qrng_raw.json'
ORIGINAL_SHA256 = '421d5499a5e1fcb2c3f0fe5afe1891d603df1ea3a7a49d2d88232a8645c7a5c3'
SUPPLEMENT_SHA256 = '476709f5f93fd1ceb000070e3a79133ef0d9cb6d2e1842aa5574829132e1b5f4'
RUN = 'data/engineering/run-20261115'
ANALYSIS = 'data/engineering/analysis-20261115'


def verify_measurements(path, expected_original_hash):
    """Accept the recorded export or its byte-pinned, identifier-free edition for this batch."""
    digest = sha256(path.read_bytes()).hexdigest()
    if digest == expected_original_hash:
        return
    if (expected_original_hash, digest) != (ORIGINAL_SHA256, SUPPLEMENT_SHA256):
        raise ValueError(f'measurement export hash mismatch: {path}')


def measurements_for_readers():
    original = (ROOT / RAW_NAME).read_bytes()
    if sha256(original).hexdigest() != ORIGINAL_SHA256:
        raise ValueError('expected the original QZ03 export when building the supplement')
    raw = json.loads(original)
    fields = ('created_at', 'started_at', 'completed_at', 'cost', 'currency',
              'readout_correction_applied', 'memory')
    export = {'qpu': raw['qpu'], 'circuit': raw['circuit'],
              'tasks': [{key: task[key] for key in fields} for task in raw['tasks']]}
    data = (json.dumps(export, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    if sha256(data).hexdigest() != SUPPLEMENT_SHA256:
        raise ValueError('unexpected supplement measurement bytes')
    return data


def build(output):
    files = {RAW_NAME: measurements_for_readers(),
             'README.md': (ROOT / 'paper/replay-readme.md').read_bytes()}
    for manifest_dir, base in ((RUN, RUN), (ANALYSIS, '')):
        manifest_name = f'{manifest_dir}/manifest.json'
        files[manifest_name] = (ROOT / manifest_name).read_bytes()
        for name, expected in json.loads(files[manifest_name]).items():
            relative = (Path(base) / name).as_posix()
            data = (ROOT / relative).read_bytes()
            if sha256(data).hexdigest() != expected:
                raise ValueError(f'archived file hash mismatch: {relative}')
            files[relative] = data
    for name in ('requirements.txt', 'requirements-engineering.txt',
                 'code/replay_archive.py', 'code/engineering.py', 'code/entropy_source.py',
                 'code/hf_adapter.py', 'code/replay_decoder.py', 'code/revision_checks.py',
                 'code/plot_decoder_bias.py', 'code/paper_results.py', 'code/nist_sts.py',
                 'data/engineering/decoder-replay-20261123.json',
                 'data/engineering/revision-checks-20261124.json',
                 'paper/main.tex', 'paper/figures/decode_bias.pdf', 'paper/figures/decode_bias.png',
                 'paper/generated/decoder/cdf.tex', 'paper/generated/decoder/intervals.tex',
                 'paper/generated/decoder/calibration.tex'):
        files[name] = (ROOT / name).read_bytes()
    files['SHA256SUMS'] = ''.join(f'{sha256(files[name]).hexdigest()}  {name}\n'
                                  for name in sorted(files)).encode()
    with output.open('xb') as target:
        try:
            with ZipFile(target, 'w') as archive:
                for name, data in sorted(files.items()):
                    entry = ZipInfo(name, date_time=(2026, 11, 24, 0, 0, 0))
                    entry.create_system = 3
                    entry.external_attr = 0o100644 << 16
                    archive.writestr(entry, data, compress_type=ZIP_DEFLATED)
        except BaseException:
            output.unlink(missing_ok=True)
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new ZIP file')
    build(parser.parse_args().output)
