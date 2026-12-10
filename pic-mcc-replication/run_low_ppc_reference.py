"""Repeat a frozen label reference with target 10 and resampling threshold 15."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import time

import tomli
from run_prediction_suite import HERE, atomic_json, execute

DEST = HERE / 'reference-suite-10-15'


def prepare(index):
    source = HERE / 'configs' / f'reference_sample{index}_ppc400_20ps.toml'
    original = tomli.loads(source.read_text())
    name = f'reference_sample{index}_ppc10_nmax15_20ps'
    config = HERE / 'configs' / f'{name}.toml'
    text = source.read_text()
    for key, value in (('ntarget', 10), ('nmax', 15)):
        text, count = re.subn(rf'^{key} = .*$', f'{key} = {value}', text, flags=re.M)
        if count != 1:
            raise ValueError(f'Expected exactly one {key} setting')
    revised = tomli.loads(text)
    expected = {**original, 'ntarget': 10, 'nmax': 15}
    assert revised == expected, 'Only the two PPC settings may differ from the reference'
    assert revised['init_files']['method'] == 'noiseless'
    assert revised['replication']['verify_initial_charge']
    for key in ('ne_file', 'q_file'):
        if not (config.parent / revised['init_files'][key]).resolve().is_file():
            raise FileNotFoundError(revised['init_files'][key])
    if config.exists():
        if config.read_text() != text:
            raise ValueError(f'Existing configuration differs: {config}')
    else:
        config.write_text(text)
    manifest_path = HERE / 'inputs' / f'restormer_newfiles_20261128_sample{index}' / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    label = next(r for r in manifest['runs'] if r['variant'] == 'label')
    return dict(sample_index=index, run_name=name, ppc=10, nmax=15,
        config=str(config), reference_config=str(source),
        source_manifest=str(manifest_path), label_sha256=label['sha256'],
        source_run=manifest['source_run'], initialization='noiseless, same as reference',
        final_only=True, memory_budget_GiB=100,
        changed_parameters={'ntarget': [original['ntarget'], 10], 'nmax': [original['nmax'], 15]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    record = prepare(args.index)
    DEST.mkdir(exist_ok=True)
    name = record['run_name']
    if (HERE / 'runs' / name).exists() or (HERE / f'{name}.log').exists():
        raise FileExistsError(f'Refusing to overwrite existing run {name}')
    atomic_json(DEST / f'{name}-plan.json', record)
    status_path = DEST / f'{name}.json'
    atomic_json(status_path, dict(**record, status='queued', supervisor_pid=os.getpid()))
    if args.prepare_only:
        print(json.dumps(record, indent=2), flush=True)
        return
    while True:
        available = next(float(s.split()[1])/1024**2 for s in Path('/proc/meminfo').read_text().splitlines()
                         if s.startswith('MemAvailable:'))
        if available >= 70:
            break
        atomic_json(status_path, dict(**record, status='waiting_memory', available_GiB=available,
            supervisor_pid=os.getpid(), updated_unix=time.time()))
        time.sleep(30)
    if shutil.disk_usage(HERE).free < 3*2**30:
        raise RuntimeError('Less than 3 GiB disk space available for final fields')
    result = execute(record, DEST)
    atomic_json(status_path, {**record, **result})
    if not result['status'].startswith('complete'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
