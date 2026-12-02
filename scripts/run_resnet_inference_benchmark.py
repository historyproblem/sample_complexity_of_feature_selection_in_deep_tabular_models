"""Run paired inference measurements from a YAML profile, each in a fresh process."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

import benchmark_resnet_deployment as benchmark


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/evaluation/resnet50_small4_inference.yaml'


def commands(profile, checkpoint, output):
    previous = set()
    plan = []
    for name, run in profile['runs'].items():
        if not isinstance(name, str) or not name or Path(name).name != name or name in ('.', '..'):
            raise ValueError(f'Invalid benchmark run name: {name!r}')
        options = [str(x) for x in [*profile['common_args'], *run['args']]]
        for option in options:
            if option.partition('=')[0] in ('--checkpoint', '--data', '--output', '--baseline'):
                raise ValueError(f'{name}: set shared paths and compare_to in the YAML profile')
        options += ['--checkpoint', str(checkpoint), '--data', str(profile['data']), '--output', str(output / name)]
        baseline = run.get('compare_to')
        if baseline is not None:
            if baseline not in previous:
                raise ValueError(f'{name}: baseline {baseline!r} must be an earlier run')
            options += ['--baseline', str(output / baseline / 'benchmark.json')]
        benchmark.parse_args(options)
        plan.append([sys.executable, str(ROOT / 'scripts/benchmark_resnet_deployment.py'), *options])
        previous.add(name)
    if not plan:
        raise ValueError('The profile must contain at least one benchmark run')
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--checkpoint', type=Path, help='Override the checkpoint for every run')
    parser.add_argument('--dry-run', action='store_true', help='Validate and print the plan without using the GPU or writing results')
    args = parser.parse_args(argv)
    profile = yaml.safe_load(args.config.read_text())
    checkpoint = args.checkpoint or Path(profile['checkpoint'])
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output = ROOT / profile['output_root'] / stamp
    plan = commands(profile, checkpoint, output)
    print(f'Checkpoint: {checkpoint}\nResults: {output}', flush=True)
    for command in plan:
        print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    if not (ROOT / checkpoint).is_file():
        parser.error(f'Missing recovered checkpoint: {checkpoint}. Use --checkpoint for another completed deployment.')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'profile.yaml').write_text(yaml.safe_dump({**profile, 'checkpoint': str(checkpoint)}, sort_keys=False))
    for command in plan:
        subprocess.run(command, cwd=ROOT, check=True)
    print(f'Results: {output}', flush=True)


if __name__ == '__main__':
    main()
