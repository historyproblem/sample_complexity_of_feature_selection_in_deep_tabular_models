"""Paired, disposable train/validation and cold/warm inference probes for the two pruning branches."""
from __future__ import annotations

import argparse
import csv
from copy import copy
from itertools import islice
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace


IDENTITY_FIELDS = ('state_sha256', 'config_sha256', 'checkpoint_sha256', 'train_indices_sha256',
                   'eval_indices_sha256', 'batch', 'workers', 'optimizer_steps', 'test_like_state_sha256')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def cases(family, mode, warmup, compile_graph):
    if mode == 'warmup':
        engine = 'compile' if compile_graph else 'eager'
        return [(f'{engine}_warm{n}', 8, False, compile_graph, n) for n in (0, warmup)]
    if family == 'resnet':
        return [('contiguous', None, False, False, 0), ('channels_last', None, True, False, 0)]
    return [('cpu12', 12, False, False, 0), ('cpu8', 8, False, False, 0)]


def resolve_stage(args, phase):
    if args.config:
        return args.config.resolve(), args.checkpoint.resolve()
    if args.family == 'resnet':
        sub = 'search/shared_search/training' if phase == 'search' else 'recovery/inherited/training'
    else:
        sub = 'cycle_0' if phase == 'search' else 'final'
    matches = sorted((args.run_root / sub).glob('*/config_resolved.yaml'))
    if len(matches) != 1:
        raise ValueError(f'Expected one {sub} stage config in {args.run_root}, found {len(matches)}. '
                         'Select a completed stage or pass --config and --checkpoint explicitly.')
    config = matches[0].resolve()
    checkpoint = config.parent / 'checkpoints/best.pt'
    if args.family == 'resnet' and phase == 'recovery' and (args.mode == 'official' or not checkpoint.is_file()):
        checkpoint = args.run_root / 'recovery/inherited/deployment.pt'
    if args.family == 'resnet' and phase == 'search' and not checkpoint.is_file():
        checkpoint = args.run_root / 'search/selected_checkpoint.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return config, checkpoint.resolve()


def dataset_pair(spec, cfg, official=False):
    import torch
    from hydra.utils import instantiate
    from torch.utils.data import Subset
    if spec['family'] == 'mobilenet':
        loaders = instantiate(cfg.dataloaders, path_to_data=spec['data'], include_test=official,
                              num_workers=0, batch_size=spec['batch'])
        evaluation = loaders.test_dataloader if official else loaders.valid_dataloader
        return loaders.train_dataloader.dataset, evaluation.dataset
    from torchvision.datasets import CIFAR10
    from net_complexity.data.dataloaders import _build_cifar_transforms
    aug, valid = _build_cifar_transforms()
    if official:
        return None, CIFAR10(spec['data'], train=False, transform=valid, download=False)
    # Use the same train-only torchvision adapter as the deployment benchmark.
    from benchmark_resnet_deployment import CIFAR10Train
    ds = CIFAR10Train(spec['data'], train=True, transform=aug, download=False)
    evaluation = copy(ds)
    evaluation.transform = valid
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(int(cfg.dataloaders.seed))).tolist()
    cut = len(ds) - int(len(ds) * cfg.dataloaders.train_val_ratio[1])
    return Subset(ds, order[:cut]), Subset(evaluation, order[cut:])


def load_model(cfg, spec):
    import torch
    from hydra.utils import instantiate
    from net_complexity.training import engine
    from net_complexity.models.channel_pruning import build_structurally_pruned_model_from_config
    pruning = cfg.get('channel_pruning', {})
    physical = bool(pruning.get('enabled', True) and pruning.get('structural', False))
    if physical != (spec['phase'] == 'recovery'):
        raise ValueError('Stage does not match the saved structural pruning config')
    model = build_structurally_pruned_model_from_config(cfg, pruning) if physical else instantiate(cfg.model)
    cp = Path(spec['checkpoint'])
    payload = torch.load(cp, map_location='cpu', weights_only=True)
    if payload.get('artifact_type') == 'physical_ungated':
        from net_complexity.training.pruning_measurement import state_hash
        if not physical or payload['pruning_mask'] != cfg.channel_pruning.mask:
            raise ValueError('Recovery mask mismatch')
        model.load_state_dict(payload['model_state_dict'], strict=True)
        if state_hash(model.state_dict()) != payload['model_state_hash']:
            raise ValueError('Frozen weights differ')
        return model, {'model_state_hash': payload['model_state_hash']}, 'physical_deployment'
    del payload
    restored = engine._load_model_checkpoint_for_evaluation(model, cp, device='cpu')
    return model, restored, 'stage_checkpoint'


def validate_official(cfg, spec, source, payload):
    cp = Path(spec['checkpoint'])
    if spec['family'] == 'resnet':
        branch = json.loads((cp.parent/'branch_state.json').read_text())
        if (source != 'physical_deployment' or cp.name != 'deployment.pt' or
                branch['model_state_hash'] != payload['model_state_hash'] or
                branch['status'] not in {'completed', 'infeasible'} or branch['ledger']['search_epochs_consumed'] != 60 or
                branch['ledger']['global_training_epoch'] != 150 or branch['final_training_epochs_executed'] != 90 or
                branch['selection_policy'] != 'best_validation_accuracy'):
            raise ValueError('Official test requires the final validation-selected 60+90 deployment')
    else:
        stage = Path(spec['config']).parent
        summary = json.loads((stage/'summary.json').read_text())
        with (stage/'history.csv').open() as stream:
            epochs = [int(r['epoch']) for r in csv.DictReader(stream)]
        if (source != 'stage_checkpoint' or cp.resolve() != (stage/'checkpoints/best.pt').resolve() or
                epochs != list(range(1, 16)) or int(cfg.training_arguments.num_epochs) != 15 or
                int(summary['best_valid']['epoch']) != int(payload['epoch'])):
            raise ValueError('Official test requires the final validation-selected 15-epoch recovery best.pt')


def channels_last_collate(samples):
    import torch
    from torch.utils.data import default_collate
    x, y = default_collate(samples)
    return x.contiguous(memory_format=torch.channels_last), y


def worker(spec):
    # Imports use the actual training branch selected by --code-root.
    root = Path(spec['code_root'])
    sys.path[:0] = [str(root / 'src'), str(root / 'scripts')]
    import numpy as np
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader, Subset
    from net_complexity.training import engine
    from net_complexity.training.pruning_measurement import state_hash

    def seed():
        random.seed(spec['seed'])
        np.random.seed(spec['seed'])
        torch.manual_seed(spec['seed'])

    def sync():
        torch.cuda.synchronize(device)

    def timed(fn):
        sync()
        start = perf_counter()
        result = fn()
        sync()
        return perf_counter() - start, result

    def phase_window(data, run, compute_metrics, full_batch_count):
        # Synchronize only at the first completed batch and the end of the window.
        first = None
        def batches():
            nonlocal first
            for index, batch_data in enumerate(data):
                yield batch_data
                if index == 0:
                    sync()
                    first = perf_counter() - start

        sync()
        start = perf_counter()
        run(batches())
        sync()
        loop_seconds = perf_counter() - start
        metric_seconds, values = timed(compute_metrics)
        if first is None or len(data) < 2:
            raise ValueError('An epoch timing window needs at least two batches')
        steady = (loop_seconds - first) / (len(data) - 1)
        timing = {'first_s': first, 'steady_batch_s': steady, 'metric_reduction_s': metric_seconds,
                  'measured_s': loop_seconds + metric_seconds, 'batches': len(data),
                  'full_batches': full_batch_count, 'projected_epoch_s': first + steady * (full_batch_count - 1) + metric_seconds}
        return timing, values

    def loader(dataset, count, train=False, offset=0, final_workload=False):
        # Same actual samples and deterministic order across treatments, separate train/validation splits.
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(spec['seed'])).tolist()
        if spec['official']:
            chosen = list(range(len(dataset)))
        elif final_workload:
            chosen = (indices * ((10000 + len(indices) - 1) // len(indices)))[:10000]
        elif not count:
            chosen = indices
        else:
            end = (offset + count) * batch
            if end > len(dataset):
                raise ValueError('Timing window exceeds the available split')
            chosen = indices[offset * batch:end]
        return DataLoader(Subset(dataset, chosen), batch_size=batch, num_workers=workers,
                          shuffle=False, drop_last=train, pin_memory=pin,
                          collate_fn=channels_last_collate if spec['channels_last'] else None,
                          generator=torch.Generator().manual_seed(spec['seed']))

    def evaluate(net, data, metric_name='valid'):
        metrics = engine.prepare_metrics(instantiate(cfg.metrics))
        meter = getattr(metrics, metric_name + '_metrics')
        engine.evaluate(net, data, meter, str(device), 1, stage=metric_name)
        values = meter.compute()
        return {k: float(v) for k, v in values.items() if k.endswith(('accuracy', 'ce_loss')) and np.isscalar(v)}

    def final_evaluation(data):
        if spec['family'] == 'resnet':
            from evaluate_pruning_test import evaluate_fixed
            scores, _ = evaluate_fixed(model, data, str(device), job='phase_benchmark',
                                       expected_examples=len(data.dataset), log_batches=False)
            return {'accuracy': scores['accuracy'], 'ce_loss': scores['ce_loss']}
        return evaluate(model, data, 'test')

    device = torch.device('cuda:0')
    if not Path(engine.__file__).resolve().is_relative_to(root / 'src'):
        raise RuntimeError(f'Engine imported from the wrong checkout: {engine.__file__}')
    if spec['threads'] is not None:
        torch.set_num_threads(spec['threads'])
    if not torch.cuda.is_available():
        raise ValueError('CUDA unavailable in this interpreter')
    seed()
    cfg = OmegaConf.load(spec['config'])
    task = str(cfg.dataloaders.taskname).lower()
    if task != ('cifar10' if spec['family'] == 'resnet' else 'tinyimagenet200'):
        raise ValueError(f'Wrong dataset {task} for {spec["family"]}')
    batch = spec['batch'] or int(cfg.dataloaders.batch_size)
    workers = int(cfg.dataloaders.num_workers) if spec['workers'] is None else spec['workers']
    requested_pin = cfg.dataloaders.get('pin_memory')
    pin = requested_pin is not False
    spec['batch'] = batch
    model, payload, source = load_model(cfg, spec)
    if spec['official']:
        validate_official(cfg, spec, source, payload)
    train_set, val_set = dataset_pair(spec, cfg, spec['official'])
    seed()
    initial_hash = state_hash(model.state_dict())
    model.eval().to(device, memory_format=torch.channels_last if spec['channels_last'] else torch.contiguous_format)
    report = {'phase': spec['phase'], 'case': spec['case'], 'source': source, 'state_sha256': initial_hash,
              'config_sha256': digest(Path(spec['config'])), 'checkpoint_sha256': spec['checkpoint_sha256'],
              'split': 'official_test' if spec['official'] else 'train_partition_validation',
              'cudnn_benchmark': torch.backends.cudnn.benchmark, 'cudnn_tf32': torch.backends.cudnn.allow_tf32,
              'device': str(device), 'device_name': torch.cuda.get_device_name(device),
              'torch': str(torch.__version__), 'cuda': torch.version.cuda, 'threads': torch.get_num_threads(),
              'interop': torch.get_num_interop_threads(), 'batch': batch, 'workers': workers,
              'parameters': sum(p.numel() for p in model.parameters()), 'warmup': spec['warmup'], 'seed': spec['seed']}
    steps = spec['batches']
    valid = loader(val_set, steps)
    report['eval_indices_sha256'] = hashlib.sha256(np.asarray(valid.dataset.indices, dtype='<i8').tobytes()).hexdigest()
    if spec['official']:
        report['official_test_s'], report['official_metrics'] = timed(lambda: final_evaluation(valid))
    elif spec['mode'] == 'warmup':
        # No model forward before the timed first call in each new process. Compiling only
        # forward preserves the wrapper, registered module names and the project's metrics.
        backbone = model.backbone.eval()
        original_forward = backbone.forward
        sync()
        started = perf_counter()
        if spec['compiled']:
            backbone.forward = torch.compile(original_forward, mode='reduce-overhead', dynamic=False)
        wrap = perf_counter() - started if spec['compiled'] else 0.0

        def run_eval(batches, meter):
            engine.evaluate(model, batches, meter, str(device), 1, stage='valid')

        warm_s = 0.0
        if spec['warmup']:
            warm = loader(val_set, spec['warmup'], offset=steps)
            warm_meter = engine.prepare_metrics(instantiate(cfg.metrics)).valid_metrics
            warm_s, _ = timed(lambda: run_eval(warm, warm_meter))
        meter = engine.prepare_metrics(instantiate(cfg.metrics)).valid_metrics

        def first_request():
            stream = iter(valid)
            run_eval(islice(stream, 1), meter)
            return stream

        def finish(stream):
            run_eval(stream, meter)
            return meter.compute()

        first_s, stream = timed(first_request)
        later_s, values = timed(lambda: finish(stream))
        report['validation_accuracy'] = float(values['valid_accuracy'])

        @torch.inference_mode()
        def logits():
            return torch.cat([backbone(x.to(device)).float().cpu() for x, _ in valid])

        candidate = logits()
        backbone.forward = original_forward
        ref = logits()
        if not torch.isfinite(candidate).all() or not torch.isfinite(ref).all():
            raise ValueError('Non-finite warmup comparison logits')
        report.update(wrapper_s=wrap, warmup_s=warm_s, first_batch_s=first_s,
                      later_s=later_s, useful_s=first_s+later_s, total_s=wrap+warm_s+first_s+later_s,
                      max_abs_logit_drift=float((ref-candidate).abs().max()),
                      top1_disagreements=int((candidate.argmax(1) != ref.argmax(1)).sum()), eval_images=len(candidate))
    else:
        seed()
        train = loader(train_set, steps, train=True)
        optimizer, _ = engine._build_optimizer(cfg, model)
        if 'optimizer_state_dict' in payload:
            optimizer.load_state_dict(payload['optimizer_state_dict'])
        report['optimizer'] = 'restored' if 'optimizer_state_dict' in payload else 'fresh'
        report['train_indices_sha256'] = hashlib.sha256(np.asarray(train.dataset.indices, dtype='<i8').tobytes()).hexdigest()
        report['phase_lambda'] = float(model.lambda_coef)
        metrics = engine.prepare_metrics(instantiate(cfg.metrics))
        ledger = {'optimizer_updates': 0, 'consumed_training_examples': 0}
        def training(batches):
            engine.train_epoch(model, optimizer, SimpleNamespace(train_dataloader=batches), metrics,
                               str(device), 1, training_ledger=ledger)

        def validation(batches):
            engine.evaluate(model, batches, metrics.valid_metrics, str(device), 1, stage='valid')

        train_timing, train_metrics = phase_window(train, training, metrics.train_metrics.compute, len(train_set) // batch)
        val_timing, val_metrics = phase_window(valid, validation, metrics.valid_metrics.compute,
                                               (len(val_set) + batch - 1) // batch)
        report.update(train_timing=train_timing, validation_timing=val_timing,
                      train_s=train_timing['measured_s'], validation_s=val_timing['measured_s'],
                      train_validation_s=train_timing['measured_s'] + val_timing['measured_s'],
                      train_ce=float(train_metrics['train_ce_loss']), train_images=ledger['consumed_training_examples'],
                      optimizer_steps=ledger['optimizer_updates'], eval_images=len(valid.dataset),
                      validation_metrics={k: float(v) for k, v in val_metrics.items()
                                          if k in ('valid_accuracy', 'valid_ce_loss')})
        if ledger['optimizer_updates'] != len(train) or not np.isfinite(report['train_ce']):
            raise ValueError('Incomplete training probe')
        if spec['phase'] == 'recovery':
            # The train window changed its disposable copy. Reload the selected frozen weights
            # before measuring the final evaluator; never report its performance on the updated copy.
            del model, optimizer, payload, metrics
            frozen_spec = dict(spec, checkpoint=spec['final_checkpoint'])
            model, frozen_payload, frozen_source = load_model(cfg, frozen_spec)
            del frozen_payload
            frozen_hash = state_hash(model.state_dict())
            model.eval().to(device, memory_format=torch.channels_last if spec['channels_last'] else torch.contiguous_format)
            final_loader = loader(val_set, steps, final_workload=spec['full_test_workload'])
            report['test_like_images'] = len(final_loader.dataset)
            report['test_like_source'] = frozen_source
            report['test_like_state_sha256'] = frozen_hash
            report['test_like_s'], report['test_like_metrics'] = timed(lambda: final_evaluation(final_loader))
            if state_hash(model.state_dict()) != frozen_hash:
                raise ValueError('Frozen final evaluator modified weights or BN')
    if spec['mode'] == 'warmup' or spec['official']:
        if state_hash(model.state_dict()) != initial_hash:
            raise ValueError('Frozen evaluation changed model state')
    return report


def summarize(rows, mode):
    groups = {}
    for r in rows:
        groups.setdefault((r['phase'], r['case']), []).append(r)
    fields = {
        'phases': ('train_s', 'validation_s', 'train_validation_s', 'test_like_s'),
        'warmup': ('wrapper_s', 'warmup_s', 'first_batch_s', 'later_s', 'useful_s', 'total_s'),
        'official': ('official_test_s',),
    }[mode]
    result = {}
    for (phase, case), records in groups.items():
        times = {key: median(r[key] for r in records) for key in fields if key in records[0]}
        result[f'{phase}/{case}'] = {'repeats': len(records), **times}
    return result


def phase_projection(rows, family):
    """Project from per-stage batch rates; include one measured final-evaluator pass."""
    budgets = {'search': 60, 'recovery': 90} if family == 'resnet' else {'search': 30, 'recovery': 15}
    baseline, candidate = ('contiguous', 'channels_last') if family == 'resnet' else ('cpu12', 'cpu8')
    by_case = {}
    for name in (baseline, candidate):
        estimate = {}
        for phase, epochs in budgets.items():
            stage = [r for r in rows if r['case'] == name and r['phase'] == phase]
            if stage:
                seconds = median(r['train_timing']['projected_epoch_s'] + r['validation_timing']['projected_epoch_s']
                                 for r in stage)
                estimate[phase] = {'epochs': epochs, 'projected_epoch_s': seconds, 'projected_stage_s': epochs * seconds}
                if phase == 'recovery' and all(r['test_like_images'] == 10000 for r in stage):
                    estimate['one_final_evaluation_s'] = median(r['test_like_s'] for r in stage)
        if set(budgets) <= estimate.keys() and 'one_final_evaluation_s' in estimate:
            estimate['projected_total_s'] = sum(estimate[k]['projected_stage_s'] for k in budgets) + estimate['one_final_evaluation_s']
        by_case[name] = estimate
    report = {'by_runtime': by_case,
              'scope': 'Estimate from sampled train/validation batches and one 10000-image validation replay of the final evaluator. Excludes checkpoint IO, mask selection/export, calibration and unmeasured stages.'}
    if 'projected_total_s' in by_case[baseline] and 'projected_total_s' in by_case[candidate]:
        original = by_case[baseline]['projected_total_s']
        changed = by_case[candidate]['projected_total_s']
        report.update(projected_saved_seconds=original - changed, projected_percent_time_saved=100 * (1 - changed / original))
    return report


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=['resnet', 'mobilenet'], required=True)
    p.add_argument('--mode', choices=['phases', 'warmup', 'official'], default='phases')
    p.add_argument('--stage', choices=['search', 'recovery', 'both'], default='both')
    p.add_argument('--code-root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--run-root', type=Path, help='ResNet <profile>/internal or MobileNet cyclic run root')
    p.add_argument('--config', type=Path, help='Explicit resolved config for one stage')
    p.add_argument('--checkpoint', type=Path, help='Actual weights for that config')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='New results directory')
    p.add_argument('--batch-size', type=int, help='Defaults to training config; override for a labelled sensitivity probe')
    p.add_argument('--batches', type=int, default=12, help='Batches per measured split. 0 = full splits for phases.')
    p.add_argument('--full-test-workload', action='store_true', help='Time 10000 validation-sourced images through the final evaluator, including its fixed overhead')
    p.add_argument('--workers', type=int, help='Use saved loader count by default')
    p.add_argument('--repeats', type=int, default=4)
    p.add_argument('--warmup', type=int, default=8)
    p.add_argument('--compiled-warmup', action='store_true', help='Use torch.compile for both warmup arms; default is eager')
    p.add_argument('--runtime', choices=['baseline', 'candidate'], help='Fixed runtime for the official test')
    args = p.parse_args(argv)
    if not (args.code_root / 'src/net_complexity/training/engine.py').is_file():
        p.error('Choose the training branch with --code-root')
    if (args.config and args.stage == 'both') or bool(args.config) == bool(args.run_root):
        p.error('Use --run-root, or use --config and --checkpoint with a single stage')
    if bool(args.checkpoint) != bool(args.config):
        p.error('An explicit stage requires both --config and --checkpoint')
    invalid_workers = args.workers is not None and args.workers < 0
    invalid_batch = args.batch_size is not None and args.batch_size < 1
    if args.batches < 0 or args.batches == 1 or min(args.repeats, args.warmup) < 1 or invalid_workers or invalid_batch:
        p.error('Invalid batch count, repeats, workers, warmup or batch size')
    if (args.mode == 'warmup' and (args.batches < 2 or args.stage == 'both')) or (args.compiled_warmup and args.mode != 'warmup'):
        p.error('Warmup needs one stage and at least two batches; --compiled-warmup is warmup-only')
    if (args.mode == 'official' and (not args.runtime or args.stage != 'recovery')) or (args.runtime and args.mode != 'official'):
        p.error('Official test needs a locked --runtime and --stage recovery')
    return args


def run_trial(spec, output):
    env = os.environ.copy()
    if spec['threads'] is not None:
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            env[name] = str(spec['threads'])
    command = [sys.executable, str(Path(__file__).resolve()), '--worker', str(output)]
    with tempfile.TemporaryDirectory(prefix='phase_compile_') as cache:
        if spec['compiled']:
            env.update(TORCHINDUCTOR_CACHE_DIR=cache + '/inductor', TRITON_CACHE_DIR=cache + '/triton')
        subprocess.run(command, input=json.dumps(spec), text=True, env=env, check=True)
    return json.loads(output.read_text())


def main(argv=None):
    args = arguments(argv)
    phases = ['search', 'recovery'] if args.stage == 'both' else [args.stage]
    paths = {phase: resolve_stage(args, phase) for phase in phases}
    for cfg, cp in paths.values():
        if not cfg.is_file() or not cp.is_file():
            raise FileNotFoundError(f'Missing config or weights: {cfg}, {cp}')
    args.output.mkdir(parents=True, exist_ok=False)
    revision_file = args.code_root / '.benchmark-source-revision'
    revision = (revision_file.read_text().strip() if revision_file.is_file() else
                subprocess.check_output(['git', '-C', str(args.code_root), 'rev-parse', 'HEAD'], text=True).strip())
    report = {'status': 'running', 'mode': args.mode, 'family': args.family, 'recipe_files': {},
              'rows': [], 'summary': {}, 'source_revision': revision,
              'script_sha256': digest(Path(__file__)), 'arguments': sys.argv[1:]}
    variants = cases(args.family, args.mode, args.warmup, args.compiled_warmup)
    if args.mode == 'official':
        variants = [variants[1] if args.runtime == 'candidate' else variants[0]]
    out = args.output / 'results.json'
    try:
        for phase, (cfg, cp) in paths.items():
            final_cp = cp
            if args.family == 'resnet' and phase == 'recovery' and args.run_root is not None:
                final_cp = (args.run_root / 'recovery/inherited/deployment.pt').resolve()
            pinned_files = {path: digest(path) for path in {cfg, cp, final_cp}}
            ident = pinned_files[cfg], pinned_files[cp]
            report['recipe_files'][phase] = {'config': str(cfg), 'checkpoint': str(cp),
                                             'config_sha256': ident[0], 'checkpoint_sha256': ident[1],
                                             'final_checkpoint': str(final_cp), 'final_checkpoint_sha256': pinned_files[final_cp]}
            for i in range(1 if args.mode == 'official' else args.repeats):
                paired = []
                for name, threads, layout, compiled, warm in (variants if i % 2 == 0 else reversed(variants)):
                    spec = dict(family=args.family, mode=args.mode, phase=phase, case=name, code_root=str(args.code_root.resolve()),
                                config=str(cfg), checkpoint=str(cp), checkpoint_sha256=ident[1], final_checkpoint=str(final_cp),
                                data=str(args.data.resolve()), batch=args.batch_size, workers=args.workers,
                                threads=threads, channels_last=layout, compiled=compiled, warmup=warm,
                                seed=42, batches=args.batches, official=args.mode == 'official', full_test_workload=args.full_test_workload)
                    path = args.output / f'{phase}-{i+1}-{name}.json'
                    print(f'{phase} {i + 1}: {name}', flush=True)
                    row = run_trial(spec, path)
                    if paired and any(row.get(k) != paired[0].get(k) for k in IDENTITY_FIELDS):
                        raise ValueError('Trial identity mismatch across configurations')
                    paired.append(row)
                    report['rows'].append(row)
                    report['summary'] = summarize(report['rows'], args.mode)
                    write(out, report)
            if any(digest(path) != value for path, value in pinned_files.items()):
                raise ValueError('Checkpoint/config changed during benchmark. Use completed stages or an immutable copy.')
        if args.mode == 'warmup':
            report['warmup_comparison'] = {}
            for execution in ('eager', 'compile'):
                cold = report['summary'].get(f'{args.stage}/{execution}_warm0')
                if cold:
                    warm = report['summary'][f'{args.stage}/{execution}_warm{args.warmup}']
                    report['warmup_comparison'][execution] = {
                        'first_batch_speedup': cold['first_batch_s'] / warm['first_batch_s'],
                        'net_seconds_saved_including_setup_and_warmup': cold['total_s'] - warm['total_s'],
                        'net_speedup_including_setup_and_warmup': cold['total_s'] / warm['total_s'],
                    }
        if args.mode == 'phases':
            base, changed = [variant[0] for variant in variants]
            report['speedup_by_phase'] = {}
            for phase in phases:
                left = report['summary'][f'{phase}/{base}']
                right = report['summary'][f'{phase}/{changed}']
                report['speedup_by_phase'][phase] = {field: left[field] / right[field]
                                                      for field in left if field.endswith('_s')}
            report['projection'] = phase_projection(report['rows'], args.family)
        report['status'] = 'completed'
    except BaseException as exc:
        report.update(status='failed_or_interrupted', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write(out, report)
    for key in ('summary', 'speedup_by_phase', 'projection', 'warmup_comparison'):
        if key in report:
            print(key, json.dumps(report[key], indent=2), flush=True)
    print(out, flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        write(Path(sys.argv[2]), worker(json.load(sys.stdin)))
    else:
        main()
