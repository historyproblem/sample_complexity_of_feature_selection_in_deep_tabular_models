"""Exercise the shared settings, independent outputs and baseline pairings of the server profile."""
from pathlib import Path
import sys

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_resnet_inference_benchmark as runner


def test_server_profile_uses_one_checkpoint_and_matching_eager_runs(tmp_path):
    profile = yaml.safe_load(runner.DEFAULT_CONFIG.read_text())
    checkpoint = Path('alternate/inherited/deployment.pt')
    runs = {}
    for cmd in runner.commands(profile, checkpoint, tmp_path):
        options = runner.benchmark.parse_args(cmd[2:])
        assert options.checkpoint == checkpoint and options.data == Path('data')
        assert options.precision == 'fp32' and options.quality_samples == 0
        assert options.device == 'cuda' and options.output.parent == tmp_path
        runs[options.output.name] = options
    assert list(runs) == ['eager_b1', 'eager_b128', 'channels_last_b1', 'channels_last_b128', 'compiled_b1']
    for name, cfg in runs.items():
        batch, = cfg.batch_sizes
        assert cfg.workers == (0 if batch == 1 else 2)
        if name.startswith('eager'):
            assert cfg.baseline is None
        else:
            assert cfg.baseline == runs[f'eager_b{batch}'].output / 'benchmark.json'
    assert runs['compiled_b1'].compile and runs['compiled_b1'].compile_mode == 'reduce-overhead'
    assert runs['channels_last_b1'].channels_last and runs['channels_last_b128'].channels_last
    assert not list(tmp_path.iterdir())


def test_missing_comparison_is_reported_before_execution(tmp_path):
    profile = yaml.safe_load(runner.DEFAULT_CONFIG.read_text())
    profile['runs']['eager_b1']['compare_to'] = 'future'
    with pytest.raises(ValueError, match='earlier run'):
        runner.commands(profile, Path('deployment.pt'), tmp_path)
