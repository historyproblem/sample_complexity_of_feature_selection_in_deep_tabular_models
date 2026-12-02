"""Checks for paired treatments, validation-only projection and the saved checkpoint layout."""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import benchmark_pruning_phases as bench


def test_warmup_changes_only_the_number_of_extra_batches():
    for compiled in (False, True):
        cold, warm = bench.cases('mobilenet', 'warmup', 8, compiled)
        assert cold[1:4] == warm[1:4] == (8, False, compiled)
        assert (cold[-1], warm[-1]) == (0, 8)


def test_projection_counts_validation_every_epoch_and_test_once():
    rows = []
    for case, scale in [('contiguous', 1), ('channels_last', 0.5)]:
        for phase in ('search', 'recovery'):
            row = dict(case=case, phase=phase, train_timing={'projected_epoch_s': 20 * scale},
                       validation_timing={'projected_epoch_s': 10 * scale})
            if phase == 'recovery':
                row.update(test_like_images=10000, test_like_s=6 * scale)
            rows.append(row)
    projection = bench.phase_projection(rows, 'resnet')
    assert projection['by_runtime']['contiguous']['projected_total_s'] == 150 * (20 + 10) + 6
    assert projection['projected_percent_time_saved'] == pytest.approx(50)
    partial = bench.phase_projection([r for r in rows if r['phase'] == 'search'], 'resnet')
    assert 'projected_saved_seconds' not in partial


def test_official_resnet_resolves_final_deployment(tmp_path):
    stage = tmp_path / 'recovery/inherited/training/id'
    (stage / 'checkpoints').mkdir(parents=True)
    (stage / 'config_resolved.yaml').touch()
    (stage / 'checkpoints/best.pt').touch()
    deployment = tmp_path / 'recovery/inherited/deployment.pt'
    deployment.touch()
    args = SimpleNamespace(family='resnet', mode='official', config=None, run_root=tmp_path)
    assert bench.resolve_stage(args, 'recovery') == (stage / 'config_resolved.yaml', deployment)
