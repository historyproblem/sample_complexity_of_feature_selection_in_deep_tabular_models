from pathlib import Path
import signal
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import stop_small4_training as stop


def process(proc, pid, cwd, *, parent=1, config='stochastic_st_inheritance_small4.yaml', comm='python', extra=()):
    p = proc / str(pid)
    p.mkdir()
    (p / 'cwd').symlink_to(cwd)
    (p / 'comm').write_text(comm)
    (p / 'status').write_text(f'PPid:\t{parent}\n')
    fields = ['S'] + ['0'] * 19
    fields[19] = str(pid + 100)
    (p / 'stat').write_text(f'{pid} ({comm}) ' + ' '.join(fields))
    (p / 'cmdline').write_bytes(b'\0'.join(a.encode() for a in (
        'python3', '-u', 'scripts/run_stochastic_st_inheritance4.py', '--config', config, *extra)))
    return p


def test_scope_workers_wrong_checkout_and_pid_reuse(tmp_path, monkeypatch):
    proc, repo, other = (tmp_path / n for n in ('proc', 'repo', 'other'))
    for path in (proc, repo, other):
        path.mkdir()
    p = process(proc, 501, repo)
    process(proc, 502, repo, parent=501)
    process(proc, 503, repo, comm='pt_data_worker')
    process(proc, 504, other)
    process(proc, 505, repo, config='another.yaml')
    process(proc, 506, repo, extra=('--stage', 'test'))
    process(proc, 507, repo, extra=('--dry-run',))
    monkeypatch.setattr(stop, 'PROC', proc)
    monkeypatch.delattr(stop.os, 'pidfd_open', raising=False)
    sent = []
    monkeypatch.setattr(stop.os, 'kill', lambda pid, sig: sent.append((pid, sig)))
    assert stop.launchers(repo) == {501: 601}
    stop.request_stop(501, 602, repo)
    assert not sent
    stop.request_stop(501, 601, repo)
    assert sent == [(501, signal.SIGTERM)]
    (p / 'cmdline').write_bytes(b'python\0another.py\0')
    stop.request_stop(501, 601, repo)
    assert len(sent) == 1


def test_wait_blocks_checkout_if_target_still_exists(tmp_path, monkeypatch):
    (tmp_path / 'self').mkdir()
    (tmp_path / 'self/status').touch()
    monkeypatch.setattr(stop, 'PROC', tmp_path)
    monkeypatch.setattr(stop.sys, 'platform', 'linux')
    monkeypatch.setattr(stop, 'launchers', lambda _: {100: 200})
    monkeypatch.setattr(stop, 'request_stop', lambda *args: None)
    monkeypatch.setattr(stop, 'stat', lambda _: {'start': 200, 'state': 'S'})
    readings = iter([1, 200])
    monkeypatch.setattr(stop.time, 'monotonic', lambda: next(readings))
    with pytest.raises(SystemExit, match='still exiting'):
        stop.main()
