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


@pytest.fixture
def server(tmp_path, monkeypatch):
    proc, repo = tmp_path / 'proc', tmp_path / 'repo'
    (proc / 'self').mkdir(parents=True)
    (proc / 'self/status').touch()
    repo.mkdir()
    monkeypatch.chdir(repo)
    monkeypatch.setattr(stop, 'PROC', proc)
    monkeypatch.setattr(stop.sys, 'platform', 'linux')
    opened, sent = [], []
    monkeypatch.setattr(stop.os, 'pidfd_open', lambda pid: opened.append(pid) or 73, raising=False)
    monkeypatch.setattr(stop.signal, 'pidfd_send_signal', lambda fd, sig: sent.append((fd, sig)), raising=False)
    monkeypatch.setattr(stop.os, 'close', lambda fd: None)
    return proc, repo, opened, sent


def poll_results(monkeypatch, *results):
    events = iter(results)
    class Poll:
        def register(self, fd, flags):
            assert fd == 73
        def poll(self, delay):
            return next(events)
    monkeypatch.setattr(stop.select, 'poll', Poll)


def test_stop_only_targets_requested_pid_even_with_other_launchers(server, monkeypatch):
    proc, repo, opened, sent = server
    process(proc, 142087, repo)
    process(proc, 142099, repo)
    poll_results(monkeypatch, [], [(73, 1)])
    stop.main([])
    assert opened == [142087] and sent == [(73, signal.SIGTERM)]


def test_missing_pid_does_not_substitute_another_training(server):
    proc, repo, opened, sent = server
    process(proc, 142099, repo)
    stop.main([])
    with pytest.raises(SystemExit, match='142099'):
        stop.main(['--before-benchmark'])
    assert opened == sent == []


@pytest.mark.parametrize('kind', ['different_command', 'worker', 'other_checkout', 'child'])
def test_unexpected_identity_is_never_signalled(server, monkeypatch, kind):
    proc, repo, opened, sent = server
    process(proc, 630, repo)
    path = process(proc, 142087, repo.parent if kind == 'other_checkout' else repo,
                   comm='pt_data_worker' if kind == 'worker' else 'python', parent=630 if kind=='child' else 1)
    if kind == 'different_command':
        (path / 'cmdline').write_bytes(b'python\0another.py\0')
    poll_results(monkeypatch, [])
    with pytest.raises(SystemExit, match='does not match'):
        stop.main([])
    assert opened == [142087] and not sent


def test_timeout_never_sends_second_signal(server, monkeypatch):
    proc, repo, _, sent = server
    process(proc, 142087, repo)
    poll_results(monkeypatch, [], [])
    with pytest.raises(SystemExit, match='still exiting'):
        stop.main([])
    assert sent == [(73, signal.SIGTERM)]
