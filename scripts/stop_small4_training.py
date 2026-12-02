"""Stop this user's active small4 launchers in the current Linux repository."""
from pathlib import Path
import errno
import os
import signal
import sys
import time

from diagnose_pruning_runtime import PROC, read, small4_argv, stat


def training_parent(path, root):
    try:
        if path.stat().st_uid != os.getuid() or not (path / 'cwd').samefile(root):
            return None
        if read(path / 'comm') == 'pt_data_worker':
            return None
        argv = os.fsdecode((path / 'cmdline').read_bytes()).rstrip('\0').split('\0')
        if not small4_argv(argv):
            return None
        status = (path / 'status').read_text().splitlines()
        parent = next((int(line.split()[1]) for line in status if line.startswith('PPid:')), None)
        if parent is None:
            return None
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    info = stat(path)
    if info is not None and info['state'] not in ('Z', 'X'):
        return parent, info['start']
    return None


def launchers(root):
    matches = {}
    for path in PROC.iterdir():
        if path.name.isdecimal():
            identity = training_parent(path, root)
            if identity is not None:
                matches[int(path.name)] = identity
    return {pid: start for pid, (parent, start) in matches.items() if parent not in matches}


def request_stop(pid, start, root):
    descriptor = None
    try:
        if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
            try:
                descriptor = os.pidfd_open(pid)
            except OSError as exc:
                if exc.errno not in (errno.ENOSYS, errno.EINVAL):
                    raise
        current = training_parent(PROC / str(pid), root)
        if current is None or current[1] != start:
            return
        if descriptor is None:
            os.kill(pid, signal.SIGTERM)
        else:
            signal.pidfd_send_signal(descriptor, signal.SIGTERM)
        print(f'Sent SIGTERM to small4 launcher PID {pid}', flush=True)
    except ProcessLookupError:
        pass
    finally:
        if descriptor is not None:
            os.close(descriptor)


def main():
    if not sys.platform.startswith('linux') or not (PROC / 'self/status').is_file():
        raise SystemExit('Run from the training repository on the Linux server.')
    root = Path.cwd()
    targets = launchers(root)
    for pid, start in targets.items():
        request_stop(pid, start, root)
    deadline = time.monotonic() + 180
    while True:
        survivors = []
        for pid, start in targets.items():
            info = stat(PROC / str(pid))
            if info and info['start'] == start and info['state'] not in ('Z', 'X'):
                survivors.append(pid)
        if not survivors:
            break
        if time.monotonic() >= deadline:
            raise SystemExit(f'Small4 is still exiting: {survivors}. Checkout and benchmark cancelled.')
        time.sleep(1)
    if launchers(root):
        raise SystemExit('Another small4 launcher appeared. Checkout and benchmark cancelled.')
    print('Small4 launchers stopped.' if targets else 'No active small4 launcher found in this clone.', flush=True)


if __name__ == '__main__':
    main()
