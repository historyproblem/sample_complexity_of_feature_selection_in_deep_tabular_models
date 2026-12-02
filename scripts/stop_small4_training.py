"""Stop only the confirmed small4 launcher at the PID supplied by the user."""
import argparse
import os
from pathlib import Path
import select
import signal
import sys

from diagnose_pruning_runtime import PROC, small4_argv


TARGET_PID = 142087


def training_parent(path, root):
    try:
        if path.stat().st_uid != os.getuid() or not (path / 'cwd').samefile(root):
            return None
        if (path / 'comm').read_text().strip() == 'pt_data_worker':
            return None
        argv = os.fsdecode((path / 'cmdline').read_bytes()).rstrip('\0').split('\0')
        if small4_argv(argv):
            for line in (path / 'status').read_text().splitlines():
                if line.startswith('PPid:'):
                    return int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass
    return None


def stop_target(root):
    path = PROC / str(TARGET_PID)
    if not path.exists():
        print(f'PID {TARGET_PID} is absent. No signal sent.', flush=True)
        return
    if not hasattr(os, 'pidfd_open') or not hasattr(signal, 'pidfd_send_signal'):
        raise SystemExit('This Python lacks Linux pidfd support. No signal sent.')
    try:
        descriptor = os.pidfd_open(TARGET_PID)
    except ProcessLookupError:
        print(f'PID {TARGET_PID} already exited.', flush=True)
        return
    try:
        poll = select.poll()
        poll.register(descriptor, select.POLLIN)
        if poll.poll(0):
            print(f'PID {TARGET_PID} already exited.', flush=True)
            return
        parent = training_parent(path, root)
        if parent is None or training_parent(PROC / str(parent), root) is not None:
            raise SystemExit(f'PID {TARGET_PID} does not match your small4 training launcher in this clone. No signal sent.')
        try:
            signal.pidfd_send_signal(descriptor, signal.SIGTERM)
        except ProcessLookupError:
            print(f'PID {TARGET_PID} already exited.', flush=True)
            return
        print(f'Sent SIGTERM to small4 PID {TARGET_PID}. Waiting for exit.', flush=True)
        if not poll.poll(180_000):
            raise SystemExit(f'PID {TARGET_PID} is still exiting. No further signal sent.')
        print(f'Confirmed exit of PID {TARGET_PID}.', flush=True)
    finally:
        os.close(descriptor)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before-benchmark', action='store_true', help='Check for other active small4 launchers after stopping the target')
    args = parser.parse_args(argv)
    if not sys.platform.startswith('linux') or not (PROC / 'self/status').is_file():
        raise SystemExit('Run from the training repository on the Linux server.')
    root = Path.cwd()
    stop_target(root)
    if args.before_benchmark:
        for path in PROC.iterdir():
            if path.name.isdecimal() and training_parent(path, root) is not None:
                raise SystemExit(f'Active small4 PID {path.name} detected. No signal sent to it. Checkout and benchmark cancelled.')


if __name__ == '__main__':
    main()
