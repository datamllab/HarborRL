"""Single-manager, append-only Hub records. Call append under the manager lock."""
from __future__ import annotations

import json
import os

from harborrl.trajectories.native import encode


def records(path):
    try:
        stream = path.open('rb')
    except FileNotFoundError:
        return
    with stream:
        for number, line in enumerate(stream, 1):
            # Even a damaged final line could be the only evidence of a lease.
            if not line.endswith(b'\n'):
                raise ValueError(f'incomplete Hub journal record at {path.name}:{number}')
            yield json.loads(line)


class HubJournal:
    def __init__(self):
        self.uncertain = False

    def append(self, path, record):
        if self.uncertain:
            raise OSError('Hub journal requires reconciliation before further writes')
        data = encode(record) + b'\n'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('ab', buffering=0) as stream:
            offset = stream.seek(0, os.SEEK_END)
            self.uncertain = True
            try:
                if stream.write(data) != len(data):
                    raise OSError('short Hub journal write')
                os.fsync(stream.fileno())
                if not offset and os.name == 'posix':
                    directory = os.open(path.parent, os.O_RDONLY)
                    try:
                        os.fsync(directory)
                    finally:
                        os.close(directory)
            except OSError:
                # A retry may append only after the old end is durable again.
                stream.truncate(offset)
                os.fsync(stream.fileno())
                self.uncertain = False
                raise
        self.uncertain = False
