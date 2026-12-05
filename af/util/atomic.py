"""Replace a file so a reader never sees half of it and two writers never share a temporary.

Every write goes to a fresh temporary file in the target's own directory, which is then renamed
onto the target (``os.replace``, atomic within one filesystem). The temporary is named
``.<target name>.<pid>.<16 hex>.tmp`` and created with O_EXCL, so it belongs to one writer:

- the random part comes from :mod:`secrets`, not :mod:`random`, which a seeded run would make
  the same in every process (array tasks on different nodes can share a pid);
- O_EXCL turns the one-in-2**64 clash into an error rather than two writers sharing a file;
- it is not ``tempfile.mkstemp``, which creates 0600 files: the rename would then publish
  files other accounts on a shared filesystem cannot read. Created by ``open``, the file gets
  the usual mode (0666 less the umask), as a direct write would.

A failed write removes its temporary; the target is then as it was.

**fsync.** The data is flushed and fsynced before the rename, so a crash can never leave a
renamed but empty or partial file (the classic outcome on a local disk that commits the rename
before the data). The directory is not fsynced: a crash that loses the rename leaves the
previous whole file, which every reader already handles. On a shared filesystem (o's /syn) the
rename is visible to other nodes only as their attribute caches allow; fsync does not change
that, and atomicity does not depend on it: a reader on another node sees the old file or the
new one, never half of either.

The bytes written are exactly the bytes given: text is written as :meth:`Path.write_text`
writes it, so moving a site onto this helper does not change its output.
"""

from __future__ import annotations

import json
import os
import secrets
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def temporary_path(target: Path, suffix: str = ".tmp") -> Path:
    """A fresh name beside ``target``, for this writer only."""
    return target.with_name(f".{target.name}.{os.getpid()}.{secrets.token_hex(8)}{suffix}")


@contextmanager
def atomic_path(target: Path | str, *, suffix: str = ".tmp") -> Iterator[Path]:
    """A new, empty file beside ``target`` for a writer that needs a path (``np.savez``).

    On a clean exit the file is fsynced and renamed onto ``target``; on an exception it is
    removed. ``suffix`` is for writers that append their own extension when it is missing.
    """
    target = Path(target)
    temporary = temporary_path(target, suffix)
    with temporary.open("xb"):  # O_EXCL: this writer's alone
        pass
    try:
        yield temporary
        _fsync(temporary)
        temporary.replace(target)  # os.replace: atomic within one filesystem
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_atomic(target: Path | str, data: bytes | str) -> None:
    """Replace ``target`` with ``data``: bytes as given, text as ``Path.write_text`` writes it."""
    with atomic_path(target) as temporary:
        writer: Callable[[Any], int] = (
            temporary.write_bytes if isinstance(data, bytes) else temporary.write_text
        )
        writer(data)


def write_json_atomic(
    target: Path | str,
    document: Any,
    *,
    indent: int | None,
    sort_keys: bool = False,
    newline: bool = False,
) -> None:
    """``json.dumps(document, indent=…, sort_keys=…)``, plus ``\\n`` when ``newline``, replaced
    onto ``target``. The options are explicit because each file keeps the layout it has always
    had: its bytes, and so the digests made from them, must not change."""
    text = json.dumps(document, indent=indent, sort_keys=sort_keys)
    write_atomic(target, text + "\n" if newline else text)


def _fsync(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
