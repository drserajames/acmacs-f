"""What launched a publish: the run config, the command, the job and host.

Why: a version's PROVENANCE says which af made it (``running_af``) and from which inputs,
but not which run config, command or SLURM job, so on 5 Dec 2026 the only way to know
which launcher made a tree was the job log on o. A store that keeps its scripts with its
data (as AD/ae do, STORES-PLAN §2.2) needs each version to name them itself.

The run config is kept whole (path, sha256 and text): it is small, it is what a rerun
needs, and the file it came from may be edited or removed later. This record lives in
PROVENANCE.json, outside the manifest, so it changes no version id.
"""

from __future__ import annotations

import hashlib
import os
import socket
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# The scheduler's own facts about this process. Recorded when present, never used as config.
_SLURM = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NODELIST")


def file_record(path: Path, *, text: bool) -> dict[str, Any]:
    """A file by path and sha256, and its text when ``text`` (configs are small)."""
    data = path.read_bytes()
    record: dict[str, Any] = {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    if text:
        record["text"] = data.decode()
    return record


def launch_record(
    launcher: str,
    run_config: Path,
    *,
    site: Path | None = None,
    spec: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The record for a publish made by ``launcher`` (an af entry point, e.g. ``af.chain``)
    from ``run_config``. ``site`` is the site file an af.ops launch used, if any; ``spec`` the
    af.ops job spec, kept whole like the run config (it names the pins and gates of the run)."""
    env = os.environ if environ is None else environ
    record: dict[str, Any] = {
        "launcher": launcher,
        "argv": list(sys.argv),
        "host": socket.gethostname(),
        "run_config": file_record(run_config, text=True),
        "slurm": {key: env[key] for key in _SLURM if key in env} or None,
    }
    if spec is not None:
        record["spec"] = file_record(spec, text=True)
    if site is not None:
        record["site"] = file_record(site, text=False)
    return record
