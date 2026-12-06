"""Gates on a finished chain, read from its artefacts, never from a step's status.

A chain that publishes nothing new, or publishes an empty or short chart, still "runs": four
false passes in this project came from gates that trusted a status line or compared two
empty outputs. So each check here opens what the chain wrote.

:func:`finished` runs on the chain's working area before it is published (af.ops runs it
between the chain and the publish), and says, each as its own failure line:

- the chain ran to its last step (chain.json ``complete``);
- the selection the chain used is the one the job pinned: ``len(config.tables)`` (the resolved
  selection, not the step count, which is one fewer for an unseeded chain) and the sha256 of
  the sorted table ids;
- the last step's chosen chart opens, with antigens and sera.

Not checked yet, and wanted (07-chains, 6 Dec 2026): pairing equality as the de-dup work
gates on it; the layer count against the chain's own step records (layers == sources holds
on an unseeded chain, and is expected NOT to on a seeded one, whose step 0 is a map); and a
plausibility floor on antigen and serum counts for the selection.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from af.chart.ace import read_chart
from af.tree.gates import Report


def selection_digest(table_ids: list[str]) -> str:
    """The sha256 of the sorted table ids, one per line: one value that changes with the set."""
    return hashlib.sha256("\n".join(sorted(table_ids)).encode()).hexdigest()


def finished(root: Path, *, sources: int, digest: str) -> Report:
    """Check the chain in its working area ``root`` (``<work>/chains/<dataset>``)."""
    report = Report()
    doc_path = root / "chain.json"
    if not doc_path.is_file():
        report.failed.append(f"{doc_path} is missing")
        report.verdict = "CHAIN GATE FAIL"
        return report
    doc = json.loads(doc_path.read_text())
    report.check("chain complete", doc.get("complete"), doc.get("complete") is True, "true")
    ids = [t["table_id"] for t in doc["config"]["tables"]]
    report.check("sources", len(ids), len(ids) == sources, str(sources))
    actual = selection_digest(ids)
    report.check("selection digest", actual[:16], actual == digest, digest[:16])
    steps = doc.get("steps") or []
    if not steps:
        report.failed.append("chain.json records no step")
    else:
        last = steps[-1]
        chart_path = root / last["directory"] / last["chosen_file"]
        try:
            chart = read_chart(chart_path)
        except (OSError, ValueError, KeyError) as error:
            report.failed.append(f"{chart_path}: does not open ({error})")
        else:
            report.check("antigens", chart.n_antigens, chart.n_antigens > 0, "> 0")
            report.check("sera", chart.n_sera, chart.n_sera > 0, "> 0")
    report.verdict = "CHAIN GATE PASS" if report.passed else "CHAIN GATE FAIL"
    return report
