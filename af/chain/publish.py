"""Publish a finished chain as an immutable version in the store (kind `chains`).

A version holds `chain.json`, the current steps' directories (`steps/NNNN/`: merge,
incremental, scratch and chosen maps, step.json) and the review page, in the same
relative layout as the chain's working area, so the review page's links work in both.
A step identical to the same step in the current published version is hard-linked from
that version (af.store `link`), so versions that share steps cost nothing. A new or changed
step is copied from the working area: linking from outside the store would make the
working files read-only once the version is published. chain.json and the review page are
copied. Its provenance names the tables
version the chain was built from.

Dataset keys mirror the tables datasets with a variant segment (STORE-LAYOUT.md):
`<lab>/<group>/main` for the production chain, another variant for anything else (for
example a comparison built from ae-era tables).
"""

from __future__ import annotations

import datetime
import json
import logging
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from af.store.ref import (
    DatasetRetired,
    ExternalInput,
    Input,
    NoSuchDataset,
    StoreRef,
)
from af.store.store import Provenance, Store, VersionBuilder
from af.util.artefacts import sha256_path

log = logging.getLogger(__name__)

KIND = "chains"


class PublishError(RuntimeError):
    pass


def _current_version_dir(store: Store, dataset: str) -> Path | None:
    try:
        return store.version_dir(store.current(KIND, dataset))
    except NoSuchDataset:
        return None  # the first version of this chain
    except DatasetRetired as retired:  # a re-run of a retired chain (af.store.retire)
        log.info("chains/%s is retired; publishing it again ends that: %s", dataset, retired)
        return None  # nothing is linked from the retired version


def _add_step(build: VersionBuilder, source: Path, relative: str, previous: Path | None) -> None:
    """Link an unchanged step from the previous version; copy a new or changed one."""
    published = previous / relative if previous is not None else None
    if (
        published is not None
        and published.is_dir()
        and sha256_path(published) == sha256_path(source)
    ):
        build.link(published, relative)
    else:
        build.copy(source, relative)


def publish_chain(
    store_root: Path,
    dataset: str,
    chain_root: Path,
    *,
    launch: Mapping[str, Any] | None = None,
    parent: str | None,
) -> StoreRef:
    """Publish the chain in `chain_root` as the next version of `chains/<dataset>`.

    ``launch``: what launched it (af.util.launch.launch_record), kept in PROVENANCE.json.
    ``parent``: the dataset's CURRENT when the run STARTED (None: it had none), checked against
    CURRENT under the dataset's lock (:meth:`af.store.store.VersionBuilder.publish`). Required,
    with no default: a build begins only at publish time, so the head read then would guard
    nothing over a run of hours (07's review, 11 Dec 2026).
    """
    doc = json.loads((chain_root / "chain.json").read_text())
    if not doc["complete"]:
        raise PublishError(f"{chain_root}: the chain did not run to its last step")
    review = chain_root / "review" / "index.html"
    if not review.exists():
        raise PublishError(f"{chain_root}: no review page; build it before publishing")
    started = datetime.datetime.now(datetime.UTC)
    store = Store.open(store_root)
    previous = _current_version_dir(store, dataset)
    with store.build(KIND, dataset) as build:
        for step in doc["steps"]:
            _add_step(build, chain_root / step["directory"], step["directory"], previous)
        shutil.copy2(chain_root / "chain.json", build.path / "chain.json")
        shutil.copytree(chain_root / "review", build.path / "review")
        provenance = Provenance(
            step="af.chain",
            inputs=_inputs(doc["config"]) + _adopted_input(store, doc),
            parameters={k: v for k, v in doc["config"].items() if k != "tables"}
            | {
                "tables": [t["table_id"] for t in doc["config"]["tables"]],
                "optimiser": doc["optimiser"],
            }
            # the arithmetic the maps came from; chains published before it was named have no key
            | ({"numerics": doc["numerics"]} if "numerics" in doc else {})
            # how many rough starts were refined fine; chains published before it was kept used 5
            | ({"refine_best": doc["refine_best"]} if "refine_best" in doc else {})
            # a finished map (af.chain.finish): the version it came from and the rule applied
            | {k: doc[k] for k in ("finished_from", "finish") if k in doc}
            # an adopted map (af.chain.adopt): whose layout it took, and the version it replaced;
            # a seeded one (--seeded-from) also how the layout was reached from that map
            | {k: doc[k] for k in ("adopted_from", "adopted_onto", "seeded_from") if k in doc}
            # a continued chain (af.chain.carry): the published version whose steps it carried
            | ({"continued_from": doc["continued_from"]} if "continued_from" in doc else {}),
            started=started,
            finished=datetime.datetime.now(datetime.UTC),
            launch=launch,
        )
        return build.publish(provenance, summary=_summary(doc), parent=parent)


def _inputs(config: dict[str, Any]) -> tuple[Input, ...]:
    inputs: list[Input] = []
    if config.get("tables_source"):
        inputs.append(StoreRef.from_json(config["tables_source"]))
    else:  # tables from a directory (ae-era comparison): record each file
        inputs.extend(ExternalInput.of(Path(t["path"])) for t in config["tables"])
    if config.get("first_map"):
        inputs.append(ExternalInput.of(Path(config["first_map"])))
    # the named titre edits (Q605): the data repo's file, pinned by its hash like the sera markers
    overrides = config.get("titre_overrides")
    if overrides:
        inputs.append(ExternalInput.of(Path(overrides["path"])))
    # points left out by their sequence (af.chain.sequence_select): the pinned sequence versions
    by_sequence = config.get("select_by_sequence")
    if by_sequence:
        inputs.extend(StoreRef.from_json(r) for _, r in sorted(by_sequence["sequences"].items()))
    return tuple(inputs)


def _adopted_input(store: Store, doc: dict[str, Any]) -> tuple[Input, ...]:
    """An adopted map's layout came from another published chain, and a continued chain's
    carried steps from its published version: each such version is an input."""
    refs = []
    a = doc.get("adopted_from")
    if a is not None:
        refs.append((a["dataset"], a["version"]))
    c = doc.get("continued_from")
    if c is not None and c.get("adopted"):
        refs.append((c["plan"]["dataset"], c["plan"]["version"]))
    out = []
    for dataset, version in refs:
        manifest = store.dataset_dir(KIND, dataset) / "versions" / version / "MANIFEST.json"
        out.append(StoreRef(KIND, dataset, version, sha256_path(manifest)))
    return tuple(out)


def _summary(doc: dict[str, Any]) -> dict[str, Any]:
    remade = [s["index"] for s in doc["steps"] if not s["reused"]]
    return {
        "steps": len(doc["steps"]),
        "last_table": doc["steps"][-1]["table_id"],
        "remade": len(remade),
        "restarted_at_step": remade[0] if remade else None,
    }
