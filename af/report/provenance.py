"""Which store versions a report was drawn from, checked before anything is built.

Every real figure's I7 names the store versions it was drawn from, in
``provenance.store_refs`` (a list of :class:`af.store.StoreRef` JSON objects). From those the
builder:

- refuses a report whose figures disagree about a dataset (two maps drawn from two versions of
  the same chain would put two different analyses side by side);
- checks every ref resolves in the store, with its manifest hash (``af.store.check_refs``);
- follows each version's provenance upstream (a chain to its tables, and so on) and refuses a
  figure **off the round's pin**: one not pinned in the config resting on a version of a dataset
  the round pins (``round.toml`` ``[pins]``) at another version. A round reads the versions it
  pins, not a store's CURRENT (Sarah, Q709, 11 Dec 2026: "The rounds don't read from local, they
  read from the server"): its store is a partial copy of the pinned versions fetched from the
  server, which has no CURRENT, so CURRENT is neither read nor compared. Every dataset a figure
  cites directly (its I7 ``store_refs``), whatever its kind, must be pinned by the round, or the
  report is refused: the round declares exactly what it draws (00-v55's ruling under Q709 and
  Q711, 11 Dec 2026). A dataset reached only upstream need not be pinned; one that is must be
  at its pin, and one that is not is listed (``unpinned``), never silent;
- lists, from a round copy's ``ROUND-COPY.json``, every manifest file of the versions the report
  rests on that the copy does not hold (held on the server), so the report manifest says what a
  reproduction must fetch;
- compares a clades table with the sequences a figure read by **content**, not version label
  (``af.clades.coverage``): labelled from another sequences version whose clade-call inputs are
  identical, it is recorded as ``clades_same_content`` and the older label is not followed;
  behind in content, or not labelled from exactly one version, it is refused;
- compares a tree with the sequences the figures read by the **export it was built from**. A
  tree cites the sequences version it was exported from and its export files' sha256. When that
  version is not the one the figures read, the read version's export record decides:
  ``<export records>/<dataset>/<alignment sha256[:16]>/<version>.export.json``, written by
  af.tree (``export`` is its export.json verbatim). Both file hashes the same is
  ``trees_same_content``, and the older label is not followed; a record of that version under
  another alignment is behind in content; no record, or a malformed one, is refused. The check
  never computes an export, and runs for slots that are not pinned (a pinned slot keeps its
  older inputs on purpose);
- treats the version a chain was **seeded from** as the chain's lineage, not as a second input:
  a chain whose layout continues another version's map (af.chain.adopt, chosen "seeded"; Sarah,
  Q309) cites that version among its inputs, often an older version of its own dataset. Only the
  exact recorded seed counts (chain.json's ``seeded_from`` version, with a step whose ``chosen``
  is "seeded"); it is recorded as ``seeds`` and listed apart in the manifest, and is not followed
  upstream (its tables are the seed's inputs, not the figure's). Any other older version a chain
  cites is an input as before, under the one-version rule;
- treats the version a chain was **continued from** as the chain's lineage, the same way:
  af.chain.carry extends a published chain onto new tables by carrying its published steps
  (``continued_from`` in chain.json) and cites that version among its inputs, an older version of
  the same dataset on older tables. Only the exact record counts: ``continued_from.adopted`` > 0
  and ``plan`` naming a version of the chain's own dataset that the chain cites. It is recorded
  as ``continuations``, listed apart in the manifest (``continued``), must resolve, need not be
  the round's pin, and is not followed upstream: the carried steps' tables are in the new
  version's own tables input. Any other older version a chain cites stays an input under the
  one-version rule;
- treats the version a tree was **relabelled from** as the tree's lineage, not as a second
  version: af.tree.relabel renames a published tree's clades at another clade pin (Q498:
  "relabel, never rebuild") and publishes the result into the same dataset, citing the source
  among its inputs. Only the exact record counts: a ``trees.relabel`` step whose
  ``parameters.relabelled_from`` names a version of the same dataset that the relabel cites as
  an input, all four ref fields equal. It is recorded as ``relabels`` and listed apart in the
  manifest, need not be the round's pin (the relabel superseded it) but must resolve, and IS
  followed upstream: it is the real tree build, so its inputs stay under the figure. A relabel
  record naming its own dataset but citing no such input is refused; reached any other way, the
  source is an input as before;
- writes the report manifest in the store's snapshot format (``af.store.write_manifest``), which
  is what "reproduce this report" starts from.

A figure with no store refs (a stand-in drawn from elsewhere) is allowed only in bring-up mode,
like a placeholder, and is counted on the cover.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.clades.coverage import clades_behind_in_content
from af.clades.store import CladeStoreError
from af.report.figures import Resolved
from af.store import Store, StoreError, StoreRef, check_refs
from af.store.manifest import PROVENANCE
from af.store.snapshot import refs_document


class ProvenanceError(RuntimeError):
    """The figures' store provenance is inconsistent, unresolvable or stale."""


def figure_refs(r: Resolved) -> list[StoreRef]:
    """The store refs a figure's I7 names; malformed refs are an error, naming the figure."""
    raw = r.figure.doc["provenance"].get("store_refs", [])
    if not isinstance(raw, list):
        raise ProvenanceError(f"slot {r.slot}: provenance.store_refs is not a list")
    try:
        return [StoreRef.from_json(item) for item in raw]
    except (StoreError, KeyError, TypeError) as err:
        raise ProvenanceError(f"slot {r.slot}: bad store ref: {err}") from err


def pin_key(ref: StoreRef) -> str:
    """The key a round pins ``ref``'s dataset under (``round.toml`` ``[pins]``)."""
    return f"{ref.kind}/{ref.dataset}"


# A figure input that is only compared with, not drawn: af.map.build records each new-antigen
# outline tier's previous map as "previous_map <dataset>@<version>" (Q264 b). The figure's colours
# and points come from its own chain; the previous map only decides which antigens are new. So
# it is not an input the report rests on: it is recorded as a comparison, with the slots that
# cite it, and what it was built from (older tables, as the previous report's maps were) is not
# held to the report's one version of each dataset.
COMPARISON_INPUT = "previous_map "


REF_KEYS = {"kind", "dataset", "version", "manifest_sha256"}


def comparison_refs(r: Resolved) -> list[StoreRef]:
    """The store refs a figure's I7 names only as comparisons (:data:`COMPARISON_INPUT`).

    A ref another input also names is an input, not only a comparison, and is left out: an
    outline tier's previous map may be the very chain the figure draws (a quiet month, the
    previous interim's version still CURRENT; 08, 24 Oct 2026).
    """
    inputs = r.figure.doc["provenance"].get("inputs") or {}
    try:
        compared = [
            StoreRef.from_json({k: v for k, v in item.items() if k != "sha256"})
            for name, item in inputs.items()
            if name.startswith(COMPARISON_INPUT)
        ]
    except (StoreError, AttributeError, TypeError) as err:
        raise ProvenanceError(f"slot {r.slot}: bad comparison input: {err}") from err
    drawn = {
        StoreRef.from_json({k: item[k] for k in REF_KEYS})
        for name, item in inputs.items()
        if not name.startswith(COMPARISON_INPUT)
        and isinstance(item, dict)
        and set(item) >= REF_KEYS
    }
    return [ref for ref in compared if ref not in drawn]


@dataclass
class StoreUse:
    """The refs a report uses, and which slots were not drawn from the store."""

    refs: list[StoreRef] = field(default_factory=list)
    used_by: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    not_from_store: list[str] = field(default_factory=list)
    # Slots drawn from a chart named, with its sha1, in a round's pin table (af.map.pins): not
    # from the store, but not a stand-in either, so not a placeholder. Listed, never silent.
    pinned_inputs: list[str] = field(default_factory=list)
    # clade dataset -> (sequences version it was labelled from, sequences version the figures
    # read), for clade tables labelled from another version whose clade calls' inputs are
    # identical: not behind, the versions only differ (af.serology.joins uses the same name)
    clades_same_content: dict[str, tuple[str, str]] = field(default_factory=dict)
    # Older versions of a dataset reached only through PINNED slots (the report's own version of
    # it is in refs): kept on purpose, so recorded and listed in the manifest to reproduce it.
    pinned_versions: dict[StoreRef, list[str]] = field(default_factory=dict)
    # Datasets every one of whose versions is under pinned slots: the report's own is the round's
    # pin. Build records written before Q709 call this ``pinned_resolved_by_current`` (CURRENT
    # chose then); a reader of old records accepts both names.
    pinned_resolved_by_round_pin: list[str] = field(default_factory=list)
    # The round's pins (``kind/dataset`` -> version) the report was checked against.
    round_pins: dict[str, str] = field(default_factory=dict)
    # ``kind/dataset`` a figure cites directly (not as a comparison) -> the citing slots: each
    # must be pinned by the round.
    cited: dict[str, list[str]] = field(default_factory=dict)
    # ``kind/dataset`` reached only upstream that the round does not pin -> the report's
    # version: not refused (a round need not pin what its pins were built from), but listed.
    unpinned: dict[str, str] = field(default_factory=dict)
    # Version (``kind/dataset@version``) -> its manifest files a round copy does not hold, with
    # where they are held (:func:`held_elsewhere`); empty for a full store.
    held: dict[str, dict[str, Any]] = field(default_factory=dict)
    # tree dataset -> (sequences version it was exported from, sequences version the figures
    # read, the export record that shows both exports identical, how that record was written)
    trees_same_content: dict[str, tuple[str, str, str, str]] = field(default_factory=dict)
    # Versions a figure only compares with (:func:`comparison_refs`) -> the slots citing them:
    # not inputs, so neither in refs nor followed upstream, and need not be CURRENT.
    comparison_refs: dict[StoreRef, list[str]] = field(default_factory=dict)
    # The version each seeded chain was continued from (:func:`recorded_seed`) -> the chain
    # version that records it and the slots resting on that chain: lineage, so neither in refs
    # nor followed upstream, and need not be CURRENT; it must resolve.
    seeds: dict[StoreRef, tuple[StoreRef, list[str]]] = field(default_factory=dict)
    # The version each continued chain carried its steps from (:func:`recorded_continuation`)
    # -> the chain version that records it and the slots resting on it: lineage, as a seed is.
    continuations: dict[StoreRef, tuple[StoreRef, list[str]]] = field(default_factory=dict)
    # The version each relabelled tree was relabelled from (:func:`recorded_relabel`) -> the
    # relabel that records it and the slots resting on it: lineage, so not in refs and need not
    # be CURRENT, but followed upstream (the source is the tree build); it must resolve.
    relabels: dict[StoreRef, tuple[StoreRef, list[str]]] = field(default_factory=dict)

    def all_refs(self) -> list[StoreRef]:
        """Every version the report rests on: its own, then the pinned-only older ones."""
        return [*self.refs, *sorted(self.pinned_versions, key=str)]

    def to_json(self) -> dict[str, Any]:
        return {
            "refs": [ref.to_json() for ref in self.refs],
            "pinned_resolved_by_round_pin": self.pinned_resolved_by_round_pin,
            "round_pins": dict(sorted(self.round_pins.items())),
            "cited": dict(sorted(self.cited.items())),
            "unpinned": dict(sorted(self.unpinned.items())),
            "held": dict(sorted(self.held.items())),
            "pinned_versions": {
                f"{ref.kind}/{ref.dataset}@{ref.version}": slots
                for ref, slots in sorted(self.pinned_versions.items(), key=lambda kv: str(kv[0]))
            },
            "used_by": {f"{k}/{d}": slots for (k, d), slots in sorted(self.used_by.items())},
            "not_from_store": self.not_from_store,
            "pinned_inputs": self.pinned_inputs,
            "clades_same_content": {
                d: list(pair) for d, pair in sorted(self.clades_same_content.items())
            },
            "trees_same_content": {
                d: list(triple) for d, triple in sorted(self.trees_same_content.items())
            },
            "comparison_refs": {
                str(ref): slots
                for ref, slots in sorted(self.comparison_refs.items(), key=lambda kv: str(kv[0]))
            },
            "seeds": {
                str(ref): {"into": str(into), "slots": slots}
                for ref, (into, slots) in sorted(self.seeds.items(), key=lambda kv: str(kv[0]))
            },
            "relabels": {
                str(ref): {"into": str(into), "slots": slots}
                for ref, (into, slots) in sorted(self.relabels.items(), key=lambda kv: str(kv[0]))
            },
            "continuations": {
                str(ref): {"into": str(into), "slots": slots}
                for ref, (into, slots) in sorted(
                    self.continuations.items(), key=lambda kv: str(kv[0])
                )
            },
        }


Versions = dict[tuple[str, str], dict[StoreRef, set[str]]]  # (kind, dataset) -> version -> slots
Chosen = dict[tuple[str, str], tuple[StoreRef, set[str]]]


def write_report_manifest(path: Path, use: StoreUse, description: str) -> Path:
    """The report manifest: the store's snapshot document of the report's own versions, plus
    ``pinned``: each older version reached only through pinned slots, with those slots, and
    ``compared``: each version a figure only compares with, with the slots that cite it, and
    ``seeded``: each version a drawn chain was seeded from, with that chain and its slots, and
    ``relabelled``: each tree version a relabel was made from, with that relabel and its slots,
    and ``continued``: each chain version a continued chain carried its steps from, likewise,
    and ``held``: for a round copy, each version's manifest files the copy does not hold, with
    the site and store holding them (Q709): what a reproduction must fetch.

    A snapshot names one version per dataset (af.store refuses repeats), so the pinned older
    versions sit beside ``refs``, not in it; together they are every version the report rests
    on. The compared and seed versions are not inputs, so they are listed apart, where nobody
    takes them for one. The relabelled sources are not the report's versions either (the relabel
    is), so they are listed apart too. With no pins, comparisons, seeds or relabels the document
    is exactly the snapshot format.
    """
    document = refs_document(use.refs, description)
    if use.pinned_versions:
        document["pinned"] = [
            {"store": ref.to_json(), "slots": slots}
            for ref, slots in sorted(use.pinned_versions.items(), key=lambda kv: str(kv[0]))
        ]
    if use.comparison_refs:
        document["compared"] = [
            {"store": ref.to_json(), "slots": slots}
            for ref, slots in sorted(use.comparison_refs.items(), key=lambda kv: str(kv[0]))
        ]
    if use.seeds:
        document["seeded"] = [
            {"store": ref.to_json(), "into": into.to_json(), "slots": slots}
            for ref, (into, slots) in sorted(use.seeds.items(), key=lambda kv: str(kv[0]))
        ]
    if use.continuations:
        document["continued"] = [
            {"store": ref.to_json(), "into": into.to_json(), "slots": slots}
            for ref, (into, slots) in sorted(use.continuations.items(), key=lambda kv: str(kv[0]))
        ]
    if use.relabels:
        document["relabelled"] = [
            {"store": ref.to_json(), "into": into.to_json(), "slots": slots}
            for ref, (into, slots) in sorted(use.relabels.items(), key=lambda kv: str(kv[0]))
        ]
    if use.held:
        document["held"] = [{"version": key, **held} for key, held in sorted(use.held.items())]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    return path


def one_version_each(
    by_dataset: Versions,
    pinned: set[str],
    verb: str,
    round_pins: Mapping[str, str] | None = None,
    resolved_by_round_pin: list[str] | None = None,
) -> tuple[Chosen, dict[StoreRef, list[str]]]:
    """The report's one version of each dataset, and the older ones only pinned slots reach.

    A report rests on one version of each dataset (two maps on two versions of a chain would
    put two analyses side by side). The exception is a pin: a slot pinned to keep an older
    figure may rest on an older version. So a dataset may appear in more than one version only
    if every version but one is reached solely through pinned slots; two versions under
    unpinned slots are refused, naming every version and its slots.

    When EVERY version is under pinned slots, none is the report's by use, and version ids are
    hashes whose order means nothing: the report's own is the version the round pins if it is
    among them (named in ``resolved_by_round_pin``), otherwise the report is refused until one
    slot is unpinned or the round pins one of them. A round copy has no CURRENT to choose by
    (Q709). Without ``round_pins`` (before the store is read) the choice is provisional, made
    again when the store is (:func:`expand_upstream` re-reads every version).
    """
    chosen: Chosen = {}
    extra: dict[StoreRef, list[str]] = {}
    conflicts = []
    for (kind, dataset), versions in sorted(by_dataset.items()):
        unpinned = [ref for ref, slots in versions.items() if slots - pinned]
        if len(unpinned) > 1:
            conflicts.append(
                f"{kind}/{dataset}: "
                + "; ".join(
                    f"{ref.version} {verb} {', '.join(sorted(s))}" for ref, s in versions.items()
                )  # fmt: skip
            )
            continue
        if len(versions) == 1:
            ((main, _),) = versions.items()  # one version: pinned or not, nothing to choose
        elif unpinned:
            main = unpinned[0]
        elif round_pins is None:
            main = next(iter(versions))  # provisional: decided against the store later
        else:
            want = round_pins.get(f"{kind}/{dataset}")
            pinned_one = [ref for ref in versions if ref.version == want]
            if not pinned_one:
                said = f"pins {want}" if want else "pins no version of it"
                conflicts.append(
                    f"{kind}/{dataset}: every version is under pinned slots and the round "
                    f"{said}: unpin the slots that should carry the report's own, or pin it; "
                    + "; ".join(
                        f"{ref.version} {verb} {', '.join(sorted(s))}"
                        for ref, s in versions.items()
                    )  # fmt: skip
                )
                continue
            main = pinned_one[0]
            if resolved_by_round_pin is not None:
                resolved_by_round_pin.append(f"{kind}/{dataset}")
        chosen[(kind, dataset)] = (main, versions[main])
        extra.update({ref: sorted(s) for ref, s in versions.items() if ref != main})
    if conflicts:
        raise ProvenanceError(
            f"figures {'drawn from' if verb == 'in' else 'rest on'} different versions of the "
            "same dataset (pin the slots that should keep an older version):\n  "
            + "\n  ".join(conflicts)
        )
    return chosen, extra


def pinned_input(r: Resolved) -> bool:
    """The figure is drawn from a pinned chart (af.map.pins): its I7's chart input names the pin
    table and the chart's sha1, both checked when the map was built. A stand-in names neither."""
    chart = (r.figure.doc["provenance"].get("inputs") or {}).get("chart")
    if not isinstance(chart, dict) or "stand_in" in r.figure.doc["provenance"]:
        return False
    pin = chart.get("pin")
    return isinstance(pin, dict) and bool(pin.get("table_sha256")) and bool(chart.get("sha1"))


def collect(figs: dict[str, Resolved]) -> StoreUse:
    """Gather refs across figures, one version of each dataset unless pinned slots keep another."""
    use = StoreUse()
    by_dataset: dict[tuple[str, str], dict[StoreRef, set[str]]] = {}
    for slot, r in figs.items():
        if r.figure.placeholder:
            continue
        compared = comparison_refs(r)
        for ref in compared:
            use.comparison_refs.setdefault(ref, []).append(slot)
        refs = [ref for ref in figure_refs(r) if ref not in compared]
        if not refs:
            (use.pinned_inputs if pinned_input(r) else use.not_from_store).append(slot)
        for ref in refs:
            by_dataset.setdefault((ref.kind, ref.dataset), {}).setdefault(ref, set()).add(slot)
            use.cited.setdefault(pin_key(ref), []).append(slot)
    use.cited = {key: sorted(set(slots)) for key, slots in sorted(use.cited.items())}
    pinned = {slot for slot, r in figs.items() if r.pinned}
    chosen, use.pinned_versions = one_version_each(by_dataset, pinned, "in")
    for key, (ref, slots) in chosen.items():
        use.refs.append(ref)
        use.used_by[key] = sorted(slots)
    return use


def upstream_refs(store: Store, ref: StoreRef) -> list[StoreRef]:
    """The store refs a version was built from, as its PROVENANCE.json records them."""
    record = json.loads((store.resolve(ref) / PROVENANCE).read_text())
    return [StoreRef.from_json(item["store"]) for item in record["inputs"] if "store" in item]


CHAIN_RECORD = "chain.json"


def recorded_seed(store: Store, ref: StoreRef) -> StoreRef | None:
    """The chain version ``ref`` was seeded from, exactly as its chain record names it, or None.

    af.chain.adopt continues another version's map onto new tables (chosen "seeded"; Sarah,
    Q309, 7 Nov 2026) and cites that version among the new version's inputs, so a report
    following inputs upstream would find two versions of one chain, or the seed's older tables,
    under the figure. The seed is the layout's lineage, not a second analysis. Only the record
    counts: chain.json's top-level ``seeded_from`` (dataset and version) together with a step
    whose ``chosen`` is "seeded"; anything short of that is not a seed, and an older version it
    cites stays an input under the one-version rule. A seeded record that does not name its
    seed is refused.
    """
    if ref.kind != "chains":
        return None
    path = store.resolve(ref) / CHAIN_RECORD
    if not path.is_file():
        return None
    doc = json.loads(path.read_text())
    seed, steps = doc.get("seeded_from"), doc.get("steps") or []
    seeded = any(isinstance(s, dict) and s.get("chosen") == "seeded" for s in steps)
    if not seeded or seed is None:
        return None
    dataset = seed.get("dataset") if isinstance(seed, dict) else None
    version = seed.get("version") if isinstance(seed, dict) else None
    if not isinstance(dataset, str) or not isinstance(version, str):
        raise ProvenanceError(
            f"chains/{ref.dataset} {ref.version}: chain.json records a seeded step, but its "
            f"seeded_from names no dataset and version: {seed!r}"
        )
    for up in upstream_refs(store, ref):
        if (up.kind, up.dataset, up.version) == ("chains", dataset, version):
            return up
    return None


def recorded_continuation(store: Store, ref: StoreRef) -> StoreRef | None:
    """The version of its own dataset that chain ``ref`` continued, exactly as recorded, or None.

    af.chain.carry extends a published chain onto new tables: it adopts the published steps
    (``continued_from.adopted`` of them) and makes only the new ones, and the version it carried
    from (``continued_from.plan``) becomes an input. A report following inputs upstream would
    find two versions of one chain under the figure, and the older one's older tables (11's
    ticket, 10 Dec 2026: the Q614 CNIC extensions). That version is the chain's lineage. Only the
    record counts: adopted > 0, and ``plan`` naming a version of this chain's own dataset that
    its inputs cite. Anything short of that is not a continuation.
    """
    if ref.kind != "chains":
        return None
    path = store.resolve(ref) / CHAIN_RECORD
    if not path.is_file():
        return None
    carried = json.loads(path.read_text()).get("continued_from")
    if not isinstance(carried, dict):
        return None
    adopted, plan = carried.get("adopted"), carried.get("plan")
    if not isinstance(adopted, int) or isinstance(adopted, bool) or adopted <= 0:
        return None
    if not isinstance(plan, dict) or plan.get("dataset") != ref.dataset:
        return None
    for up in upstream_refs(store, ref):
        if (up.kind, up.dataset, up.version) == ("chains", ref.dataset, plan.get("version")):
            return up
    return None


# af.tree.relabel.STEP, named here so the report does not import the tree pipeline; a test holds
# the two equal.
RELABEL_STEP = "trees.relabel"


def recorded_relabel(store: Store, ref: StoreRef) -> StoreRef | None:
    """The tree version ``ref`` was relabelled from, exactly as its record names it, or None.

    af.tree.relabel publishes a relabelled tree into its source's own dataset and cites the
    source among its inputs (Q498), so a report following inputs upstream would find two
    versions of one tree under the figure. The source is the relabel's lineage. Only the record
    counts: PROVENANCE ``step`` "trees.relabel", ``parameters.relabelled_from`` naming a version
    of ``ref``'s own dataset, and exactly one input equal to it in all four fields. A source in
    another dataset is not lineage (None: any older version of this dataset cited stays an input).
    A relabel record that names its own dataset but whose inputs do not cite it exactly once is
    refused, as is one that names no source.
    """
    if ref.kind != "trees":
        return None
    record = json.loads((store.resolve(ref) / PROVENANCE).read_text())
    if record.get("step") != RELABEL_STEP:
        return None
    source = (record.get("parameters") or {}).get("relabelled_from")
    try:
        parent = StoreRef.from_json(source) if isinstance(source, dict) else None
    except (StoreError, KeyError, TypeError) as err:
        raise ProvenanceError(f"{ref}: relabelled_from is not a store ref: {err}") from err
    if parent is None:
        raise ProvenanceError(
            f"{ref}: a {RELABEL_STEP} record whose relabelled_from names no version: {source!r}"
        )
    if (parent.kind, parent.dataset) != (ref.kind, ref.dataset):
        return None
    cited = [up for up in upstream_refs(store, ref) if up == parent]
    if len(cited) != 1:
        raise ProvenanceError(
            f"{ref}: relabelled from {parent}, which its inputs cite {len(cited)} time(s) with "
            "that manifest_sha256; a relabel cites its source exactly once"
        )
    return parent


def clades_label_only(
    store: Store, clades: StoreRef, read: dict[str, StoreRef], use: StoreUse
) -> StoreRef | None:
    """The sequences version ``clades`` cites if it differs from the figures' only in label.

    Checked when the figures read a version of the sequences dataset the table is named for,
    by content (:func:`af.clades.coverage.clades_behind_in_content`). Same content: recorded in
    ``use.clades_same_content`` and returned, so the walk does not follow the older label.
    Behind in content, or a table whose provenance names no sequences version or several, is
    refused. Same version, or no sequences read: None.
    """
    sequences = read.get(clades.dataset)
    if sequences is None:
        return None
    try:
        result = clades_behind_in_content(store, clades, sequences)
    except CladeStoreError as err:
        raise ProvenanceError(str(err)) from err
    if result.behind:
        raise ProvenanceError(
            f"clades/{clades.dataset} {clades.version} was labelled from "
            f"sequences/{clades.dataset} {result.labelled.version} and is behind "
            f"{sequences.version}, which the figures read, in content: its clade calls would "
            "change (refresh the clades table and redraw)"
        )
    if result.same_version:
        return None
    use.clades_same_content[clades.dataset] = (result.labelled.version, sequences.version)
    return result.labelled


EXPORT_FILES = ("alignment.fasta", "leaves.parquet")


def tree_export(store: Store, tree: StoreRef) -> dict[str, str]:
    """The sha256 of each export file a tree version cites as an external input, by file name."""
    record = json.loads((store.resolve(tree) / PROVENANCE).read_text())
    files = {
        Path(item["external"]["path"]).name: item["external"]["sha256"]
        for item in record["inputs"]
        if "external" in item and Path(item["external"].get("path", "")).name in EXPORT_FILES
    }
    if sorted(files) != sorted(EXPORT_FILES):
        raise ProvenanceError(
            f"{tree}: its provenance cites export files {sorted(files)}, not {list(EXPORT_FILES)}; "
            "the export it was built from cannot be compared"
        )
    return files


EXPORT_HOW = ("at export", "back-filled")


def _export_record(path: Path, wanted: StoreRef) -> dict[str, Any]:
    """An export record, verified before it is trusted: it parses, its embedded export.json
    names the version in its file name, both file hashes are there, and it says how it was
    written. Anything else is refused, never read as a pass."""
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        raise ProvenanceError(f"{path}: unreadable export record ({err})") from err
    if not isinstance(record, dict):
        raise ProvenanceError(f"{path}: malformed export record: not a JSON object")
    named = (record.get("export") or {}).get("sequences") or {}
    files = record.get("files")
    problems = []
    if named.get("dataset") != wanted.dataset or named.get("version") != wanted.version:
        problems.append(f"export.sequences is {named or 'missing'}, not {wanted}")
    hashes = files.values() if isinstance(files, dict) else []
    if (
        not isinstance(files, dict)
        or sorted(files) != sorted(EXPORT_FILES)
        or not all(isinstance(v, str) and len(v) == 64 for v in hashes)
    ):
        problems.append(f"files {files!r} are not the sha256 of {list(EXPORT_FILES)}")
    if record.get("how") not in EXPORT_HOW:
        problems.append(f"how is {record.get('how')!r}, not one of {EXPORT_HOW}")
    if problems:
        raise ProvenanceError(f"{path}: malformed export record: " + "; ".join(problems))
    return record


def tree_label_only(
    store: Store, tree: StoreRef, read: dict[str, StoreRef], use: StoreUse,
    export_records: Path | None,
) -> StoreRef | None:  # fmt: skip
    """The sequences version ``tree`` cites if it differs from the figures' only in label.

    Same content means the read version's export record, filed under the tree's alignment hash,
    lists exactly the tree's export files (sha256). Recorded in ``use.trees_same_content`` and
    returned, so the walk does not follow the older label. A record under another alignment,
    no record, or a malformed one is refused. Same version, or no sequences of that dataset
    read: None.
    """
    cited = [up for up in upstream_refs(store, tree) if up.kind == "sequences"]
    differs = [up for up in cited if up.dataset in read and up != read[up.dataset]]
    if not differs:
        return None
    if len(cited) != 1:
        raise ProvenanceError(f"{tree}: cites {len(cited)} sequences versions; one is needed")
    exported, wanted = differs[0], read[differs[0].dataset]
    where = f"sequences/{wanted.dataset} {wanted.version}"
    if export_records is None:
        raise ProvenanceError(
            f"{tree} was exported from sequences/{exported.dataset} {exported.version}, the "
            f"figures read {wanted.version}: an export record is needed to compare them "
            "(--export-records)"
        )
    files = tree_export(store, tree)
    root = export_records / wanted.dataset
    path = root / files["alignment.fasta"][:16] / f"{wanted.version}.export.json"
    if not path.is_file():
        other = sorted(p.parent.name for p in root.glob(f"*/{wanted.version}.export.json"))
        if other:
            raise ProvenanceError(
                f"{tree} was exported from sequences/{exported.dataset} {exported.version} "
                f"(alignment.fasta {files['alignment.fasta'][:16]}); {where} exports to "
                f"{', '.join(other)} ({root}): the tree is behind in content (rebuild the tree)"
            )
        raise ProvenanceError(
            f"{tree} was exported from sequences/{exported.dataset} {exported.version}, the "
            f"figures read {wanted.version}, and {where} has no export record ({path}): "
            "write it, or rebuild the tree"
        )
    record = _export_record(path, wanted)
    if record["files"] != files:
        raise ProvenanceError(f"{path}: its files {record['files']} are not {tree}'s {files}")
    use.trees_same_content[tree.dataset] = (
        exported.version, wanted.version, str(path), record["how"]
    )  # fmt: skip
    return exported


def expand_upstream(
    use: StoreUse, store: Store, pinned: set[str] | None = None,
    export_records: Path | None = None, round_pins: Mapping[str, str] | None = None,
) -> None:  # fmt: skip
    """Add every version the figures' versions were built from, transitively (in place).

    A chain at the round's pin but built from tables the round pins at another version shows
    other data just the same; the report manifest must also say which tables and sequences sit
    under each figure (STORE-LAYOUT: "which trees, chains and tables it was built from"). The
    walk reads only each version's MANIFEST.json and PROVENANCE.json (and chain.json for
    chains), which a round copy holds for every version under a pin.
    """
    by_dataset: dict[tuple[str, str], dict[StoreRef, set[str]]] = {}
    # (ref, slot, reached as a relabel's source): a source is walked like any input but is not
    # one of the report's versions; reached any other way too, it is (the one-version rule).
    queue = [
        (ref, slot, False) for ref in use.refs for slot in use.used_by[(ref.kind, ref.dataset)]
    ]
    queue += [(ref, slot, False) for ref, slots in use.pinned_versions.items() for slot in slots]
    read = {ref.dataset: ref for ref in use.refs if ref.kind == "sequences"}
    labels: dict[StoreRef, StoreRef | None] = {}
    exports: dict[StoreRef, StoreRef | None] = {}
    seeds: dict[StoreRef, StoreRef | None] = {}
    seeded: dict[StoreRef, tuple[StoreRef, set[str]]] = {}
    carries: dict[StoreRef, StoreRef | None] = {}
    continued: dict[StoreRef, tuple[StoreRef, set[str]]] = {}
    relabels: dict[StoreRef, StoreRef | None] = {}
    relabelled: dict[StoreRef, tuple[StoreRef, set[str]]] = {}
    seen: set[tuple[StoreRef, str, bool]] = set()
    while queue:
        ref, slot, source = queue.pop()
        if (ref, slot, source) in seen:
            continue
        seen.add((ref, slot, source))
        if not source:
            by_dataset.setdefault((ref.kind, ref.dataset), {}).setdefault(ref, set()).add(slot)
        if ref.kind == "clades" and ref not in labels:
            labels[ref] = clades_label_only(store, ref, read, use)
        label_only = labels.get(ref)
        if ref.kind == "trees" and slot not in (pinned or set()):
            if ref not in exports:
                exports[ref] = tree_label_only(store, ref, read, use, export_records)
            label_only = exports[ref]
        if ref.kind == "chains" and ref not in seeds:
            seeds[ref] = recorded_seed(store, ref)
        seed = seeds.get(ref)
        if seed is not None:
            seeded.setdefault(seed, (ref, set()))[1].add(slot)
        if ref.kind == "chains" and ref not in carries:
            carries[ref] = recorded_continuation(store, ref)
        carried = carries.get(ref)
        if carried is not None:
            continued.setdefault(carried, (ref, set()))[1].add(slot)
        if ref.kind == "trees" and ref not in relabels:
            relabels[ref] = recorded_relabel(store, ref)
        parent = relabels.get(ref)
        if parent is not None:
            relabelled.setdefault(parent, (ref, set()))[1].add(slot)
            queue.append((parent, slot, True))
        skip = (label_only, seed, parent, carried)
        queue.extend((up, slot, False) for up in upstream_refs(store, ref) if up not in skip)
    use.seeds = {seed: (into, sorted(slots)) for seed, (into, slots) in seeded.items()}
    use.continuations = {c: (into, sorted(slots)) for c, (into, slots) in continued.items()}
    use.relabels = {p: (into, sorted(slots)) for p, (into, slots) in relabelled.items()}
    use.pinned_resolved_by_round_pin = []
    chosen, use.pinned_versions = one_version_each(
        by_dataset, pinned or set(), "under", round_pins or {}, use.pinned_resolved_by_round_pin
    )
    use.refs = []
    use.used_by = {}
    for key, (ref, slots) in chosen.items():
        use.refs.append(ref)
        use.used_by[key] = sorted(slots)


ROUND_COPY = "ROUND-COPY.json"


def held_elsewhere(store: Store, refs: list[StoreRef]) -> dict[str, dict[str, Any]]:
    """For a round copy, each of ``refs``' manifest files the copy does not hold, and where.

    A round's store is a partial copy of its pinned versions, fetched from the server (Q709):
    ``ROUND-COPY.json`` at its root lists, per version (``kind/dataset@version``), the manifest
    paths not fetched (``absent``) and the site and store that hold them. A full store has no
    such file: nothing is held elsewhere. A listed version whose manifest_sha256 differs from the
    ref's is refused: the list would describe another version.
    """
    path = store.root / ROUND_COPY
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text())
        versions = doc["versions"]
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise ProvenanceError(f"{path}: unreadable round-copy record ({err})") from err
    held: dict[str, dict[str, Any]] = {}
    for ref in refs:
        key = f"{pin_key(ref)}@{ref.version}"
        entry = versions.get(key) if isinstance(versions, dict) else None
        if entry is None:
            continue
        if entry.get("manifest_sha256") != ref.manifest_sha256:
            raise ProvenanceError(
                f"{path}: {key} has manifest_sha256 {entry.get('manifest_sha256')}, not "
                f"{ref.manifest_sha256}"
            )
        absent = sorted(entry.get("absent") or [])
        if absent:
            held[key] = {"absent": absent, "site": doc.get("site"),
                         "site_store": doc.get("site_store")}  # fmt: skip
    return held


def check_against_store(
    use: StoreUse, figs: dict[str, Resolved], store: Store, *, deep: bool,
    export_records: Path | None = None, round_pins: Mapping[str, str] | None = None,
) -> None:  # fmt: skip
    """Every ref and everything under it resolves (``deep`` re-hashes); every dataset a figure
    cites is pinned by the round; and the report's version of every pinned dataset is the pin.

    A ref used only by pinned slots may be another version: pinning a slot is how a report keeps
    an older figure on purpose. The store's CURRENT is not read (Q709: a round copy has none).
    A dataset reached only upstream and not pinned is listed in ``use.unpinned``, not refused.
    """
    pins = dict(round_pins or {})
    use.round_pins = pins
    problems = check_refs(store, [*use.all_refs(), *use.comparison_refs], deep=deep)
    if problems:
        raise ProvenanceError(f"{len(problems)} store problem(s):\n  " + "\n  ".join(problems))
    pinned = {slot for slot, r in figs.items() if r.pinned}
    expand_upstream(use, store, pinned, export_records, pins)
    lineage = [*use.seeds, *use.continuations, *use.relabels]
    problems = check_refs(store, [*use.all_refs(), *lineage], deep=deep)
    problems += [
        f"not pinned by the round: {key}, which {', '.join(slots)} cite (pin it in round.toml: "
        "af round pin)"
        for key, slots in use.cited.items()
        if key not in pins
    ]
    use.unpinned = {}
    for ref in use.refs:
        want = pins.get(pin_key(ref))
        if want is None:
            if pin_key(ref) not in use.cited:
                use.unpinned[pin_key(ref)] = ref.version
            continue
        if want != ref.version:
            off = [s for s in use.used_by[(ref.kind, ref.dataset)] if s not in pinned]
            if off:
                problems.append(
                    f"off the round's pin: {', '.join(off)} rest on {pin_key(ref)} "
                    f"{ref.version}, but the round pins {want} (redraw at the pin, re-pin the "
                    "round, or pin the slot)"
                )
    if problems:
        raise ProvenanceError(f"{len(problems)} store problem(s):\n  " + "\n  ".join(problems))
    use.held = held_elsewhere(store, [*use.all_refs(), *lineage, *use.comparison_refs])
