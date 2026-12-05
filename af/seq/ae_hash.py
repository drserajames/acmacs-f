"""ae's sequence hash: xxHash32 (seed 0) of the aligned nucleotide sequence, 8 upper-case hex.

ae and AD's sequence database key a sequence by it (ae ``cc/utils/hash.hh``, ``sequences/align.cc``
``calculate_hash``; the seqdb's ``H``). Computed over af's ``nuc_aligned`` it reproduces theirs, so
af can recognise a sequence a round's database held whatever either side calls it: the report
comparison matches tree leaves by it (:mod:`af.report.compare.ae_hash`), and a round's sequence
pin admits records by it (:mod:`af.seq.round_pin`). Pure Python, measured at 1.4 s per 10,000
sequences of ~1,650 nt.
"""

from __future__ import annotations

_P1, _P2, _P3, _P4, _P5 = 2654435761, 2246822519, 3266489917, 668265263, 374761393
_MASK = 0xFFFFFFFF


def _rotl(x: int, r: int) -> int:
    return ((x << r) | (x >> (32 - r))) & _MASK


def xxh32(data: bytes, seed: int = 0) -> int:
    """xxHash32 of ``data`` (the reference algorithm, little-endian lanes)."""
    n, i = len(data), 0
    if n >= 16:
        v = [(seed + _P1 + _P2) & _MASK, (seed + _P2) & _MASK, seed & _MASK, (seed - _P1) & _MASK]
        while i <= n - 16:
            for k in range(4):
                lane = int.from_bytes(data[i : i + 4], "little")
                v[k] = (_rotl((v[k] + lane * _P2) & _MASK, 13) * _P1) & _MASK
                i += 4
        h = (_rotl(v[0], 1) + _rotl(v[1], 7) + _rotl(v[2], 12) + _rotl(v[3], 18)) & _MASK
    else:
        h = (seed + _P5) & _MASK
    h = (h + n) & _MASK
    while i + 4 <= n:
        lane = int.from_bytes(data[i : i + 4], "little")
        h = (_rotl((h + lane * _P3) & _MASK, 17) * _P4) & _MASK
        i += 4
    while i < n:
        h = (_rotl((h + data[i] * _P5) & _MASK, 11) * _P1) & _MASK
        i += 1
    h ^= h >> 15
    h = (h * _P2) & _MASK
    h ^= h >> 13
    h = (h * _P3) & _MASK
    h ^= h >> 16
    return h


def ae_hash(nuc_aligned: str) -> str:
    """ae's hash of an aligned nucleotide sequence, as ae prints it."""
    return f"{xxh32(nuc_aligned.encode('ascii')):08X}"
