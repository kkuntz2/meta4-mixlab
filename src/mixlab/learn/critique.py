"""Compare an arrangement plan with what was learned from real mixes.

Works on the plan, before rendering, so the arranger can fix the shape of a mix cheaply. Notes
are advice, never validation errors: an unusual mix is allowed.
"""

from __future__ import annotations

import itertools

import numpy as np

LOW = {"bass", "sub"}
CONTAINS_LOW = LOW | {"instrumental"}
DROP_ENERGY = 0.8


def _low_hpf(clip: dict) -> bool:
    return (clip.get("hpf_hz") or 0) >= 100


def layer_table(plan: dict) -> tuple[list[frozenset], np.ndarray]:
    """What sounds in each bar, and whether the low end is there."""
    clips = plan.get("clips") or []
    n = max((c["start_bar"] + c["bars"] for c in clips), default=0)
    sets: list[set] = [set() for _ in range(n)]
    low = np.zeros(n, dtype=bool)
    for c in clips:
        tone = (c.get("hpf_hz") or 0, c.get("lpf_hz") or 0)
        for b in range(c["start_bar"], c["start_bar"] + c["bars"]):
            sets[b].add((c["source"], c["stem"], tone))
        if c["stem"] in CONTAINS_LOW and not _low_hpf(c):
            low[c["start_bar"] : c["start_bar"] + c["bars"]] = True
    return [frozenset(s) for s in sets], low


def critique(plan: dict, learned: dict | None) -> list[str]:
    if not learned or not plan.get("clips"):
        return []
    notes = []
    table, low = layer_table(plan)
    n = len(table)

    if r := learned.get("bars_between_changes"):
        # Allow half as long again as the slow end of the range before calling it static.
        limit = max(8, 1.5 * r["p75"])
        start = 0
        for b in range(1, n + 1):
            if b < n and table[b] == table[b - 1]:
                continue
            if b - start > limit:
                notes.append(
                    f"bars {start}-{b} keep exactly the same layers for {b - start} bars; the "
                    f"studied mixes change something every {r['p25']:g} to {r['p75']:g} bars"
                )
            start = b

    sections = sorted(plan.get("sections") or [], key=lambda s: s["start_bar"])
    by_energy = [s for s in sections if s.get("energy") is not None]
    if r := learned.get("low_end_out_before_drop"):
        for prev, s in itertools.pairwise(by_energy):
            b = s["start_bar"]
            if s["energy"] < DROP_ENERGY or prev["energy"] >= DROP_ENERGY or not 0 < b < n:
                continue
            if not low[b]:
                notes.append(f"{s['name']!r} at bar {b} is a high-energy section with no low end")
                continue
            held = 0
            while b - held > 0 and not low[b - held - 1]:
                held += 1
            if held < r["p25"]:
                notes.append(
                    f"the drop at bar {b} has the low end out for {held} bars beforehand; the "
                    f"studied mixes hold it back {r['p25']:g} to {r['p75']:g} bars"
                )
    share = learned.get("low_end_share")
    if share is not None and n and abs(low.mean() - share) > 0.25:
        notes.append(
            f"the low end plays in {low.mean():.0%} of bars, against {share:.0%} in the mixes"
        )
    if (r := learned.get("energy_by_phrase")) and len(by_energy) >= 3:
        values = [s["energy"] for s in by_energy]
        wanted = r["p75"] - r["p25"]
        if max(values) - min(values) < wanted:
            notes.append(
                f"section energy only spans {max(values) - min(values):.2f}; the studied mixes "
                f"move by at least {wanted:.2f}"
            )

    songs = {c["source"] for c in plan["clips"]}
    wanted = learned.get("bars_with_two_or_more_songs")
    if wanted is not None and len(songs) > 1 and n:
        got = float(np.mean([len({s for s, _, _ in layers}) >= 2 for layers in table]))
        if got < wanted - 0.25:
            notes.append(f"songs only play together in {got:.0%} of bars, against {wanted:.0%}")
    return notes
