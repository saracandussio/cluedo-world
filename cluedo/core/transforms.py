"""Iso-difficulty transforms (cf. Arghal et al.): rotations and reflections
of the grid. Path lengths and dependencies are unchanged; only which
direction leads where changes, so a direction never becomes a synonym of a
tool across the dataset."""
from __future__ import annotations

import dataclasses

from .spec import Cell, MapSpec

_T = {
    "id": lambda x, y: (x, y),
    "rot90": lambda x, y: (-y, x),
    "rot180": lambda x, y: (-x, -y),
    "rot270": lambda x, y: (y, -x),
    "flip_x": lambda x, y: (-x, y),
    "flip_y": lambda x, y: (x, -y),
    "transpose": lambda x, y: (y, x),
    "anti_transpose": lambda x, y: (-y, -x),
}
TRANSFORMS = tuple(_T)


def apply(spec: MapSpec, name: str) -> MapSpec:
    f = _T[name]
    cells = {k: dataclasses.replace(c, xy=f(*c.xy)) for k, c in spec.cells.items()}
    return MapSpec(
        name=f"{spec.name}:{name}", cells=cells, edges=list(spec.edges), start=spec.start,
        accuse_location=spec.accuse_location, scene_candidates=spec.scene_candidates,
        suspects=spec.suspects, weapons=spec.weapons, tools=spec.tools, decoy_rooms=spec.decoy_rooms,
    )
