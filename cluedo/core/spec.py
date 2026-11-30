"""Map specification: the only thing a new map has to provide.

A map is a set of cells on a grid (rooms and corridor segments), the edges
between them, the investigation tools placed in rooms, and the domains of the
hidden variables. Everything else (movement, accuse, budget, knowledge,
solver, interventions, prompt) is common and lives in the other core modules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from .rules import DIRECTIONS

Fact = tuple  # ("weapon", w) | ("owner", w, s) | ("scene", room, bool)


@dataclass(frozen=True)
class Cell:
    id: str
    xy: tuple[int, int]
    kind: str = "corridor"  # "room" | "corridor"
    label: str = ""  # human-readable name shown to the model

    @property
    def name(self) -> str:
        return self.label or self.id


@dataclass(frozen=True)
class ToolSpec:
    """An investigation tool, callable only in `location`.

    arg_var: hidden variable whose *value* is the tool argument (None = no arg).
    reveals: abstract variable the tool makes known (used by the solver).
    run(world, arg) -> (observation text, list of facts).
    """

    name: str
    location: str
    description: str
    reveals: str
    run: Callable
    arg_var: Optional[str] = None
    arg_name: Optional[str] = None

    @property
    def requires(self) -> frozenset:
        return frozenset({self.arg_var}) if self.arg_var else frozenset()


@dataclass
class MapSpec:
    name: str
    cells: dict[str, Cell]
    edges: list[tuple[str, str]]
    start: str
    accuse_location: Optional[str]  # room where ACCUSE works; None = anywhere
    scene_candidates: tuple[str, ...]
    suspects: tuple[str, ...]
    weapons: tuple[str, ...]
    tools: dict[str, ToolSpec]
    decoy_rooms: tuple[str, ...] = ()
    neighbors: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self):
        self.neighbors = {c: {} for c in self.cells}
        for a, b in self.edges:
            d = direction(self.cells[a].xy, self.cells[b].xy)
            self.neighbors[a][d] = b
            self.neighbors[b][DIRECTIONS[d]] = a
        assert self.start in self.cells and (self.accuse_location is None or self.accuse_location in self.cells)
        for r in self.scene_candidates:
            assert self.cells[r].kind == "room", r
        for t in self.tools.values():
            assert self.cells[t.location].kind == "room", t.name

    def tools_at(self, cell: str) -> list[ToolSpec]:
        return [t for t in self.tools.values() if t.location == cell]


def direction(a: tuple[int, int], b: tuple[int, int]) -> str:
    dx, dy = b[0] - a[0], b[1] - a[1]
    table = {(0, 1): "UP", (0, -1): "DOWN", (1, 0): "RIGHT", (-1, 0): "LEFT"}
    if (dx, dy) not in table:
        raise ValueError(f"cells {a} and {b} are not grid neighbours")
    return table[(dx, dy)]
