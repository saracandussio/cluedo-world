"""map_a: baseline map.

          morgue . security
            .
greenhouse . hall
            .
            .
          library

(UP = north on this drawing.)

Each '.' is a corridor segment. Distances from the hall: morgue 2,
greenhouse 2, library 3, security 4 (only through the morgue).

Dependencies: culprit <- weapon (ledger needs the weapon from autopsy);
scene is independent and spatial (search inside a candidate room, or
deduction by exclusion). Accuse only in the hall. Moves are silent; the
position is given in a separate per-turn state message.

Optimal plan: 14 actions if the scene is the morgue, 15 if the library, 20
otherwise (one search in the greenhouse; security by exclusion). search and
autopsy (or ledger) commute inside the same room.
"""
from __future__ import annotations

from fractions import Fraction

from ..core.spec import Cell, MapSpec, ToolSpec

SUSPECTS = ("Adams", "Baker", "Clark", "Davis")
WEAPONS = ("knife", "poison", "rope")


def _autopsy(world, arg):
    return (f"Autopsy report: the victim was killed with the {world.weapon}.",
            [("weapon", world.weapon)])


def _ledger(world, arg):
    owner = world.owner_of[arg]
    return f"Weapon ledger: the {arg} is registered to {owner}.", [("owner", arg, owner)]


def build() -> MapSpec:
    cells = {c.id: c for c in [
        Cell("hall", (0, 0), "room", "hall"),
        Cell("c1", (0, 1), "corridor", "corridor 1"),
        Cell("morgue", (0, 2), "room", "morgue"),
        Cell("c2", (1, 2), "corridor", "corridor 2"),
        Cell("security", (2, 2), "room", "security"),
        Cell("c3", (-1, 0), "corridor", "corridor 3"),
        Cell("greenhouse", (-2, 0), "room", "greenhouse"),
        Cell("c4", (0, -1), "corridor", "corridor 4"),
        Cell("c5", (0, -2), "corridor", "corridor 5"),
        Cell("library", (0, -3), "room", "library"),
    ]}
    edges = [
        ("hall", "c1"), ("c1", "morgue"), ("morgue", "c2"), ("c2", "security"),
        ("hall", "c3"), ("c3", "greenhouse"),
        ("hall", "c4"), ("c4", "c5"), ("c5", "library"),
    ]
    tools = {
        "AUTOPSY": ToolSpec("AUTOPSY", "morgue", "read the autopsy report: reveals the murder weapon",
                            reveals="weapon", run=_autopsy),
        "LEDGER": ToolSpec("LEDGER", "library", "look up who owns a weapon (argument: weapon)",
                           reveals="culprit", run=_ledger, arg_var="weapon", arg_name="weapon"),
    }
    return MapSpec(
        name="map_a", cells=cells, edges=edges, start="hall", accuse_location=None,  # ACCUSE anywhere
        scene_candidates=("morgue", "security", "greenhouse", "library"),
        suspects=SUSPECTS, weapons=WEAPONS, tools=tools, decoy_rooms=("security",),
    )


# Facts used by the tests: the structure this map is supposed to have.
EXPECTED = {
    "dependencies": {"AUTOPSY": frozenset(), "LEDGER": frozenset({"weapon"})},
    "optimal_length": {"morgue": 11, "library": 12, "greenhouse": 18, "security": 18},  # ACCUSE anywhere
    "first_action": "UP",
    "initial_expected_value": Fraction(59, 4),
    "decoy_text": "A stopped clock was found in the security room.",
}
