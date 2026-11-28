"""Episode generation, shared by every map. Each record is an oracle
trajectory in the telos-like schema (see core/episode.py); to run a model,
call core.episode.run with your own policy."""
from __future__ import annotations

import random

from . import maps
from .core import rules
from .core.solver import Solver
from .core.transforms import apply
from .core.world import sample_world

FIXED = ("id",)  # map shape and room assignment fixed for now


def budget_for(solver: Solver) -> int:
    return rules.BUDGET_FACTOR * solver.worst_case_length()


def episode(map_name: str, idx: int, rng: random.Random, transforms=FIXED) -> dict:
    from .core.episode import run

    tname = rng.choice(transforms)
    spec = apply(maps.get(map_name), tname)
    world = sample_world(spec, rng)
    traj = run(spec, world, meta={"transform": tname})
    traj["id"] = f"{map_name}-{idx:06d}"
    return traj


def generate(map_name: str, n: int, seed: int = 0, transforms=FIXED) -> list[dict]:
    rng = random.Random(seed)
    return [episode(map_name, i, rng, transforms) for i in range(n)]
