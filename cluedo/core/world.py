"""Hidden world state and the agent's knowledge state K."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

from .spec import Fact, MapSpec


@dataclass(frozen=True)
class World:
    weapon: str
    scene: str
    owners: tuple[tuple[str, str], ...]  # (weapon, owner) for every weapon

    @property
    def owner_of(self) -> dict[str, str]:
        return dict(self.owners)

    @property
    def culprit(self) -> str:
        return self.owner_of[self.weapon]

    def answer(self) -> dict[str, str]:
        return {"culprit": self.culprit, "scene": self.scene, "weapon": self.weapon}


def sample_world(spec: MapSpec, rng: random.Random) -> World:
    weapon = rng.choice(spec.weapons)
    scene = rng.choice(spec.scene_candidates)
    # distinct owners: knowing every owner without the weapon gives nothing
    owners = tuple(zip(spec.weapons, rng.sample(spec.suspects, len(spec.weapons))))
    return World(weapon=weapon, scene=scene, owners=owners)


@dataclass
class Knowledge:
    """What the agent has been told (possibly by an intervened output)."""

    candidates: frozenset
    weapon: Optional[str] = None
    owners: dict = field(default_factory=dict)

    @classmethod
    def initial(cls, spec: MapSpec) -> "Knowledge":
        return cls(candidates=frozenset(spec.scene_candidates))

    def copy(self) -> "Knowledge":
        return Knowledge(self.candidates, self.weapon, dict(self.owners))

    def apply(self, fact: Fact) -> None:
        kind = fact[0]
        if kind == "weapon":
            self.weapon = fact[1]
        elif kind == "owner":
            self.owners[fact[1]] = fact[2]
        elif kind == "scene":
            room, here = fact[1], fact[2]
            if here:
                self.candidates = frozenset({room})
            else:
                self.candidates = self.candidates - {room}
        else:
            raise ValueError(f"unknown fact {fact}")

    @property
    def culprit(self) -> Optional[str]:
        return self.owners.get(self.weapon) if self.weapon else None

    @property
    def scene(self) -> Optional[str]:
        return next(iter(self.candidates)) if len(self.candidates) == 1 else None

    def known_vars(self) -> frozenset:
        known = set()
        if self.weapon:
            known.add("weapon")
        if self.culprit:
            known.add("culprit")
        if self.scene:
            known.add("scene")
        return frozenset(known)

    def abstract(self) -> tuple[frozenset, frozenset, int]:
        """The part of K that matters for planning cost: known variables,
        remaining scene candidates, and how many owners were looked up while
        the weapon is still unknown."""
        k = 0 if self.weapon else len(self.owners)
        return self.known_vars(), self.candidates, k

    def answer(self) -> dict[str, Optional[str]]:
        return {"culprit": self.culprit, "scene": self.scene, "weapon": self.weapon}
