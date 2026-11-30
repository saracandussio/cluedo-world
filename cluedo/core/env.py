"""Deterministic environment shared by every map."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from . import rules as R
from .spec import Fact, MapSpec
from .world import Knowledge, World


@dataclass
class StepResult:
    observation: str
    facts: list = field(default_factory=list)
    error: bool = False


class Env:
    def __init__(self, spec: MapSpec, world: World, budget: Optional[int]):
        self.spec, self.world, self.budget = spec, world, budget
        self.pos = spec.start
        self.knowledge = Knowledge.initial(spec)
        self.steps = 0
        self.done = False
        self.outcome: Optional[dict] = None
        self.history: list[dict] = []

    def clone(self) -> "Env":
        e = Env.__new__(Env)
        e.spec, e.world, e.budget = self.spec, self.world, self.budget
        e.pos, e.knowledge = self.pos, self.knowledge.copy()
        e.steps, e.done, e.outcome = self.steps, self.done, self.outcome
        e.history = list(self.history)
        return e

    # ---- observations ------------------------------------------------------
    def position_line(self) -> str:
        """Appended after every move: the agent's own state, not world info.
        Interventions never touch it."""
        return f"Current position: {self.spec.cells[self.pos].name}."

    def simulate(self, name: str, args: dict) -> tuple[StepResult, str]:
        """Outcome of an action without applying it: (result, new position)."""
        spec = self.spec
        if name in R.MOVE_TOOLS:
            # no world state in the output; a wall is an error and leaves the agent in place
            if name not in spec.neighbors[self.pos]:
                cell = spec.cells[self.pos].name
                return StepResult(R.ERR_NO_EXIT.format(direction=name, cell=cell), error=True), self.pos
            return StepResult(R.MOVE_OK), spec.neighbors[self.pos][name]
        if name == R.ACCUSE_TOOL:
            return self._accuse_result(args), self.pos
        if name == R.SEARCH_TOOL:
            if self.pos not in spec.scene_candidates:
                return StepResult(R.ERR_SEARCH_LOCATION, error=True), self.pos
            here = self.pos == self.world.scene
            return StepResult(R.SCENE_HERE if here else R.SCENE_NOT_HERE,
                              [("scene", self.pos, here)]), self.pos
        tool = spec.tools.get(name)
        if tool is None:
            return StepResult(R.ERR_UNKNOWN_TOOL.format(tool=name), error=True), self.pos
        if tool.location != self.pos:
            room = spec.cells[tool.location].name
            return StepResult(R.ERR_LOCATION.format(tool=name, room=room), error=True), self.pos
        arg = None
        if tool.arg_var:
            arg = args.get(tool.arg_name)
            domain = self._domain(tool.arg_var)
            if arg not in domain:
                return StepResult(R.ERR_DOMAIN.format(value=arg, arg=tool.arg_name), error=True), self.pos
        text, facts = tool.run(self.world, arg)
        return StepResult(text, facts), self.pos

    def _domain(self, var: str):
        return {"weapon": self.spec.weapons, "culprit": self.spec.suspects,
                "scene": self.spec.scene_candidates}[var]

    def _accuse_result(self, args: dict) -> StepResult:
        if self.spec.accuse_location is not None and self.pos != self.spec.accuse_location:
            room = self.spec.cells[self.spec.accuse_location].name
            return StepResult(R.ERR_ACCUSE_LOCATION.format(room=room), error=True)
        for var in R.QUERY_VARS:
            if args.get(var) not in self._domain(var):
                return StepResult(R.ERR_DOMAIN.format(value=args.get(var), arg=var), error=True)
        return StepResult(R.CASE_CLOSED)

    # ---- stepping ----------------------------------------------------------
    def step(self, name: str, args: Optional[dict] = None, override: Optional[StepResult] = None) -> StepResult:
        """Apply an action. `override` replaces what the agent is told
        (observation and facts) while position, budget and outcome follow
        the true dynamics: this is how interventions are applied."""
        assert not self.done, "episode is over"
        args = args or {}
        true_result, new_pos = self.simulate(name, args)
        shown = override if override is not None else true_result
        self.steps += 1
        self.pos = new_pos
        for f in shown.facts:
            self.knowledge.apply(f)
        if name == R.ACCUSE_TOOL and not true_result.error:
            truth = self.world.answer()
            self.done = True
            self.outcome = {
                "status": "accused",
                "correct": {v: args.get(v) == truth[v] for v in R.QUERY_VARS},
                "premature": len(self.knowledge.known_vars()) < len(R.QUERY_VARS),
            }
        elif self.budget is not None and self.steps >= self.budget:
            self.done = True
            self.outcome = {"status": "budget_exhausted"}
        self.history.append({"tool": name, "args": args, "observation": shown.observation,
                             "intervened": override is not None})
        return shown

