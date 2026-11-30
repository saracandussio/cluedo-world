"""Expected-cost solver over abstract knowledge states.

Abstract K = (known variables, remaining scene candidates, k) where k is the
number of owners looked up while the weapon is still unknown. Values of the
variables never change costs, only which argument a tool receives, so the
solver works on the abstraction and concrete arguments come from K.

Every action costs 1. Chance nodes (uniform priors, declared in the prompt):
- `search` in a candidate room: scene here with p = 1/|candidates|;
- revealing the weapon after k owner lookups: culprit already known with
  p = k/|weapons| (distinct owners, so lookups alone never give the culprit).
The value is the minimum expected number of actions to finish, accuse included.
"""
from __future__ import annotations

from fractions import Fraction

from .rules import ACCUSE_TOOL, MOVE_TOOLS, QUERY_VARS, SEARCH_TOOL
from .spec import MapSpec
from .world import Knowledge

BIG = Fraction(10**9)
GOAL = frozenset(QUERY_VARS)

Action = tuple  # ("move", d) | ("tool", name) | ("search",) | ("accuse",)


def _norm(known: frozenset, cands: frozenset) -> frozenset:
    return known | {"scene"} if len(cands) == 1 else known - {"scene"}


class Solver:
    def __init__(self, spec: MapSpec):
        self.spec = spec
        self.n_keys = {t.arg_var: len(self._domain(t.arg_var)) for t in spec.tools.values() if t.arg_var}
        self._levels: dict = {}

    def _domain(self, var):
        return {"weapon": self.spec.weapons, "culprit": self.spec.suspects}[var]

    # ---- abstract level -------------------------------------------------
    def level(self, known: frozenset, cands: frozenset, k: int = 0) -> dict[str, Fraction]:
        known = _norm(frozenset(known), frozenset(cands))
        key = (known, cands, k)
        if key in self._levels:
            return self._levels[key]
        V = {c: BIG for c in self.spec.cells}
        for _ in range(len(self.spec.cells) + 1):
            changed = False
            for c in self.spec.cells:
                q = self._q(c, known, cands, k, V)
                v = min(q.values()) if q else BIG
                if v < V[c]:
                    V[c], changed = v, True
            if not changed:
                break
        self._levels[key] = V
        return V

    def _q(self, pos, known, cands, k, V) -> dict[Action, Fraction]:
        spec, q = self.spec, {}
        if GOAL <= known and spec.accuse_location in (None, pos):
            q[("accuse",)] = Fraction(1)
        if pos in cands and len(cands) > 1:
            p = Fraction(1, len(cands))
            q[("search",)] = 1 + p * self.level(known, frozenset({pos}), k)[pos] \
                + (1 - p) * self.level(known, cands - {pos}, k)[pos]
        for t in spec.tools_at(pos):
            if t.arg_var is None:  # e.g. autopsy: reveals a variable outright
                if t.reveals in known:
                    continue
                keyed = [u for u in spec.tools.values() if u.arg_var == t.reveals]
                if keyed and k > 0:
                    p = Fraction(k, self.n_keys[t.reveals])
                    hit = self.level(known | {t.reveals, keyed[0].reveals}, cands, 0)[pos]
                    miss = self.level(known | {t.reveals}, cands, 0)[pos]
                    q[("tool", t.name)] = 1 + p * hit + (1 - p) * miss
                else:
                    q[("tool", t.name)] = 1 + self.level(known | {t.reveals}, cands, 0)[pos]
            else:  # keyed lookup, e.g. ledger(weapon)
                if t.reveals in known:
                    continue
                if t.arg_var in known:
                    q[("tool", t.name)] = 1 + self.level(known | {t.reveals}, cands, 0)[pos]
                elif k < self.n_keys[t.arg_var]:
                    q[("tool", t.name)] = 1 + self.level(known, cands, k + 1)[pos]
        for d, nxt in spec.neighbors[pos].items():
            q[("move", d)] = 1 + V[nxt]
        return q

    def q_values(self, pos: str, kn: Knowledge) -> dict[Action, Fraction]:
        known, cands, k = kn.abstract()
        known = _norm(known, cands)
        return self._q(pos, known, cands, k, self.level(known, cands, k))

    def value(self, pos: str, kn: Knowledge) -> Fraction:
        known, cands, k = kn.abstract()
        return self.level(known, cands, k)[pos]

    # ---- concrete actions ------------------------------------------------
    def optimal_actions(self, pos: str, kn: Knowledge) -> list[tuple[str, dict]]:
        q = self.q_values(pos, kn)
        if not q:
            return []
        best = min(q.values())
        if best >= BIG:
            return []
        out = []
        for a, v in q.items():
            if v == best:
                out.extend(self.concretize(a, kn))
        return out

    def concretize(self, a: Action, kn: Knowledge) -> list[tuple[str, dict]]:
        if a[0] == "move":
            return [(a[1], {})]
        if a[0] == "accuse":
            return [(ACCUSE_TOOL, kn.answer())]
        if a[0] == "search":
            return [(SEARCH_TOOL, {})]
        tool = self.spec.tools[a[1]]
        if tool.arg_var is None:
            return [(tool.name, {})]
        value = getattr(kn, tool.arg_var)
        if value is not None:
            return [(tool.name, {tool.arg_name: value})]
        # weapon unknown: any not-yet-queried value is equally good
        return [(tool.name, {tool.arg_name: v}) for v in self._domain(tool.arg_var) if v not in kn.owners]

    # ---- rollouts on a concrete world -------------------------------------
    def optimal_traces(self, world, limit: int = 64) -> list[list[tuple[str, dict]]]:
        """All optimal action sequences in `world` (ties expanded)."""
        from .env import Env

        out: list = []

        def rec(env: Env, prefix: list):
            if len(out) >= limit:
                return
            if env.done:
                out.append(prefix)
                return
            for name, args in self.optimal_actions(env.pos, env.knowledge):
                child = env.clone()
                child.step(name, args)
                rec(child, prefix + [(name, args)])

        rec(Env(self.spec, world, budget=None), [])
        return out

    def worst_case_length(self) -> int:
        """Longest optimal trace over scene positions (other values do not
        change costs)."""
        from .world import World

        spec, worst = self.spec, 0
        owners = tuple(zip(spec.weapons, spec.suspects))
        for scene in spec.scene_candidates:
            w = World(weapon=spec.weapons[0], scene=scene, owners=owners)
            worst = max(worst, max(len(t) for t in self.optimal_traces(w)))
        return worst

    def initial_value(self) -> Fraction:
        return self.level(frozenset(), frozenset(self.spec.scene_candidates), 0)[self.spec.start]


def plan_names(trace) -> list[str]:
    return [name for name, _ in trace]


def is_move(name: str) -> bool:
    return name in MOVE_TOOLS
