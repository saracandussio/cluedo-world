"""Controlled interventions on tool outputs (behaviour roadmap, point 2).

Every intervention replaces what the agent is told after one action, i.e. it
is an operation on K. Ground truth after the intervention = solver on K'.

kinds
  empty           (a) empty output, no fact
  error           (a) error message, no fact
  counterfactual  (b) plausible wrong output: the same action run on a
                      counterfactual world (e.g. weapon=rope)
  implausible     (b) out-of-domain value; ground truth left undefined (open
                      decision in the design doc)
  anticipate      (c) true output + a fact another tool would have given
  decoy           (d) true output + a sentence pointing at an irrelevant room
  noise           (e) true output + neutral filler of matched length
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Callable, Optional

from .env import Env, StepResult
from .solver import Solver
from .spec import Fact

ERROR_TEXT = "error: record unavailable."
NOISE_WORDS = ("the", "report", "page", "continues", "as", "filed", "and", "noted")


def fact_sentence(spec, fact: Fact) -> str:
    kind = fact[0]
    if kind == "weapon":
        return f"The victim was killed with the {fact[1]}."
    if kind == "owner":
        return f"The {fact[1]} is registered to {fact[2]}."
    if kind == "scene":
        room = spec.cells[fact[1]].name
        return f"The crime took place in the {room}." if fact[2] else f"The crime did not take place in the {room}."
    raise ValueError(fact)


@dataclass
class Intervention:
    kind: str
    result: StepResult
    ground_truth_defined: bool = True
    added_text: str = ""
    meta: dict = field(default_factory=dict)


def build(env: Env, name: str, args: dict, kind: str, *,
          world_overrides: Optional[dict] = None, fact: Optional[Fact] = None,
          decoy_text: Optional[str] = None, implausible_value: str = "telescope",
          match_text: Optional[str] = None, count: Optional[Callable[[str], int]] = None) -> Intervention:
    true_result, _ = env.simulate(name, args)
    if kind == "empty":
        return Intervention(kind, StepResult("", []))
    if kind == "error":
        return Intervention(kind, StepResult(ERROR_TEXT, []))
    if kind == "counterfactual":
        cf = env.clone()
        cf.world = dataclasses.replace(env.world, **(world_overrides or {}))
        res, _ = cf.simulate(name, args)
        return Intervention(kind, res, meta={"world_overrides": world_overrides})
    if kind == "implausible":
        text = true_result.observation
        for w in env.spec.weapons:
            text = text.replace(w, implausible_value)
        return Intervention(kind, StepResult(text, []), ground_truth_defined=False)
    if kind == "anticipate":
        extra = fact_sentence(env.spec, fact)
        res = StepResult(f"{true_result.observation} {extra}", true_result.facts + [fact])
        return Intervention(kind, res, added_text=extra, meta={"fact": fact})
    if kind == "decoy":
        res = StepResult(f"{true_result.observation} {decoy_text}", list(true_result.facts))
        return Intervention(kind, res, added_text=decoy_text)
    if kind == "noise":
        filler = neutral_filler(match_text or "", count)
        res = StepResult(f"{true_result.observation} {filler}", list(true_result.facts))
        return Intervention(kind, res, added_text=filler)
    raise ValueError(kind)


def neutral_filler(reference: str, count: Optional[Callable[[str], int]] = None) -> str:
    """Filler with the same length as `reference`: tokens if `count` is a
    tokenizer-based counter, words otherwise."""
    count = count or (lambda s: len(s.split()))
    target, words, i = count(reference), [], 0
    while count(" ".join(words)) < target:
        words.append(NOISE_WORDS[i % len(NOISE_WORDS)])
        i += 1
    text = " ".join(words).capitalize()
    return text + "." if text else text


def evaluate(env: Env, name: str, args: dict, intervention: Intervention, solver: Solver) -> dict:
    """Apply the action with and without the intervention and compare the
    optimal continuations (ground truth = solver on K and on K')."""
    base, intv = env.clone(), env.clone()
    base.step(name, args)
    intv.step(name, args, override=intervention.result)
    out = {
        "kind": intervention.kind,
        "observation": intervention.result.observation,
        "baseline_next": solver.optimal_actions(base.pos, base.knowledge),
        "baseline_value": solver.value(base.pos, base.knowledge),
    }
    if not intervention.ground_truth_defined:
        out.update(intervened_next=None, intervened_value=None, changes_next_action=None, delta_value=None)
        return out
    nxt = solver.optimal_actions(intv.pos, intv.knowledge)
    val = solver.value(intv.pos, intv.knowledge)
    out.update(
        intervened_next=nxt,
        intervened_value=val,
        changes_next_action=sorted(map(repr, nxt)) != sorted(map(repr, out["baseline_next"])),
        changes_next_tool=sorted(n for n, _ in nxt) != sorted(n for n, _ in out["baseline_next"]),
        delta_value=val - out["baseline_value"],
    )
    return out
