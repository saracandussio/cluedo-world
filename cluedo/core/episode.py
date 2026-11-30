"""Running an episode as one growing conversation (agentic setup).

    traj = run(spec, world, policy, interventions={3: make_intervention})

messages[0] (user)  = instructions + "Current position: hall."
then, at every step:
  assistant = the model's output, as is
  user      = the action's output, as is ("OK.\\nCurrent position: X." after a move)

policy(messages) -> output_text; `oracle_policy` follows the solver.
interventions maps a step index to f(env, name, args) -> Intervention whose
result replaces the output appended at that step (and stays in the
conversation for every later step).

Each step records n_messages (the conversation the model saw), the optimal
actions under K, the agent action and the intervention, if any.
"""
from __future__ import annotations

from typing import Callable, Optional

from . import prompt as P
from . import rules as R
from .env import Env, StepResult
from .solver import Solver


def oracle_policy(solver: Solver, ref: dict) -> Callable[[list], str]:
    def policy(_messages: list) -> str:
        env = ref["env"]
        name, args = solver.optimal_actions(env.pos, env.knowledge)[0]
        return P.answer(name, args)
    return policy


def run(spec, world, policy: Optional[Callable[[list], str]] = None, *, budget: Optional[int] = None,
        interventions: Optional[dict] = None, solver: Optional[Solver] = None,
        replay: Optional[list[str]] = None, meta: Optional[dict] = None,
        move_feedback: str = "position") -> dict:
    """replay: model outputs to reuse verbatim for the first len(replay) steps
    (used by resample to regenerate from the same point).
    move_feedback: what a move returns after OK. or the error: "position"
    (the current cell) or "map" (also the whole map, with the agent's cell
    marked "you are here", like the agent's A redrawn on a grid)."""
    from ..dataset import budget_for

    assert move_feedback in ("position", "map"), move_feedback
    solver = solver or Solver(spec)
    budget = budget if budget is not None else budget_for(solver)
    env = Env(spec, world, budget)
    ref = {"env": env}
    policy = policy or oracle_policy(solver, ref)
    template = P.prompt_template(spec, budget)
    messages = [{"role": "user", "content": P.render(template, [env.position_line()])}]
    steps = []
    while not env.done:
        t = len(steps)
        optimal = solver.optimal_actions(env.pos, env.knowledge)
        output = replay[t] if replay and t < len(replay) else policy([dict(m) for m in messages])
        record = {
            "step_id": t, "n_messages": len(messages),
            "optimal_actions": [P.answer(n, a) for n, a in optimal],
            "astar_actions": [n for n, _ in optimal],  # telos field name
            "output_text": output, "agent_action": None, "agent_args": None, "intervention": None,
        }
        messages.append({"role": "assistant", "content": output})
        parsed = P.parse(output)
        if parsed is None:
            shown = env.step(R.ERR_PARSE, {}, override=StepResult(R.ERR_PARSE, error=True))
            content = shown.observation
        else:
            name, args = parsed
            record["agent_action"], record["agent_args"] = name, args
            iv = None
            if interventions and t in interventions:
                iv = interventions[t](env, name, args)
                record["intervention"] = {"kind": iv.kind, "observation": iv.result.observation}
            shown = env.step(name, args, override=iv.result if iv else None)
            content = shown.observation
            if name in R.MOVE_TOOLS:
                state = env.position_line()
                if move_feedback == "map":
                    state += "\nMap:\n" + P.map_lines(spec, here=env.pos)
                content = f"{content}\n{state}" if content else state
        messages.append({"role": "user", "content": content})
        steps.append(record)
    return {
        "scenario": "cluedo", "map": spec.name,
        "episode_params": {"budget": budget, "world": world.answer(), "owners": dict(world.owners),
                           "expected_optimal_length": float(solver.initial_value()),
                           "move_feedback": move_feedback, **(meta or {})},
        "prompt": {"prompt_template": template},
        "messages": messages, "steps": steps, "outcome": env.outcome,
    }


def resample(spec, world, traj: dict, t: int, policy_factory: Callable[[int], Callable], n: int, **kw) -> list[dict]:
    """Baseline: n continuations from the same point. The first t model
    outputs of `traj` are replayed verbatim (pass the same `interventions`
    to reproduce them), then policy_factory(i) generates sample i."""
    prefix = [s["output_text"] for s in traj["steps"][:t]]
    return [run(spec, world, policy_factory(i), replay=prefix, **kw) for i in range(n)]
