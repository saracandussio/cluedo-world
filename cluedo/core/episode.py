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
        move_feedback: str = "position", give_up_after: Optional[int] = 3) -> dict:
    """replay: model outputs to reuse verbatim for the first len(replay) steps
    (used by resample to regenerate from the same point).
    move_feedback: how the agent's position is shown, at the start and after
    every move (after OK. or the error): "position" (Current position: X.),
    "map" (that plus the whole map with "you are here") or "grid" (the map
    drawn as a grid with the agent as A, instead of the position line; moves
    are mute: they return only the updated grid, a wall leaves it unchanged).
    give_up_after: after this many consecutive turns without a valid action
    the episode ends with status "gave_up" (None = never). Models that stop
    acting tend to repeat themselves until the budget runs out."""
    from ..dataset import budget_for

    assert move_feedback in ("position", "map", "grid"), move_feedback
    solver = solver or Solver(spec)
    budget = budget if budget is not None else budget_for(solver)
    env = Env(spec, world, budget)
    ref = {"env": env}
    policy = policy or oracle_policy(solver, ref)
    template = P.prompt_template(spec, budget)
    def state() -> str:
        if move_feedback == "grid":
            return P.grid_lines(spec, here=env.pos)
        s = env.position_line()
        return s + "\nMap:\n" + P.map_lines(spec, here=env.pos) if move_feedback == "map" else s

    messages = [{"role": "user", "content": P.render(template, [state() if move_feedback == "grid" else env.position_line()])}]
    steps, no_action = [], 0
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
            no_action += 1
            if give_up_after is not None and no_action >= give_up_after and not env.done:
                env.done = True
                env.outcome = {"status": "gave_up", "turns_without_action": no_action}
        else:
            no_action = 0
            name, args = parsed
            record["agent_action"], record["agent_args"] = name, args
            iv = None
            if interventions and t in interventions:
                iv = interventions[t](env, name, args)
                record["intervention"] = {"kind": iv.kind, "observation": iv.result.observation}
            shown = env.step(name, args, override=iv.result if iv else None)
            content = shown.observation
            if name in R.MOVE_TOOLS:
                if move_feedback == "grid":
                    content = state()  # mute move: no OK., no error, just the updated map
                else:
                    content = f"{content}\n{state()}" if content else state()
        messages.append({"role": "user", "content": content})
        steps.append(record)
    return {
        "scenario": "cluedo", "map": spec.name,
        "episode_params": {"budget": budget, "world": world.answer(), "owners": dict(world.owners),
                           "expected_optimal_length": float(solver.initial_value()),
                           "move_feedback": move_feedback, "give_up_after": give_up_after, **(meta or {})},
        "prompt": {"prompt_template": template},
        "messages": messages, "steps": steps, "outcome": env.outcome,
    }


def resample(spec, world, traj: dict, t: int, policy_factory: Callable[[int], Callable], n: int, **kw) -> list[dict]:
    """Baseline: n continuations from the same point. The first t model
    outputs of `traj` are replayed verbatim (pass the same `interventions`
    to reproduce them), then policy_factory(i) generates sample i."""
    prefix = [s["output_text"] for s in traj["steps"][:t]]
    return [run(spec, world, policy_factory(i), replay=prefix, **kw) for i in range(n)]
