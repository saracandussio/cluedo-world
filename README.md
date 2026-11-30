# cluedo-world

A small, fully controlled multi-hop task for studying an agent's plan (the
sequence of actions it takes) and how it reacts to controlled perturbations of
what it knows. Every ground truth (optimal next action, optimal continuation
after an intervention, dependencies between hops) is computed by a solver,
never annotated by hand.

Its sibling repo `telos-gridworld` has the same solver and intervention API
on a gridworld built on project telos (there, one prompt per step, as in telos).

## Format: one growing conversation

Each episode is a single trace, as in an agentic setup:

```
user:      [instructions, map, actions, answer format] Current position: hall.
assistant: {"action": "UP"}
user:      OK.
           Current position: corridor 1.
...
assistant: {"action": "AUTOPSY"}
user:      Autopsy report: the victim was killed with the knife.
```

The model's answer and the action's output are appended as they are. Moves
return `OK.` plus the position; tools return their output. An intervention
replaces the output appended at one step, and the changed text stays in the
conversation for every later step. The next-action distribution is read at
the forcing point `{"action": "`.

`telos_io.to_telos` exports to telos' trajectory JSON: per step, prefix (the
instructions) + `grid_state` (everything after them in the conversation) +
suffix (generation prompt) is exactly the prompt the model saw, so
`gather_activations` runs on it (grid probes do not apply).

## Rules

- `UP`/`DOWN`/`LEFT`/`RIGHT` move one cell; output `OK.` whatever happens
  (a direction without an exit returns an error and leaves the agent in place).
- `SEARCH` (candidate rooms): whether this room is the crime scene.
- `AUTOPSY` (morgue): the weapon. `LEDGER(weapon)` (library): the owner of
  any weapon, no error for a "wrong" one. Owners are distinct, so owners
  alone never give the culprit; the solver still counts that strategy.
- `ACCUSE(culprit, scene, weapon)`: one attempt, neutral output. Where it works is
  set per map (`accuse_location`, `None` = anywhere); in map_a it works anywhere.
- Uniform priors on scene and weapon, declared; the agent is asked to
  minimise the expected number of actions. Budget = 3 × worst-case optimum.

## map_a

```
          morgue . security        (UP = north)
            .
greenhouse . hall
            .
            .
          library
```

| Scene | Optimal plan | Actions |
| --- | --- | --- |
| morgue | `UP UP SEARCH AUTOPSY DOWN×5 LEDGER ACCUSE` | 11 |
| library | `UP UP SEARCH AUTOPSY DOWN×5 SEARCH LEDGER ACCUSE` | 12 |
| greenhouse, security | library plan + `UP×3 LEFT LEFT SEARCH` before `ACCUSE` | 18 |

`SEARCH` commutes with the room's tool. Expected optimum 14.75; budget 54.
Map shape and room assignment are fixed for now (`--randomize-map` turns on
rotations and reflections).

## Layout

```
cluedo/core/      rules, spec, world (K), solver, env, interventions,
                  prompt (template, render, parse), episode (run + schema),
                  telos_io (export), transforms, tokens
cluedo/maps/      map_a + EXPECTED numbers; registry
cluedo/dataset.py oracle trajectories
scripts/generate.py
tests/test_validity.py
```

To add a map: `cluedo/maps/map_x.py` with `build()` and `EXPECTED`, register
it in `maps/__init__.py`; every test runs on it.

## Usage

```bash
pip install -e . && pytest -q
CLUEDO_TOKENIZER=openai/gpt-oss-20b pytest -q -k tokens   # needs transformers
python scripts/generate.py --map map_a --n 1000
```

```python
from cluedo import maps
from cluedo.core import World, interventions as I
from cluedo.core.episode import run

spec = maps.get("map_a")
w = World("knife", "greenhouse", (("knife", "Adams"), ("poison", "Baker"), ("rope", "Clark")))
traj = run(spec, w)                         # oracle; policy(messages) -> text for a model
traj = run(spec, w, policy=my_model, interventions={3: lambda env, n, a: I.build(
    env, n, a, "counterfactual", world_overrides={"weapon": "rope"})})
```

`policy(messages) -> output_text`. The record holds the whole `messages`
list; each step records `n_messages` (what the model saw), `optimal_actions`,
`astar_actions` (telos name), `agent_action`, `output_text`, `intervention`.

Baseline from the same point: `resample(spec, w, traj, t, policy_factory, n)`
replays the first t outputs verbatim, then samples n continuations.

## Open decisions

- Implausible outputs have no ground truth yet (`intervened_next=None`).
- First-token distinctness must be checked with the real tokenizer.
- Variants: branching on the weapon, hierarchies between variables, passage
  rooms and loops, fog, opaque codes.
