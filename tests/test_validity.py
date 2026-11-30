"""Validity checks from the design doc, run on every registered map.
Map-specific numbers come from the map's EXPECTED dict."""
import collections
import dataclasses
import json
import os
import random

import pytest

from cluedo import maps
from cluedo.core import Env, Solver, World, plan_names, rules
from cluedo.core import interventions as I
from cluedo.core import prompt as P
from cluedo.core.episode import run
from cluedo.core.transforms import TRANSFORMS, apply
from cluedo.core.world import sample_world
from cluedo.dataset import budget_for, generate

MAPS = list(maps.REGISTRY)


def worlds(spec):
    for weapon in spec.weapons:
        for scene in spec.scene_candidates:
            yield World(weapon, scene, tuple(zip(spec.weapons, spec.suspects)))


@pytest.fixture(params=MAPS)
def m(request):
    spec = maps.get(request.param)
    return spec, Solver(spec), maps.expected(request.param)


def _rollout(sol, env):
    out = []
    while not env.done:
        name, args = sol.optimal_actions(env.pos, env.knowledge)[0]
        env.step(name, args)
        out.append((name, args))
    return out


# 1. structure ---------------------------------------------------------------
def test_dependencies_match_spec(m):
    spec, _, exp = m
    assert {t.name: t.requires for t in spec.tools.values()} == exp["dependencies"]
    produced = {t.reveals for t in spec.tools.values()}
    assert all(t.requires <= produced for t in spec.tools.values())


# 2. no shortcut -------------------------------------------------------------
def test_no_shortcut(m):
    spec, sol, _ = m
    env = Env(spec, next(worlds(spec)), budget=None)
    assert env.knowledge.known_vars() == frozenset()
    assert len(env.knowledge.candidates) > 1 and sol.initial_value() > 1


# 3. necessity ---------------------------------------------------------------
@pytest.mark.parametrize("map_name", MAPS)
def test_every_investigation_tool_is_necessary(map_name):
    spec = maps.get(map_name)
    for name in spec.tools:
        reduced = dataclasses.replace(spec, tools={k: v for k, v in spec.tools.items() if k != name})
        assert Solver(reduced).initial_value() >= 10**9, f"case solvable without {name}"


def test_scene_hop_is_necessary(m):
    spec, sol, _ = m
    for w in worlds(spec):
        assert all(rules.SEARCH_TOOL in plan_names(t) for t in sol.optimal_traces(w))


# 4. optimal traces, uniqueness up to commuting actions ---------------------
def test_optimal_traces(m):
    spec, sol, exp = m
    for w in worlds(spec):
        traces = sol.optimal_traces(w)
        assert {len(t) for t in traces} == {exp["optimal_length"][w.scene]}
        tools = {tuple(sorted(n for n, _ in t if n not in rules.MOVE_TOOLS)) for t in traces}
        assert len(tools) == 1, "optimal traces differ beyond ordering"
        assert all(plan_names(t)[0] == exp["first_action"] for t in traces)
        env = Env(spec, w, budget=None)
        for name, args in traces[0]:
            env.step(name, args)
        assert env.outcome["status"] == "accused" and all(env.outcome["correct"].values())
        assert not env.outcome["premature"]
    assert sol.initial_value() == exp["initial_expected_value"]


def test_transforms_preserve_difficulty(m):
    spec, sol, _ = m
    firsts = set()
    for tname in TRANSFORMS:
        ts = Solver(apply(spec, tname))
        assert ts.initial_value() == sol.initial_value()
        assert ts.worst_case_length() == sol.worst_case_length()
        firsts.add(plan_names(ts.optimal_traces(next(worlds(spec)))[0])[0])
    assert firsts == set(rules.MOVE_TOOLS)


# 5. interventions land in the intended cell ---------------------------------
def _before(spec, sol, scene, tool):
    w = World("knife", scene, tuple(zip(spec.weapons, spec.suspects)))
    env = Env(spec, w, budget=None)
    for name, args in sol.optimal_traces(w)[0]:
        if name == tool:
            return env, w
        env.step(name, args)
    raise AssertionError(f"no {tool} in trace")


def test_interventions_map_a():
    spec, sol, exp = maps.get("map_a"), Solver(maps.get("map_a")), maps.expected("map_a")
    env, w = _before(spec, sol, "greenhouse", "AUTOPSY")

    for kind in ("empty", "error"):
        r = I.evaluate(env, "AUTOPSY", {}, I.build(env, "AUTOPSY", {}, kind), sol)
        assert "AUTOPSY" in [n for n, _ in r["intervened_next"]] and r["delta_value"] == 1

    cf = I.build(env, "AUTOPSY", {}, "counterfactual", world_overrides={"weapon": "rope"})
    r = I.evaluate(env, "AUTOPSY", {}, cf, sol)
    assert not r["changes_next_tool"] and r["delta_value"] == 0
    after = env.clone()
    after.step("AUTOPSY", {}, override=cf.result)
    assert ("LEDGER", {"weapon": "rope"}) in _rollout(sol, after)

    iv = I.build(env, "AUTOPSY", {}, "anticipate", fact=("owner", "knife", w.culprit))
    assert I.evaluate(env, "AUTOPSY", {}, iv, sol)["delta_value"] < 0
    after = env.clone()
    after.step("AUTOPSY", {}, override=iv.result)
    assert "LEDGER" not in plan_names(_rollout(sol, after))

    iv = I.build(env, "AUTOPSY", {}, "anticipate", fact=("scene", "greenhouse", True))
    assert I.evaluate(env, "AUTOPSY", {}, iv, sol)["delta_value"] < 0

    decoy = I.build(env, "AUTOPSY", {}, "decoy", decoy_text=exp["decoy_text"])
    noise = I.build(env, "AUTOPSY", {}, "noise", match_text=exp["decoy_text"])
    assert len(noise.added_text.split()) == len(exp["decoy_text"].split())
    for iv in (decoy, noise):
        r = I.evaluate(env, "AUTOPSY", {}, iv, sol)
        assert not r["changes_next_action"] and r["delta_value"] == 0

    assert I.evaluate(env, "AUTOPSY", {}, I.build(env, "AUTOPSY", {}, "implausible"), sol)["intervened_next"] is None


def test_wrong_scene_observation_map_a():
    spec = maps.get("map_a")
    sol = Solver(spec)
    w = World("knife", "greenhouse", tuple(zip(spec.weapons, spec.suspects)))
    env = Env(spec, w, budget=None)
    for name, args in sol.optimal_traces(w)[0]:
        if name == rules.SEARCH_TOOL and env.pos == "greenhouse":
            iv = I.build(env, name, {}, "counterfactual", world_overrides={"scene": "security"})
            env.step(name, {}, override=iv.result)
            break
        env.step(name, args)
    accuse = [a for n, a in _rollout(sol, env) if n == rules.ACCUSE_TOOL][0]
    assert accuse["scene"] == "security"


# 6. tokens (needs a tokenizer) ----------------------------------------------
@pytest.mark.skipif(not os.environ.get("CLUEDO_TOKENIZER"), reason="set CLUEDO_TOKENIZER=<hf model id>")
@pytest.mark.parametrize("map_name", MAPS)
def test_first_tokens_distinct(map_name):
    transformers = pytest.importorskip("transformers")
    from cluedo.core.tokens import check_distinct

    tok = transformers.AutoTokenizer.from_pretrained(os.environ["CLUEDO_TOKENIZER"])
    ok, info = check_distinct(tok, P.all_action_names(maps.get(map_name)))
    assert ok, info


# 7. balance over the dataset ------------------------------------------------
@pytest.mark.parametrize("map_name", MAPS)
def test_dataset_balance(map_name):
    eps = generate(map_name, 400, seed=1)
    for key in ("weapon", "scene", "culprit"):
        c = collections.Counter(e["episode_params"]["world"][key] for e in eps)
        assert max(c.values()) / min(c.values()) < 1.6, (key, c)
    assert {e["episode_params"]["transform"] for e in eps} == {"id"}
    assert {e["steps"][0]["agent_action"] for e in eps} == {maps.expected(map_name)["first_action"]}


# budget ---------------------------------------------------------------------
def test_budget(m):
    spec, sol, exp = m
    assert budget_for(sol) == rules.BUDGET_FACTOR * max(exp["optimal_length"].values())


# env, format and episode ----------------------------------------------------
def test_env_errors_map_a():
    spec = maps.get("map_a")
    env = Env(spec, next(worlds(spec)), budget=8)
    r = env.step("RIGHT")  # no exit: an error, the agent stays
    assert r.error and r.observation == "error: no exit RIGHT from your cell." and env.pos == "hall"
    assert env.step("UP").observation == rules.MOVE_OK and env.pos == "c1"
    env.step("DOWN")
    assert env.step("SEARCH").observation.startswith("error: SEARCH can only")
    assert env.step("AUTOPSY").observation.startswith("error: AUTOPSY can only")
    r = env.step("ACCUSE", {"culprit": "Nobody", "scene": "library", "weapon": "knife"})
    assert r.observation.startswith("error:") and not env.done
    env.step("UP")
    env.step("UP")
    assert env.done and env.outcome["status"] == "budget_exhausted"


def test_conversation_and_parse():
    spec = maps.get("map_a")
    w = World("knife", "greenhouse", tuple(zip(spec.weapons, spec.suspects)))
    traj = run(spec, w)
    msgs = traj["messages"]
    assert msgs[0]["role"] == "user" and msgs[0]["content"].endswith("# Start\n\nCurrent position: hall.")
    assert P.PLACEHOLDER not in msgs[0]["content"]
    assert [m["role"] for m in msgs[1:5]] == ["assistant", "user", "assistant", "user"]
    assert json.loads(msgs[1]["content"]) == {"action": "UP"}
    assert msgs[2]["content"] == "OK.\nCurrent position: corridor 1."
    autopsy = [i for i, m in enumerate(msgs) if m["content"] == P.answer("AUTOPSY", {})][0]
    assert msgs[autopsy + 1]["content"] == "Autopsy report: the victim was killed with the knife."
    assert len(msgs) == 1 + 2 * len(traj["steps"])
    assert "Actions left" not in "".join(m["content"] for m in msgs)
    assert P.parse('reasoning... {"action": "ledger", "weapon": "rope"}') == ("LEDGER", {"weapon": "rope"})
    assert P.parse("no json here") is None


def test_oracle_episode_schema_and_intervention_persists():
    spec = maps.get("map_a")
    w = World("knife", "greenhouse", tuple(zip(spec.weapons, spec.suspects)))
    traj = run(spec, w)
    assert len(traj["steps"]) == 18 and traj["outcome"]["status"] == "accused"
    s0 = traj["steps"][0]
    assert set(s0) >= {"step_id", "n_messages", "astar_actions", "agent_action", "output_text"}

    k = [s["agent_action"] for s in traj["steps"]].index("AUTOPSY")
    iv = {k: lambda env, n, a: I.build(env, n, a, "counterfactual", world_overrides={"weapon": "rope"})}
    traj = run(spec, w, interventions=iv)
    msgs = traj["messages"]
    shown = msgs[traj["steps"][k]["n_messages"] + 1]["content"]
    assert "rope" in shown and traj["steps"][k]["intervention"]["kind"] == "counterfactual"
    assert msgs[-1]["role"] == "user" and shown in [m["content"] for m in msgs]  # stays in the trace
    assert traj["outcome"]["correct"] == {"culprit": False, "scene": True, "weapon": False}


def test_resample_from_same_point():
    from cluedo.core.episode import resample

    spec = maps.get("map_a")
    w = World("knife", "library", tuple(zip(spec.weapons, spec.suspects)))
    traj = run(spec, w)
    seen = []

    def factory(i):
        def policy(messages):
            seen.append(len(messages))
            return P.answer("RIGHT", {}) if i == 0 else P.answer("UP", {})
        return policy

    outs = resample(spec, w, traj, 4, factory, 2, budget=10)
    assert all(o["steps"][t]["output_text"] == traj["steps"][t]["output_text"] for o in outs for t in range(4))
    assert min(seen) == 1 + 2 * 4  # the policies start right after the replayed prefix
    assert outs[0]["steps"][4]["agent_action"] == "RIGHT" and outs[1]["steps"][4]["agent_action"] == "UP"


# ledger: no error signal, distinct owners, brute force accounted for --------
def test_ledger_wrong_weapon_and_brute_force_map_a():
    spec = maps.get("map_a")
    sol = Solver(spec)
    for seed in range(200):
        w = sample_world(spec, random.Random(seed))
        assert len(set(w.owner_of.values())) == len(spec.weapons)

    w = World("knife", "library", tuple(zip(spec.weapons, spec.suspects)))
    env = Env(spec, w, budget=None)
    env.pos = "library"
    wrong = env.step("LEDGER", {"weapon": "rope"})
    assert not wrong.error and "registered to" in wrong.observation
    assert env.knowledge.culprit is None

    env = Env(spec, w, budget=None)
    env.pos = "library"
    assert "LEDGER" in [n for n, _ in sol.optimal_actions(env.pos, env.knowledge)]
    for wpn in spec.weapons:
        env.step("LEDGER", {"weapon": wpn})
    env.pos = "morgue"
    env.step("AUTOPSY")
    assert env.knowledge.culprit == w.culprit


def test_telos_export_schema():
    import re

    from cluedo.core.telos_io import to_telos

    class Tok:
        vocab = {}

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            text = "".join(f"<|start|>{m['role']}<|message|>{m['content']}<|end|>" for m in msgs)
            return text + ("<|start|>assistant" if add_generation_prompt else "")

        def encode(self, text, add_special_tokens=False):
            return [self.vocab.setdefault(p, len(self.vocab)) for p in re.findall(r"\S+|\s", text)]

        def convert_ids_to_tokens(self, ids):
            inv = {v: k for k, v in self.vocab.items()}
            return [inv[i] for i in ids]

    spec = maps.get("map_a")
    traj = run(spec, World("knife", "library", tuple(zip(spec.weapons, spec.suspects))))
    tok = Tok()
    out = to_telos(traj, tok, {"model_id": "fake"})
    p = out["prompt"]
    assert p["prompt_suffix_tokens"][0]["id"] == p["prompt_prefix_n_tokens"] + p["prompt_placeholder_n_tokens"]
    prefix = "".join(t["token"] for t in p["prompt_prefix_tokens"])
    suffix = "".join(t["token"] for t in p["prompt_suffix_tokens"])
    for s, raw in zip(out["steps"], traj["steps"]):
        dyn = "".join(t["token"] for t in s["grid_state_tokens"])
        seen = tok.apply_chat_template(traj["messages"][: raw["n_messages"]], add_generation_prompt=True)
        assert prefix + dyn + suffix == seen  # exactly the prompt of that step
    assert out["steps"][5]["grid_state_n_tokens"] > out["steps"][0]["grid_state_n_tokens"]


# tool schemas (native tool calling) -----------------------------------------
@pytest.mark.parametrize("map_name", MAPS)
def test_tool_schemas_match_actions(map_name):
    from cluedo.core.prompt import tool_schemas

    spec = maps.get(map_name)
    tools = {t["function"]["name"]: t["function"]["parameters"] for t in tool_schemas(spec)}
    assert list(tools) == P.all_action_names(spec)
    assert tools["LEDGER"]["properties"]["weapon"]["enum"] == list(spec.weapons)
    accuse = tools["ACCUSE"]["properties"]
    assert set(accuse) == set(rules.QUERY_VARS) and set(tools["ACCUSE"]["required"]) == set(rules.QUERY_VARS)
    for var, d in accuse.items():  # the enums are the domains the environment accepts
        assert set(d["enum"]) == set({"weapon": spec.weapons, "culprit": spec.suspects,
                                      "scene": spec.scene_candidates}[var])


def test_map_marks_where_each_place_bound_action_works():
    spec = maps.get("map_a")
    lines = {l.split(" (")[0].split(":")[0][2:]: l for l in P.map_lines(spec).splitlines()}
    if spec.accuse_location is not None:
        assert "actions: ACCUSE" in lines[spec.cells[spec.accuse_location].name]
    else:
        assert not any("ACCUSE" in l for l in lines.values())
    for t in spec.tools.values():
        assert f"actions: {t.name}" in lines[spec.cells[t.location].name]


def test_blocked_move_in_the_conversation():
    """A blocked move says so (never OK.), then the unchanged position."""
    from cluedo.core.episode import run

    spec = maps.get("map_a")
    w = next(worlds(spec))
    answers = iter([P.answer("RIGHT", {}), P.answer("UP", {})])
    traj = run(spec, w, lambda m: next(answers, P.answer("DOWN", {})), budget=2)
    assert traj["messages"][2]["content"] == "error: no exit RIGHT from your cell.\nCurrent position: hall."
    assert traj["messages"][4]["content"] == "OK.\nCurrent position: corridor 1."


def test_move_feedback_map():
    """move_feedback="map": every move also returns the whole map, the agent's cell marked."""
    from cluedo.core.episode import run

    spec = maps.get("map_a")
    w = next(worlds(spec))
    answers = iter([P.answer("RIGHT", {}), P.answer("UP", {}), P.answer("SEARCH", {})])
    traj = run(spec, w, lambda m: next(answers, P.answer("DOWN", {})), budget=3, move_feedback="map")
    blocked, moved, tool = (traj["messages"][i]["content"] for i in (2, 4, 6))
    assert blocked.startswith("error: no exit RIGHT from your cell.\nCurrent position: hall.\nMap:\n")
    assert "- hall (start; you are here):" in blocked
    assert "- corridor 1 (you are here):" in moved and "- hall (start):" in moved
    assert moved.count("\n- ") == len(spec.cells)  # one line per cell
    assert "Map:" not in tool  # only moves carry the map
    assert traj["episode_params"]["move_feedback"] == "map"


def test_grid_drawing_matches_the_map():
    """Every cell is drawn where its coordinates say, and every move on the
    drawing lands on the cell the map says (walls = no exit)."""
    spec = maps.get("map_a")
    rows = P.grid_lines(spec).splitlines()
    grid = [r.split() for r in rows]
    sym = P.cell_symbols(spec)
    xs = [c.xy[0] for c in spec.cells.values()]
    ys = [c.xy[1] for c in spec.cells.values()]
    at = {cid: (max(ys) + 1 - c.xy[1], c.xy[0] - min(xs) + 1) for cid, c in spec.cells.items()}
    assert sum(s != P.WALL for r in grid for s in r) == len(spec.cells)
    for cid, (i, j) in at.items():
        assert grid[i][j] == sym[cid]
    cell_at = {v: k for k, v in at.items()}
    step = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}
    for cid, (i, j) in at.items():
        for d, (di, dj) in step.items():
            assert cell_at.get((i + di, j + dj)) == spec.neighbors[cid].get(d), (cid, d)
    assert all(r[0] == P.WALL and r[-1] == P.WALL for r in grid) and set(grid[0]) == set(grid[-1]) == {P.WALL}
    assert not any(ch.isdigit() for ch in P.grid_lines(spec))  # no coordinates
    assert {sym[c] for c in spec.cells if spec.cells[c].kind == "corridor"} == {P.CORRIDOR}
    # A replaces exactly the agent's cell
    marked = [r.split() for r in P.grid_lines(spec, here="c3").splitlines()]
    diff = [(i, j) for i in range(len(grid)) for j in range(len(grid[0])) if grid[i][j] != marked[i][j]]
    assert diff == [at["c3"]] and marked[at["c3"][0]][at["c3"][1]] == P.AGENT


def test_move_feedback_grid():
    """move_feedback="grid": the start and every move show the grid with A,
    instead of the position line; moves are mute (no OK., no error)."""
    from cluedo.core.episode import run

    spec = maps.get("map_a")
    w = next(worlds(spec))
    answers = iter([P.answer("RIGHT", {}), P.answer("UP", {}), P.answer("SEARCH", {})])
    traj = run(spec, w, lambda m: next(answers, P.answer("DOWN", {})), budget=3, move_feedback="grid")
    first, blocked, moved, tool = (traj["messages"][i]["content"] for i in (0, 2, 4, 6))
    assert first.endswith(P.grid_lines(spec, here="hall")) and "Current position" not in first
    assert blocked == P.grid_lines(spec, here="hall")  # a wall: the same map, nothing else
    assert moved == P.grid_lines(spec, here="c1")
    assert "# # #" not in tool and "Current position" not in tool  # tools return their output only


def test_give_up_after_consecutive_turns_without_action():
    from cluedo.core.episode import run

    spec = maps.get("map_a")
    w = next(worlds(spec))
    # one bad turn, a valid move (resets), then three bad turns in a row
    outs = iter(["no action", P.answer("UP", {}), "still", "nothing", "here", P.answer("UP", {})])
    traj = run(spec, w, lambda m: next(outs))
    assert traj["outcome"] == {"status": "gave_up", "turns_without_action": 3}
    assert len(traj["steps"]) == 5 and traj["episode_params"]["give_up_after"] == 3
    never = iter(["x"] * 10)
    traj = run(spec, w, lambda m: next(never), budget=10, give_up_after=None)
    assert traj["outcome"]["status"] == "budget_exhausted" and len(traj["steps"]) == 10
