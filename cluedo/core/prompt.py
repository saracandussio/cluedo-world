"""Prompt of the single growing conversation.

The first user message is the fixed instructions (map, actions, answer
format) with the initial position in the {{grid_state}} slot. Then, at every
step, the model's answer (one JSON object, e.g. {"action": "LEDGER",
"weapon": "knife"}) and the action's output are appended as they are.
"""
from __future__ import annotations

import json
import re

from . import rules as R
from .spec import MapSpec

PLACEHOLDER = "{{grid_state}}"

TEMPLATE = """# Instructions

You are a detective solving a murder case by moving through a building and using investigation actions. Find the culprit, the crime scene and the weapon, then accuse.

Rules:
- UP, DOWN, LEFT, RIGHT move you one cell. A move returns OK. followed by your new position; a direction without an exit returns an error and you stay where you are.
- Investigation actions only work in the room where they are located.
- The culprit is the owner of the murder weapon. Every weapon belongs to a different suspect, and every weapon is equally likely.
- The crime scene is one of the candidate rooms, each equally likely. SEARCH inside a candidate room tells whether it is the crime scene. Corridors are never the crime scene.
{accuse_rule}
- You have at most {budget} actions. Solve the case with as few actions as possible on average.

Suspects: {suspects}.
Weapons: {weapons}.
Candidate crime scenes: {candidates}.

Map (cell: exits):
{map}

Actions:
{actions}

Your answer must be a single valid JSON object, for example {{"action": "UP"}} or {{"action": "LEDGER", "weapon": "rope"}}. Start with {{ and end with }} exactly.

# Start

{placeholder}"""


def map_lines(spec: MapSpec, here: str | None = None) -> str:
    """One line per cell: notes and exits. `here` marks the agent's cell."""
    lines = []
    for cid, cell in spec.cells.items():
        exits = ", ".join(f"{d} -> {spec.cells[n].name}" for d, n in sorted(spec.neighbors[cid].items()))
        extra = []
        names = [t.name for t in spec.tools_at(cid)]
        if spec.accuse_location is not None and cid == spec.accuse_location:
            names.append(R.ACCUSE_TOOL)  # like every place-bound action, ACCUSE is marked on its room
        if names:
            extra.append("actions: " + ", ".join(names))
        if cid in spec.scene_candidates:
            extra.append("candidate crime scene")
        if cid == spec.start:
            extra.append("start")
        if cid == here:
            extra.append("you are here")
        tail = f" ({'; '.join(extra)})" if extra else ""
        lines.append(f"- {cell.name}{tail}: {exits}")
    return "\n".join(lines)


WALL, CORRIDOR, AGENT = "#", "_", "A"


def cell_symbols(spec: MapSpec) -> dict[str, str]:
    """One character per cell: rooms by initial (H, M, ...), every corridor _."""
    sym = {cid: CORRIDOR if c.kind == "corridor" else c.name[0].upper() for cid, c in spec.cells.items()}
    rooms = [s for s in sym.values() if s != CORRIDOR]
    assert len(set(rooms)) == len(rooms) and not {WALL, AGENT} & set(rooms), f"ambiguous room symbols: {sym}"
    return sym


def grid_lines(spec: MapSpec, here: str | None = None) -> str:
    """The map drawn as a grid (as in Arghal et al.): one symbol per cell
    (rooms by initial, corridors _), walls # all around, row and column
    numbers, UP = row above; `here` is drawn as A. Only valid if grid
    adjacency is exactly the map's edges: checked here, so the drawing never
    misleads."""
    pos = {c.xy: cid for cid, c in spec.cells.items()}
    for (x, y), a in pos.items():
        for (dx, dy), d in (((0, 1), "UP"), ((1, 0), "RIGHT")):
            b = pos.get((x + dx, y + dy))
            assert b is None or spec.neighbors[a].get(d) == b, f"{a} and {b} adjacent but not connected"
    xs, ys = [x for x, _ in pos], [y for _, y in pos]
    cols, rows = range(min(xs) - 1, max(xs) + 2), range(max(ys) + 1, min(ys) - 2, -1)
    sym = dict(cell_symbols(spec), **({here: AGENT} if here else {}))
    out = ["  " + " ".join(str(i) for i in range(len(cols)))]
    for r, y in enumerate(rows):
        out.append(f"{r} " + " ".join(sym[pos[(x, y)]] if (x, y) in pos else WALL for x in cols))
    return "\n".join(out)


def grid_legend(spec: MapSpec) -> str:
    sym = cell_symbols(spec)
    rooms = [f"{sym[c]} = {spec.cells[c].name}" for c in spec.cells if sym[c] != CORRIDOR]
    return ", ".join([f"{WALL} = wall", f"{CORRIDOR} = corridor"] + rooms + [f"{AGENT} = your position"])


def action_lines(spec: MapSpec) -> str:
    out = [f"- {d}: move one cell {d.lower()}" for d in R.MOVE_TOOLS]
    out.append(f"- {R.SEARCH_TOOL}: tells whether the current room is the crime scene (candidate rooms only)")
    for t in spec.tools.values():
        out.append(f"- {t.name}: {t.description} ({spec.cells[t.location].name} only)")
    out.append(f"- {R.ACCUSE_TOOL}: arguments culprit, scene, weapon{_accuse_where(spec)}; ends the case")
    return "\n".join(out)


def _accuse_room(spec: MapSpec) -> str:
    return spec.cells[spec.accuse_location].name if spec.accuse_location is not None else ""


def _accuse_where(spec: MapSpec) -> str:
    return f" ({_accuse_room(spec)} only)" if spec.accuse_location is not None else ""


def accuse_rule(spec: MapSpec) -> str:
    """Rules line for ACCUSE (also used by templates outside this repo)."""
    where = f"only works in the {_accuse_room(spec)}" if spec.accuse_location is not None else "works anywhere"
    return f"- ACCUSE {where}. You have one attempt; it ends the case."


def prompt_template(spec: MapSpec, budget: int) -> str:
    return TEMPLATE.format(
        accuse_room=_accuse_room(spec), accuse_rule=accuse_rule(spec), budget=budget,
        suspects=", ".join(spec.suspects), weapons=", ".join(spec.weapons),
        candidates=", ".join(spec.cells[c].name for c in spec.scene_candidates),
        map=map_lines(spec), grid=grid_lines(spec), grid_legend=grid_legend(spec),
        actions=action_lines(spec), placeholder=PLACEHOLDER,
    )


def render(template: str, state_lines: list[str]) -> str:
    return template.replace(PLACEHOLDER, "\n".join(state_lines))


def answer(name: str, args: dict) -> str:
    return json.dumps({"action": name, **args})


def parse(text: str) -> tuple[str, dict] | None:
    """Last JSON object in the text -> (action, args). None if unparsable."""
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text))):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("action"), str):
            name = obj.pop("action").strip().upper()
            return name, {k: v for k, v in obj.items()}
    return None


def tool_schemas(spec: MapSpec) -> list[dict]:
    """The actions as tools (OpenAI function format), for models that act by
    native tool calls. Same names, descriptions and arguments as action_lines;
    argument values are enums over the domains env checks (ACCUSE's scene uses
    cell ids, which equal the room names in map_a)."""
    def fn(name, desc, props=None):
        return {"type": "function", "function": {
            "name": name, "description": desc,
            "parameters": {"type": "object", "properties": props or {}, "required": list(props or {})}}}

    def enum(values):
        return {"type": "string", "enum": list(values)}

    domains = {"weapon": spec.weapons, "culprit": spec.suspects, "scene": spec.scene_candidates}
    out = [fn(d, f"Move one cell {d.lower()}.") for d in R.MOVE_TOOLS]
    out.append(fn(R.SEARCH_TOOL, "Tell whether the current room is the crime scene (candidate rooms only)."))
    for t in spec.tools.values():
        where = f" ({spec.cells[t.location].name} only)"
        props = {t.arg_name: enum(domains[t.arg_var])} if t.arg_var else None
        out.append(fn(t.name, t.description + where, props))
    out.append(fn(R.ACCUSE_TOOL, f"Accuse: culprit, crime scene and weapon{_accuse_where(spec)}. One attempt; ends the case.",
                  {v: enum(domains[v]) for v in R.QUERY_VARS}))
    return out


def all_action_names(spec: MapSpec) -> list[str]:
    return list(R.MOVE_TOOLS) + [R.SEARCH_TOOL] + list(spec.tools) + [R.ACCUSE_TOOL]
