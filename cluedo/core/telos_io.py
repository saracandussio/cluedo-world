"""Export to project telos' trajectory JSON, adapted to the growing
conversation, so interp-cli gather_activations runs on cluedo episodes.

telos assumes, per step, input = prefix + grid_state + suffix + output.
Here, for step t with conversation messages[:n_t]:
  prefix     = chat-templated text up to the {{grid_state}} slot of the first
               message (the fixed instructions): identical at every step;
  grid_state = everything after it: the initial position and every later
               turn (answers and action outputs), as the chat template renders it;
  suffix     = the generation prompt (assistant header): identical at every step.
So prefix + grid_state + suffix is exactly the prompt the model saw at step t.
Grid probes do not apply (there is no grid).
"""
from __future__ import annotations

from .prompt import PLACEHOLDER


def _tokens(tokenizer, text: str, groups: list[str], start: int = 0) -> list[dict]:
    ids = tokenizer.encode(text, add_special_tokens=False) if text else []
    toks = tokenizer.convert_ids_to_tokens(ids)
    return [{"id": start + i, "token": t, "token_id": tid, "token_groups": list(groups)}
            for i, (t, tid) in enumerate(zip(toks, ids))]


def _render(tokenizer, messages, gen: bool) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen)


def split_step(tokenizer, template: str, messages: list[dict]) -> tuple[str, str, str]:
    """(prefix, dynamic, suffix) for the prompt made of `messages`."""
    with_gen, without = _render(tokenizer, messages, True), _render(tokenizer, messages, False)
    assert with_gen.startswith(without), "chat template must only append the generation prompt"
    suffix = with_gen[len(without):]
    marked = [{"role": "user", "content": template}] + messages[1:]
    prefix = _render(tokenizer, marked, False).split(PLACEHOLDER)[0]
    assert without.startswith(prefix), "the instructions must render identically at every step"
    return prefix, without[len(prefix):], suffix


def to_telos(traj: dict, tokenizer, model_params: dict) -> dict:
    template, msgs = traj["prompt"]["prompt_template"], traj["messages"]
    prefix, _, suffix = split_step(tokenizer, template, msgs[:1])
    pre = _tokens(tokenizer, prefix, ["prompt", "template"])
    ph = _tokens(tokenizer, PLACEHOLDER, ["prompt", "placeholder"], start=len(pre))
    suf_start = len(pre) + len(ph)
    suf = _tokens(tokenizer, suffix, ["prompt", "template"], start=suf_start)
    out = {
        "grid_params": {"scenario": traj.get("scenario"), **traj.get("episode_params", {})},
        "model_params": {**model_params, "n_interactions_in_context": "all"},
        "prompt": {
            "prompt_template": prefix + PLACEHOLDER + suffix,
            "prompt_template_n_tokens": len(pre) + len(ph) + len(suf),
            "prompt_prefix_n_tokens": len(pre), "prompt_prefix_tokens": pre,
            "prompt_placeholder_n_tokens": len(ph), "prompt_placeholder_tokens": ph,
            "prompt_suffix_n_tokens": len(suf), "prompt_suffix_tokens": suf,
        },
        "steps": [], "outcome": traj.get("outcome"),
    }
    for s in traj["steps"]:
        p, dynamic, sfx_text = split_step(tokenizer, template, msgs[: s["n_messages"]])
        assert p == prefix and sfx_text == suffix
        g = _tokens(tokenizer, dynamic, ["prompt", "grid_state"])
        o = _tokens(tokenizer, s["output_text"], ["output"])
        sfx = _tokens(tokenizer, suffix, ["prompt", "template"], start=suf_start)
        out["steps"].append({
            "step_id": s["step_id"], "grid_state": dynamic.split("\n"),
            "grid_state_n_tokens": len(g), "grid_state_tokens": g,
            "prompt_suffix_n_tokens": len(sfx), "prompt_suffix_tokens": sfx,
            "astar_actions": s["astar_actions"], "agent_action": s["agent_action"],
            "output_text": s["output_text"], "output_n_tokens": len(o), "output_tokens": o,
            "intervention": s.get("intervention"),
            "agent_args": s.get("agent_args"), "optimal_actions": s.get("optimal_actions"),
        })
    return out
