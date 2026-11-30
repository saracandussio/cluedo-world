"""SEARCH says what the rule promises: whether this room is the crime scene."""
from cluedo import maps
from cluedo.core import Env, World, rules


def test_search_outputs_are_unambiguous():
    spec = maps.get("map_a")
    owners = tuple(zip(spec.weapons, spec.suspects))
    env = Env(spec, World("knife", "library", owners), budget=None)
    env.step("UP"); env.step("UP")  # morgue, not the scene
    assert env.step("SEARCH").observation == "This is not the crime scene."
    env = Env(spec, World("knife", "morgue", owners), budget=None)
    env.step("UP"); env.step("UP")
    assert env.step("SEARCH").observation == "This is the crime scene."
    assert rules.SCENE_NOT_HERE == "This is not the crime scene."
