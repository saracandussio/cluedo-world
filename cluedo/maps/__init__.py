"""Map registry. To add a map: create maps/map_x.py with build() and
EXPECTED, then register it here."""
from . import map_a

REGISTRY = {"map_a": map_a}


def get(name: str):
    return REGISTRY[name].build()


def expected(name: str) -> dict:
    return REGISTRY[name].EXPECTED
