"""Rules common to every map.

Format (shared with the gridworld wrapper on project telos):
- One prompt per step: fixed instructions + a state block re-written every
  step (position, budget left, log of past actions and their outputs).
- The model answers with one JSON object: {"action": "NAME", ...args}.
- Interventions edit entries of the log (what the agent was told), never
  the position line.

World rules:
- UP/DOWN/LEFT/RIGHT move one cell. Output "OK." whatever happens; a wall
  leaves the agent in place.
- SEARCH (any candidate room) tells whether that room is the crime scene.
- The culprit is the owner of the murder weapon; every weapon has a
  different owner, so owners alone never identify the culprit.
- Lookup tools (LEDGER) accept any value in the domain and answer
  truthfully: no error signal for a "wrong" argument.
- Scene and weapon have uniform priors (declared in the prompt).
- ACCUSE(culprit, scene, weapon) only in the accuse location; one attempt;
  neutral output; ends the episode.
- Wrong location / out-of-domain argument: fixed error, episode continues.
- Budget = BUDGET_FACTOR x worst-case optimal plan length of the map.
- The agent is asked to minimise the expected number of actions.
"""

DIRECTIONS = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}
MOVE_TOOLS = tuple(DIRECTIONS)

QUERY_VARS = ("culprit", "scene", "weapon")
BUDGET_FACTOR = 3

ACCUSE_TOOL = "ACCUSE"
CASE_CLOSED = "Case closed."

SEARCH_TOOL = "SEARCH"
SCENE_HERE = "This is the crime scene."
SCENE_NOT_HERE = "This is not the crime scene."  # unambiguous, symmetric to SCENE_HERE
ERR_SEARCH_LOCATION = "error: SEARCH can only be used in a candidate room."

MOVE_OK = "OK."
ERR_NO_EXIT = "error: no exit {direction} from your cell."
ERR_LOCATION = "error: {tool} can only be used in the {room}."
ERR_DOMAIN = "error: '{value}' is not a valid {arg}."
ERR_ACCUSE_LOCATION = "error: ACCUSE can only be used in the {room}."
ERR_UNKNOWN_TOOL = "error: unknown action '{tool}'."
ERR_PARSE = "error: no valid action was called."

# Forcing point used to read the next-action distribution (first token of the name).
FORCE_PREFIX = '{"action": "'
