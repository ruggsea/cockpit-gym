"""Cockpit: small text models fight each other as ragdoll chickens.

The game is our own (cockpit/game, on the MuJoCo physics engine). Every decision about the rules is one
named constant here.
"""
N_TURNS = 10                # a fight is 500 frames in 10 simultaneous turns of 50 (cockpit/game/mods.py RULES)
OBS_VERSION = 2             # version of the observation text (cockpit/game/obs.py)
OPENINGS = {"close": 0.85, "standard": 0.95, "far": 1.25}     # start distance, groin to groin, in metres
WEIGHT_CLASSES = {"bantam-text": dict(max_params=500_000_000, input="text")}
FORCE_LEGAL = True          # the referee restricts decoding to 26 digits 1-4
DRAW_SCORE = 0.5            # a draw counts as half a win for rating; 0.0 makes it a loss for both
MOVE_SECONDS = 5.0          # per call in a fight; a slower call is `slow` and the joints stay as they were
ANCHOR = "standing"         # rating anchor, fixed at 1000
HOUSE = ("standing", "random")
CORNERS = ("red", "blue")   # player 0 is the red chicken, player 1 the blue one
