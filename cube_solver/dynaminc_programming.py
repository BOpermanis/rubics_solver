from pathlib import Path
import sys

from copy import deepcopy
import pickle
import os
from itertools import product
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, REPO_ROOT)

from cube_model.model_2x2 import CubeState, apply_twist_action, TwistAction, pretty_render, random_cube_state_shuffled

DATA_DIR = Path(REPO_ROOT) / "data"

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

PATH_DP_LOOKUP = str(DATA_DIR / "dynamic_programming_cache.pickle")


def gen_cache():
    num_moves_optimized = 0
    cache = {CubeState().hash(): (None, None, 0)}
    possible_actions = [TwistAction(axis, twist) for axis, twist in product(range(3), (-1, 1))]
    states_to_expand = [CubeState().hash()]
    num_moves = 0
    while len(states_to_expand) > 0:
        states_to_expand1 = []
        for h in states_to_expand:
            cube = CubeState.from_hash(h)
            num_moves += 1   
            for action in possible_actions:
                h1 = apply_twist_action(cube, action).hash()
                if h1 not in cache:
                    cache[h1] = (h, action.inv(), num_moves)
                    states_to_expand1.append(h1)
                elif cache[h1][2] > num_moves:
                    num_moves_optimized += (cache[h1][2] - num_moves)
                    cache[h1] = (h, action.inv(), num_moves)
        states_to_expand = states_to_expand1
    print("num_moves_optimized:", num_moves_optimized)
    return cache


if os.path.exists(PATH_DP_LOOKUP):
    with open(PATH_DP_LOOKUP, "rb") as conn:
        cache = pickle.load(conn)
else:
    cache = gen_cache()
    with open(PATH_DP_LOOKUP, "wb") as conn:
        pickle.dump(cache, conn)

def find(cube: CubeState):
    h = cube.hash()
    solution = []
    while True:
        h, action, _ = cache[h]
        if h is None:
            break
        solution.append(action)
    return solution

if __name__ == "__main__":
    cube, gt_solution_actions = random_cube_state_shuffled()
    
    print(pretty_render(cube))
    actions = find(cube)
    for a in actions:
        apply_twist_action(cube, a, inplace=True)
    print(pretty_render(cube))