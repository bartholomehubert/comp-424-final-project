"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, execute_move, check_winner, copy_state, top_view)
from constants import BOARD_SIZE, SMALL, MEDIUM, LARGE, OBSTACLE, STEP_TIME_LIMIT
import numpy as np
import time

from collections.abc import Generator

CELLS = [(r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)]

# adapted to yield moves lazily instead of returning the entire list
def get_valid_moves_gen(board: np.ndarray, reserves: np.ndarray, player: int) -> Generator[Move]:
    """Return every legal move of `player` as a generator of Move.
    """
    owners, sizes = top_view(board)
    own, sz = owners.tolist(), sizes.tolist()

    for s in (SMALL, MEDIUM, LARGE):
        if reserves[player, s] < 1:
            continue
        for (r, c) in CELLS:
            if own[r][c] != OBSTACLE and sz[r][c] < s:
                yield Move(None, (r, c), s)

    for (r, c) in CELLS:
        if own[r][c] != player:
            continue
        s = sz[r][c]
        for (r2, c2) in CELLS:
            if (r2, c2) != (r, c) and own[r2][c2] != OBSTACLE and sz[r2][c2] < s:
                yield Move((r, c), (r2, c2), s)


# copy-pasted from greedy agent
def after(board, reserves, player, move):
    b, r = copy_state(board, reserves)
    execute_move(b, r, player, move)
    return b, r

class Timeout(Exception):
    pass


# TODO
def evaluate(board, root):
    """
    The evaluation function
    """
    return 0
    
@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.deadline = 0
        self.max_depth = 4

    def alphabeta(self, board: np.ndarray, reserves: np.ndarray, player: int, root: int, depth: int, alpha: float, beta: float):
        """
        player: the player that is taking his turn
        root: the max player
        """
        other = 3 - root # trick to get the number of the other player
        opponent = 3 - player

        w = check_winner(board, opponent) # the second arg is the player that JUST MOVED
        if w == root:
            return 1 + depth # heuristic to prioritize fast wins
        if w == other:
            return -(1 + depth)

        if time.perf_counter() > self.deadline:
            raise Timeout
        
        if depth == 0: 
            return evaluate(board, root)

        maximize = (player == root)

        has_moved = False

        for mv in get_valid_moves_gen(board, reserves, player):
            has_moved = True
            b, r = after(board, reserves, player, mv)
            v = self.alphabeta(b, r, opponent, root, depth - 1, alpha, beta)
            if maximize:
                alpha = max(alpha, v)
            else:
                beta = min(beta, v)

            if alpha >= beta:
                break

        if not has_moved: # no more moves or reserves empty
            return 0

        return alpha if maximize else beta
 

    def step(self, board, reserves, player, opponent):
        # stop after 95% of the allowed time, we may want to think of a better way to stop
        self.deadline = time.perf_counter() + STEP_TIME_LIMIT * 0.95

        best, best_value = None, float('-inf')
        for mv in get_valid_moves_gen(board, reserves, player):
            b, r = after(board, reserves, player, mv)

            try: 
                v = self.alphabeta(b, r, opponent, player, self.max_depth - 1, best_value, float('inf'))
            except Timeout:
                break

            if best is None or v > best_value:
                best, best_value = mv, v

            # break as soon as a 1-move win is found
            if best_value == 1:
                break

        return best

