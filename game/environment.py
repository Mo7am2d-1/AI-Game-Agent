import random
import numpy as np
from config import GRID_SIZE, MAX_STEPS, PLAYER_START, GOAL_POS, ENEMY_START

class GridGame:
    ACTIONS = {
        0: (0, -1),  # up
        1: (0, 1),   # down
        2: (-1, 0),  # left
        3: (1, 0),   # right
    }

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.walls = set()
        self.reset()

    def reset(self):
        self.player = PLAYER_START
        self.enemy = ENEMY_START
        self.steps = 0
        self.done = False
        self.score = 0
        self._generate_walls()
        return self.get_state()

    def _generate_walls(self):
        self.walls = set()
        forbidden = {PLAYER_START, GOAL_POS, ENEMY_START}
        while len(self.walls) < 14:
            p = (self.rng.randrange(GRID_SIZE), self.rng.randrange(GRID_SIZE))
            if p not in forbidden:
                self.walls.add(p)

        # Keep a simple guaranteed path along top row + right column.
        for x in range(GRID_SIZE):
            self.walls.discard((x, 0))
        for y in range(GRID_SIZE):
            self.walls.discard((GRID_SIZE - 1, y))

    def _valid(self, pos):
        x, y = pos
        return 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE and pos not in self.walls

    def _move_enemy(self):
        # Enemy greedily moves toward player with a small random component.
        candidates = []
        ex, ey = self.enemy
        for action, delta in self.ACTIONS.items():
            nx, ny = ex + delta[0], ey + delta[1]
            p = (nx, ny)
            if self._valid(p):
                dist = abs(nx - self.player[0]) + abs(ny - self.player[1])
                candidates.append((dist + self.rng.random() * 1.5, p))
        if candidates:
            candidates.sort(key=lambda z: z[0])
            self.enemy = candidates[0][1]

    def step(self, action):
        if self.done:
            return self.get_state(), 0.0, True, {}

        self.steps += 1
        reward = -0.05

        dx, dy = self.ACTIONS[int(action)]
        new_pos = (self.player[0] + dx, self.player[1] + dy)

        if not self._valid(new_pos):
            reward -= 0.8
        else:
            self.player = new_pos

        if self.player == GOAL_POS:
            reward += 20.0
            self.score += 1
            self.done = True
            return self.get_state(), reward, True, {"result": "win"}

        self._move_enemy()

        if self.player == self.enemy:
            reward -= 20.0
            self.done = True
            return self.get_state(), reward, True, {"result": "lose"}

        if self.steps >= MAX_STEPS:
            reward -= 5.0
            self.done = True
            return self.get_state(), reward, True, {"result": "timeout"}

        return self.get_state(), reward, False, {}

    def get_state(self):
        px, py = self.player
        ex, ey = self.enemy
        gx, gy = GOAL_POS

        # Normalized relative information plus local collision probes.
        state = np.array([
            px / (GRID_SIZE - 1),
            py / (GRID_SIZE - 1),
            ex / (GRID_SIZE - 1),
            ey / (GRID_SIZE - 1),
            gx / (GRID_SIZE - 1),
            gy / (GRID_SIZE - 1),
            (ex - px) / (GRID_SIZE - 1),
            (ey - py) / (GRID_SIZE - 1),
        ], dtype=np.float32)
        return state
