"""
maze_runner_ai_animated.py
A professional, single-file Maze Runner AI built with Pygame + Q-Learning.

Author : Senior Python Game Developer / RL Engineer
Python : 3.12+
Deps   : pip install pygame numpy matplotlib
"""

import os
import sys
import csv
import math
import time
import random
from collections import deque, defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pygame
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------
# GLOBAL CONFIGURATION
# ---------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Color palette (dark indie theme)
BG_TOP = (12, 14, 24)
BG_BOTTOM = (22, 18, 36)
WALL_COLOR = (88, 96, 130)
WALL_GLOW = (130, 150, 210)
GRID_COLOR = (40, 44, 70)
START_COLOR = (60, 140, 240)
GOAL_COLOR = (255, 210, 90)
PLAYER_COLOR = (90, 220, 255)
TRAIL_COLOR = (255, 70, 90)
TEXT_PRIMARY = (235, 240, 255)
TEXT_SECONDARY = (160, 170, 200)
TEXT_ACCENT = (255, 200, 110)
PANEL_BG = (18, 22, 38, 220)
SHORTEST_PATH_COLOR = (170, 170, 190)
LEARNED_PATH_COLOR = (255, 80, 100)
HEATMAP_LOW = (20, 30, 60)
HEATMAP_HIGH = (255, 90, 110)

# RL hyper-parameters
ALPHA = 0.25
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995
MAX_STEPS_PER_EPISODE = 500
DEFAULT_EPISODES = 800

# Directions: up, right, down, left
DIRECTIONS = [(0, -1), (1, 0), (0, 1), (-1, 0)]
DIR_NAMES = ["UP", "RIGHT", "DOWN", "LEFT"]

# Output directories
OUT_DIR = "maze_runner_output"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------
def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def lerp(a, b, t):
    return a + (b - a) * t


def ease_in_out(t):
    return 0.5 * (1 - math.cos(math.pi * t))


def ease_out_cubic(t):
    return 1 - (1 - t) ** 3


def cell_to_px(cx, cy, cell_size, offset_x, offset_y):
    return (offset_x + cx * cell_size + cell_size // 2,
            offset_y + cy * cell_size + cell_size // 2)


def hex_color(c):
    return tuple(clamp(int(x), 0, 255) for x in c)


# ---------------------------------------------------------------
# CELL
# ---------------------------------------------------------------
class Cell:
    """Represents a single maze cell with wall flags and visitation."""
    __slots__ = ("x", "y", "walls", "visited", "reward", "is_start", "is_goal")

    def __init__(self, x, y):
        self.x = x
        self.y = y
        # walls: [top, right, bottom, left]
        self.walls = [True, True, True, True]
        self.visited = False
        self.reward = -0.04
        self.is_start = False
        self.is_goal = False

    def has_wall(self, direction_index):
        return self.walls[direction_index]

    def remove_wall(self, direction_index):
        self.walls[direction_index] = False


# ---------------------------------------------------------------
# MAZE (Recursive Backtracking)
# ---------------------------------------------------------------
class Maze:
    """Generates and stores maze structure using recursive backtracking DFS."""

    def __init__(self, width, height, seed=None):
        self.width = width
        self.height = height
        self.seed = seed if seed is not None else SEED
        self.rng = random.Random(self.seed)
        self.grid = [[Cell(x, y) for y in range(height)] for x in range(width)]
        self.start = (0, 0)
        self.goal = (width - 1, height - 1)
        self.generate()

    def generate(self):
        stack = [(0, 0)]
        self.grid[0][0].visited = True
        while stack:
            cx, cy = stack[-1]
            neighbors = self._unvisited_neighbors(cx, cy)
            if not neighbors:
                stack.pop()
                continue
            nx, ny, direction = self.rng.choice(neighbors)
            self.grid[cx][cy].remove_wall(direction)
            self.grid[nx][ny].remove_wall((direction + 2) % 4)
            self.grid[nx][ny].visited = True
            stack.append((nx, ny))

        # mark start / goal
        sx, sy = self.start
        gx, gy = self.goal
        self.grid[sx][sy].is_start = True
        self.grid[gx][gy].is_goal = True
        self.grid[gx][gy].reward = 1.0

    def _unvisited_neighbors(self, x, y):
        out = []
        for i, (dx, dy) in enumerate(DIRECTIONS):
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.width and 0 <= ny < self.height:
                if not self.grid[nx][ny].visited:
                    out.append((nx, ny, i))
        return out

    def can_move(self, x, y, direction_index):
        if not (0 <= x < self.width and 0 <= y < self.height):
            return False
        return not self.grid[x][y].has_wall(direction_index)

    def neighbors_of(self, x, y):
        """Return list of (nx, ny, direction_index) for valid moves."""
        out = []
        for i, (dx, dy) in enumerate(DIRECTIONS):
            if self.can_move(x, y, i):
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    out.append((nx, ny, i))
        return out

    def bfs_shortest_path(self, start, goal):
        q = deque([start])
        came = {start: None}
        while q:
            cur = q.popleft()
            if cur == goal:
                break
            for nx, ny, _ in self.neighbors_of(cur[0], cur[1]):
                if (nx, ny) not in came:
                    came[(nx, ny)] = cur
                    q.append((nx, ny))
        path = []
        node = goal
        while node is not None:
            path.append(node)
            node = came[node]
        path.reverse()
        return path


# ---------------------------------------------------------------
# MAZE ENVIRONMENT
# ---------------------------------------------------------------
class MazeEnvironment:
    """RL environment wrapper around a Maze."""

    def __init__(self, maze: Maze):
        self.maze = maze
        self.start = maze.start
        self.goal = maze.goal
        self.state = self.start
        self.steps = 0
        self.wall_hits = 0
        self.visited = set()
        self.visited.add(self.start)
        self.done = False
        self.last_action = None

    def reset(self):
        self.state = self.start
        self.steps = 0
        self.wall_hits = 0
        self.visited = {self.start}
        self.done = False
        self.last_action = None
        return self.state

    def step(self, action):
        x, y = self.state
        dx, dy = DIRECTIONS[action]
        nx, ny = x + dx, y + dy

        if not self.maze.can_move(x, y, action):
            self.wall_hits += 1
            reward = -0.15
            next_state = self.state
        else:
            next_state = (nx, ny)
            if next_state == self.goal:
                reward = 1.0
                self.done = True
            else:
                # small penalty to encourage shortest paths
                reward = -0.02
                if next_state in self.visited:
                    reward -= 0.03
            self.visited.add(next_state)

        self.state = next_state
        self.last_action = action
        self.steps += 1
        if self.steps >= MAX_STEPS_PER_EPISODE:
            self.done = True
        return next_state, reward, self.done

    def available_actions(self, state=None):
        x, y = state if state is not None else self.state
        actions = []
        for i in range(4):
            if self.maze.can_move(x, y, i):
                actions.append(i)
        return actions

    def position_after(self, state, action):
        x, y = state
        dx, dy = DIRECTIONS[action]
        return (x + dx, y + dy)


# ---------------------------------------------------------------
# Q LEARNING AGENT
# ---------------------------------------------------------------
class QLearningAgent:
    """Tabular Q-Learning agent with epsilon-greedy exploration."""

    def __init__(self, state_size, alpha=ALPHA, gamma=GAMMA,
                 epsilon=EPSILON_START, epsilon_min=EPSILON_MIN,
                 epsilon_decay=EPSILON_DECAY):
        self.state_size = state_size
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table = defaultdict(lambda: np.zeros(4, dtype=np.float32))
        self.updates = 0

    def choose_action(self, state, env, force_exploit=False):
        actions = env.available_actions(state)
        if not actions:
            return 0
        if (not force_exploit) and random.random() < self.epsilon:
            return random.choice(actions)
        qs = self.q_table[state]
        best = -1e18
        best_actions = []
        for a in actions:
            q = qs[a]
            if q > best + 1e-9:
                best = q
                best_actions = [a]
            elif abs(q - best) < 1e-9:
                best_actions.append(a)
        return random.choice(best_actions)

    def update(self, state, action, reward, next_state, done, env):
        qs = self.q_table[state]
        if done:
            target = reward
        else:
            nxt_actions = env.available_actions(next_state)
            if nxt_actions:
                target = reward + self.gamma * max(self.q_table[next_state][a] for a in nxt_actions)
            else:
                target = reward
        qs[action] += self.alpha * (target - qs[action])
        self.updates += 1

    def decay(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def best_action(self, state, env):
        actions = env.available_actions(state)
        if not actions:
            return None
        qs = self.q_table[state]
        best = -1e18
        best_a = actions[0]
        for a in actions:
            if qs[a] > best:
                best = qs[a]
                best_a = a
        return best_a

    def policy_path(self, env, max_steps=MAX_STEPS_PER_EPISODE):
        """Greedy policy path from start to goal."""
        env.reset()
        path = [env.state]
        steps = 0
        while steps < max_steps:
            a = self.best_action(env.state, env)
            if a is None:
                break
            env.step(a)
            path.append(env.state)
            steps += 1
            if env.done:
                break
        return path

    def save(self, path):
        data = {f"{k[0]},{k[1]}": list(v) for k, v in self.q_table.items()}
        np.save(path, np.array(list(data.items()), dtype=object), allow_pickle=True)

    def load(self, path):
        if not os.path.exists(path):
            return
        loaded = np.load(path, allow_pickle=True)
        for k, v in loaded:
            x, y = map(int, k.split(","))
            self.q_table[(x, y)] = np.array(v, dtype=np.float32)


# ---------------------------------------------------------------
# TRAIL
# ---------------------------------------------------------------
@dataclass
class TrailPoint:
    x: float
    y: float
    age: float = 0.0
    life: float = 1.2
    radius: float = 6.0


class Trail:
    """Animated, fading red trail behind the player."""

    def __init__(self):
        self.points: list[TrailPoint] = []

    def add(self, x, y, radius=6.0):
        self.points.append(TrailPoint(x=x, y=y, radius=radius))
        if len(self.points) > 400:
            self.points.pop(0)

    def update(self, dt):
        for p in self.points:
            p.age += dt
        self.points = [p for p in self.points if p.age < p.life]

    def draw(self, surf):
        for p in self.points:
            t = p.age / p.life
            alpha = int(255 * (1 - t) ** 2)
            if alpha <= 0:
                continue
            r = max(1, p.radius * (1 - t * 0.4))
            glow = pygame.Surface((int(r * 6), int(r * 6)), pygame.SRCALPHA)
            for i in range(4):
                rad = int(r * (1 + i * 0.6))
                a = max(0, alpha // (i + 1))
                pygame.draw.circle(glow, (*TRAIL_COLOR, a),
                                   (int(r * 3), int(r * 3)), rad)
            surf.blit(glow, (p.x - r * 3, p.y - r * 3),
                      special_flags=pygame.BLEND_RGBA_ADD)


# ---------------------------------------------------------------
# PARTICLE
# ---------------------------------------------------------------
@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    age: float = 0.0
    color: tuple = (255, 220, 120)
    radius: float = 3.0


class ParticleSystem:
    def __init__(self):
        self.particles: list[Particle] = []

    def burst(self, x, y, count=40, color=GOAL_COLOR, speed=120.0, life=0.8):
        for _ in range(count):
            ang = random.uniform(0, math.tau)
            sp = random.uniform(speed * 0.4, speed)
            self.particles.append(Particle(
                x=x, y=y,
                vx=math.cos(ang) * sp,
                vy=math.sin(ang) * sp,
                life=life * random.uniform(0.6, 1.1),
                color=color,
                radius=random.uniform(2.0, 4.5),
            ))

    def update(self, dt):
        for p in self.particles:
            p.age += dt
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vx *= 0.93
            p.vy *= 0.93
            p.vy += 30 * dt
        self.particles = [p for p in self.particles if p.age < p.life]

    def draw(self, surf):
        for p in self.particles:
            t = p.age / p.life
            alpha = int(255 * (1 - t))
            if alpha <= 0:
                continue
            r = max(1, p.radius * (1 - t * 0.5))
            s = pygame.Surface((int(r * 6), int(r * 6)), pygame.SRCALPHA)
            for i in range(3):
                rad = int(r * (1 + i * 0.7))
                a = max(0, alpha // (i + 1))
                pygame.draw.circle(s, (*p.color, a),
                                   (int(r * 3), int(r * 3)), rad)
            surf.blit(s, (p.x - r * 3, p.y - r * 3),
                      special_flags=pygame.BLEND_RGBA_ADD)


# ---------------------------------------------------------------
# ANIMATED PLAYER
# ---------------------------------------------------------------
class AnimatedPlayer:
    """Glowing circle that smoothly interpolates between cells."""

    def __init__(self, env: MazeEnvironment, cell_size, offset_x, offset_y):
        self.env = env
        self.cell_size = cell_size
        self.offset_x = offset_x
        self.offset_y = offset_y
        self.cx, self.cy = env.start
        self.target_cx, self.target_cy = env.start
        self.px_x, self.px_y = cell_to_px(self.cx, self.cy, cell_size,
                                          offset_x, offset_y)
        self.target_px = (self.px_x, self.px_y)
        self.t = 1.0
        self.move_duration = 0.12
        self.pulse = 0.0
        self.trail = Trail()
        self.last_trail_time = 0.0

    def set_cell(self, cx, cy, instant=False):
        self.cx, self.cy = cx, cy
        self.target_cx, self.target_cy = cx, cy
        nx, ny = cell_to_px(cx, cy, self.cell_size, self.offset_x, self.offset_y)
        if instant:
            self.px_x, self.px_y = nx, ny
            self.target_px = (nx, ny)
            self.t = 1.0
        else:
            self.target_px = (nx, ny)
            self.t = 0.0

    def update(self, dt):
        self.pulse += dt * 3.0
        if self.t < 1.0:
            self.t = min(1.0, self.t + dt / self.move_duration)
            e = ease_in_out(self.t)
            start_x, start_y = self.px_x, self.px_y
            end_x, end_y = self.target_px
            cur_x = lerp(start_x, end_x, e)
            cur_y = lerp(start_y, end_y, e)
            # store raw intermediate so next frame interpolates correctly
            self._cur = (cur_x, cur_y)
            # emit trail
            now = time.time()
            if now - self.last_trail_time > 0.012:
                self.trail.add(cur_x, cur_y, radius=self.cell_size * 0.16)
                self.last_trail_time = now
        else:
            self._cur = self.target_px
        self.trail.update(dt)

    def draw_position(self):
        if self.t < 1.0:
            return self._cur
        return self.target_px

    def draw(self, surf):
        x, y = self.draw_position()
        # trail first
        self.trail.draw(surf)
        r = self.cell_size * 0.28
        pulse = 1.0 + 0.08 * math.sin(self.pulse)
        # glow
        glow_size = int(r * 6)
        glow = pygame.Surface((glow_size * 2, glow_size * 2), pygame.SRCALPHA)
        for i in range(5):
            rad = int(r * (1 + i * 0.5) * pulse)
            a = max(0, 70 - i * 12)
            pygame.draw.circle(glow, (*PLAYER_COLOR, a),
                               (glow_size, glow_size), rad)
        surf.blit(glow, (x - glow_size, y - glow_size),
                  special_flags=pygame.BLEND_RGBA_ADD)
        # body
        pygame.draw.circle(surf, PLAYER_COLOR, (int(x), int(y)),
                           int(r * pulse))
        # highlight
        pygame.draw.circle(surf, (220, 250, 255),
                           (int(x - r * 0.3), int(y - r * 0.3)),
                           max(1, int(r * 0.3)))


# ---------------------------------------------------------------
# MAZE RENDERER
# ---------------------------------------------------------------
class MazeRenderer:
    """Renders the maze, walls, cells, goal pulse, start, overlays."""

    def __init__(self, maze: Maze, cell_size=32):
        self.maze = maze
        self.cell_size = cell_size
        self.wall_thickness = max(3, cell_size // 9)
        self.offset_x = 40
        self.offset_y = 40
        self.goal_pulse = 0.0
        self.show_grid = False
        self.show_q_overlay = False
        self.show_heatmap = False
        self.show_shortest = False
        self.show_learned = False
        self.shortest_path = []
        self.learned_path = []
        self.agent: Optional[QLearningAgent] = None
        self.env: Optional[MazeEnvironment] = None

    def set_paths(self, shortest=None, learned=None):
        if shortest is not None:
            self.shortest_path = shortest
        if learned is not None:
            self.learned_path = learned

    def total_size(self):
        return (self.maze.width * self.cell_size + self.offset_x * 2,
                self.maze.height * self.cell_size + self.offset_y * 2)

    def update(self, dt):
        self.goal_pulse += dt * 3.5

    def draw_background(self, surf):
        w, h = surf.get_size()
        for y in range(h):
            t = y / h
            c = (int(lerp(BG_TOP[0], BG_BOTTOM[0], t)),
                 int(lerp(BG_TOP[1], BG_BOTTOM[1], t)),
                 int(lerp(BG_TOP[2], BG_BOTTOM[2], t)))
            pygame.draw.line(surf, c, (0, y), (w, y))

    def draw_maze(self, surf):
        cs = self.cell_size
        ox, oy = self.offset_x, self.offset_y
        # cell floor
        for x in range(self.maze.width):
            for y in range(self.maze.height):
                px = ox + x * cs
                py = oy + y * cs
                cell = self.maze.grid[x][y]
                base = (26, 30, 50)
                if cell.is_start:
                    base = (30, 70, 130)
                if cell.is_goal:
                    base = (90, 70, 30)
                pygame.draw.rect(surf, base, (px, py, cs, cs))

        if self.show_grid:
            for x in range(self.maze.width + 1):
                pygame.draw.line(surf, GRID_COLOR,
                                 (ox + x * cs, oy),
                                 (ox + x * cs, oy + self.maze.height * cs))
            for y in range(self.maze.height + 1):
                pygame.draw.line(surf, GRID_COLOR,
                                 (ox, oy + y * cs),
                                 (ox + self.maze.width * cs, oy + y * cs))

        # shortest path overlay
        if self.show_shortest and self.shortest_path:
            self._draw_path(surf, self.shortest_path,
                            SHORTEST_PATH_COLOR, thick=3, dashed=True)
        # learned path overlay
        if self.show_learned and self.learned_path:
            self._draw_path(surf, self.learned_path,
                            LEARNED_PATH_COLOR, thick=4)

        # walls (drawn with rounded ends)
        wt = self.wall_thickness
        for x in range(self.maze.width):
            for y in range(self.maze.height):
                cell = self.maze.grid[x][y]
                px = ox + x * cs
                py = oy + y * cs
                # top
                if cell.walls[0]:
                    self._wall_segment(surf, (px, py), (px + cs, py), wt)
                # right
                if cell.walls[1]:
                    self._wall_segment(surf, (px + cs, py), (px + cs, py + cs), wt)
                # bottom
                if cell.walls[2]:
                    self._wall_segment(surf, (px, py + cs), (px + cs, py + cs), wt)
                # left
                if cell.walls[3]:
                    self._wall_segment(surf, (px, py), (px, py + cs), wt)

        # start glow
        sx, sy = self.maze.start
        self._draw_start(surf, sx, sy)

        # goal
        gx, gy = self.maze.goal
        self._draw_goal(surf, gx, gy)

    def _wall_segment(self, surf, p1, p2, wt):
        # main bar
        pygame.draw.line(surf, WALL_COLOR, p1, p2, wt)
        # subtle highlight
        pygame.draw.line(surf, WALL_GLOW, p1, p2, max(1, wt // 3))
        # rounded caps
        pygame.draw.circle(surf, WALL_COLOR, p1, wt // 2)
        pygame.draw.circle(surf, WALL_COLOR, p2, wt // 2)

    def _draw_path(self, surf, path, color, thick=3, dashed=False):
        if len(path) < 2:
            return
        cs = self.cell_size
        ox, oy = self.offset_x, self.offset_y
        for i in range(len(path) - 1):
            x1, y1 = path[i]
            x2, y2 = path[i + 1]
            p1 = (ox + x1 * cs + cs // 2, oy + y1 * cs + cs // 2)
            p2 = (ox + x2 * cs + cs // 2, oy + y2 * cs + cs // 2)
            if dashed and i % 2 == 0:
                continue
            pygame.draw.line(surf, color, p1, p2, thick)

    def _draw_start(self, surf, x, y):
        cs = self.cell_size
        px = self.offset_x + x * cs
        py = self.offset_y + y * cs
        s = pygame.Surface((cs * 2, cs * 2), pygame.SRCALPHA)
        for i in range(4):
            r = cs // 2 + i * 4
            a = max(0, 70 - i * 18)
            pygame.draw.circle(s, (*START_COLOR, a),
                               (cs, cs), r)
        surf.blit(s, (px - cs // 2, py - cs // 2),
                  special_flags=pygame.BLEND_RGBA_ADD)
        pygame.draw.rect(surf, START_COLOR, (px + 4, py + 4, cs - 8, cs - 8),
                         border_radius=6)

    def _draw_goal(self, surf, x, y):
        cs = self.cell_size
        px = self.offset_x + x * cs + cs // 2
        py = self.offset_y + y * cs + cs // 2
        pulse = 1.0 + 0.18 * math.sin(self.goal_pulse)
        r = cs * 0.32 * pulse
        # glow
        gs = int(cs * 1.6)
        glow = pygame.Surface((gs * 2, gs * 2), pygame.SRCALPHA)
        for i in range(6):
            rad = int(r + i * 5)
            a = max(0, 90 - i * 15)
            pygame.draw.circle(glow, (*GOAL_COLOR, a),
                               (gs, gs), rad)
        surf.blit(glow, (px - gs, py - gs),
                  special_flags=pygame.BLEND_RGBA_ADD)
        pygame.draw.circle(surf, GOAL_COLOR, (px, py), int(r))
        pygame.draw.circle(surf, (255, 245, 200),
                           (px - int(r * 0.25), py - int(r * 0.25)),
                           max(1, int(r * 0.3)))

    def draw_q_overlay(self, surf, agent, font):
        if agent is None or self.env is None:
            return
        cs = self.cell_size
        ox, oy = self.offset_x, self.offset_y
        for x in range(self.maze.width):
            for y in range(self.maze.height):
                state = (x, y)
                qs = agent.q_table[state]
                # max q value text
                qmax = float(np.max(qs))
                a = self.env.available_actions(state)
                if not a:
                    continue
                best_a = max(a, key=lambda i: qs[i])
                # arrow
                cx = ox + x * cs + cs // 2
                cy = oy + y * cs + cs // 2
                dx, dy = DIRECTIONS[best_a]
                end = (cx + dx * cs * 0.28, cy + dy * cs * 0.28)
                color = (180, 220, 255) if qmax >= 0 else (220, 150, 150)
                pygame.draw.line(surf, color, (cx, cy), end, 2)
                # small head
                pygame.draw.circle(surf, color, (int(end[0]), int(end[1])), 3)
                txt = font.render(f"{qmax:.2f}", True, color)
                surf.blit(txt, (cx - txt.get_width() // 2,
                                cy - txt.get_height() // 2 + 8))

    def draw_heatmap(self, surf, agent):
        if agent is None:
            return
        cs = self.cell_size
        ox, oy = self.offset_x, self.offset_y
        # compute max q across all known states
        all_qs = []
        for x in range(self.maze.width):
            for y in range(self.maze.height):
                all_qs.append(np.max(agent.q_table[(x, y)]))
        if not all_qs:
            return
        vmin = min(all_qs)
        vmax = max(all_qs)
        if vmax - vmin < 1e-6:
            vmax = vmin + 1e-6
        for x in range(self.maze.width):
            for y in range(self.maze.height):
                q = np.max(agent.q_table[(x, y)])
                t = (q - vmin) / (vmax - vmin)
                t = clamp(t, 0, 1)
                col = (int(lerp(HEATMAP_LOW[0], HEATMAP_HIGH[0], t)),
                       int(lerp(HEATMAP_LOW[1], HEATMAP_HIGH[1], t)),
                       int(lerp(HEATMAP_LOW[2], HEATMAP_HIGH[2], t)))
                px = ox + x * cs
                py = oy + y * cs
                s = pygame.Surface((cs, cs), pygame.SRCALPHA)
                s.fill((*col, 170))
                surf.blit(s, (px, py))


# ---------------------------------------------------------------
# HUD
# ---------------------------------------------------------------
class HUD:
    """Modern HUD panel showing live training metrics."""

    def __init__(self, font_small, font_med, font_big):
        self.font_small = font_small
        self.font_med = font_med
        self.font_big = font_big
        self.lines: list[tuple[str, str]] = []

    def set(self, data: dict):
        self.lines = []
        for k, v in data.items():
            self.lines.append((k, v))

    def draw(self, surf, x, y, w, h):
        panel = pygame.Surface((w, h), pygame.SRCALPHA)
        panel.fill(PANEL_BG)
        pygame.draw.rect(panel, (60, 70, 110, 255), (0, 0, w, h), 1,
                         border_radius=10)
        surf.blit(panel, (x, y))

        ty = y + 12
        title = self.font_med.render("HUD", True, TEXT_ACCENT)
        surf.blit(title, (x + 16, ty))
        ty += title.get_height() + 6

        for k, v in self.lines:
            kt = self.font_small.render(f"{k}", True, TEXT_SECONDARY)
            vt = self.font_small.render(f"{v}", True, TEXT_PRIMARY)
            surf.blit(kt, (x + 16, ty))
            surf.blit(vt, (x + w - vt.get_width() - 16, ty))
            ty += kt.get_height() + 4
            if ty > y + h - 20:
                break


# ---------------------------------------------------------------
# STATISTICS
# ---------------------------------------------------------------
class Statistics:
    """Collects per-episode metrics and exports CSV + PNG graphs."""

    def __init__(self):
        self.episodes = []
        self.rewards = []
        self.steps_list = []
        self.successes = []
        self.wall_hits_list = []
        self.epsilons = []
        self.q_updates = []
        self.exploration_rates = []

    def record(self, ep, reward, steps, success, wall_hits,
               epsilon, q_updates, exploration):
        self.episodes.append(ep)
        self.rewards.append(reward)
        self.steps_list.append(steps)
        self.successes.append(int(success))
        self.wall_hits_list.append(wall_hits)
        self.epsilons.append(epsilon)
        self.q_updates.append(q_updates)
        self.exploration_rates.append(exploration)

    def success_rate(self, last=50):
        if not self.successes:
            return 0.0
        return sum(self.successes[-last:]) / min(last, len(self.successes))

    def export_csv(self, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["episode", "reward", "steps", "success",
                        "wall_hits", "epsilon", "q_updates",
                        "exploration_rate"])
            for i in range(len(self.episodes)):
                w.writerow([
                    self.episodes[i],
                    round(self.rewards[i], 4),
                    self.steps_list[i],
                    self.successes[i],
                    self.wall_hits_list[i],
                    round(self.epsilons[i], 4),
                    self.q_updates[i],
                    round(self.exploration_rates[i], 4),
                ])

    def plot_graphs(self, agent: QLearningAgent, maze: Maze,
                    shortest_len, learned_len, path):
        plt.style.use("dark_background")
        fig, axes = plt.subplots(3, 2, figsize=(13, 11))
        fig.suptitle("Maze Runner AI — Training Statistics",
                     color="white", fontsize=14, fontweight="bold")

        ax = axes[0, 0]
        ax.plot(self.episodes, self.rewards, color="#5fd0ff", lw=1)
        if len(self.rewards) > 20:
            win = min(30, len(self.rewards) // 5)
            mv = np.convolve(self.rewards, np.ones(win) / win, mode="valid")
            ax.plot(self.episodes[win - 1:], mv, color="#ff7b7b", lw=2,
                    label="moving avg")
        ax.set_title("Reward Curve")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Reward")
        ax.legend()

        ax = axes[0, 1]
        sr = []
        for i in range(len(self.successes)):
            lo = max(0, i - 50)
            sr.append(sum(self.successes[lo:i + 1]) / (i - lo + 1))
        ax.plot(self.episodes, sr, color="#ffd966", lw=2)
        ax.set_title("Success Rate (rolling 50)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Rate")

        ax = axes[1, 0]
        ax.plot(self.episodes, self.steps_list, color="#9bff9b", lw=1)
        ax.set_title("Steps per Episode")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Steps")

        ax = axes[1, 1]
        ax.plot(self.episodes, self.epsilons, color="#ff9bd1", lw=2)
        ax.set_title("Epsilon Decay")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Epsilon")

        # Q heatmap
        ax = axes[2, 0]
        qmap = np.zeros((maze.height, maze.width))
        for x in range(maze.width):
            for y in range(maze.height):
                qmap[y, x] = np.max(agent.q_table[(x, y)])
        cmap = LinearSegmentedColormap.from_list(
            "qheat",
            [HEATMAP_LOW, (140, 60, 90), HEATMAP_HIGH])
        im = ax.imshow(qmap, cmap=cmap, origin="upper")
        ax.set_title("Q-Value Heatmap (max)")
        plt.colorbar(im, ax=ax)

        # Path comparison
        ax = axes[2, 1]
        ax.bar(["Shortest", "Learned"], [shortest_len, learned_len],
               color=["#a8a8c0", "#ff5070"])
        ax.set_title("Path Length Comparison")
        ax.set_ylabel("Cells")

        plt.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)


# ---------------------------------------------------------------
# TRAINING MANAGER
# ---------------------------------------------------------------
class TrainingManager:
    """Runs training episodes, supports per-step visualization."""

    def __init__(self, env: MazeEnvironment, agent: QLearningAgent,
                 stats: Statistics, maze: Maze):
        self.env = env
        self.agent = agent
        self.stats = stats
        self.maze = maze
        self.episode = 0
        self.total_episodes = DEFAULT_EPISODES
        self.episode_reward = 0.0
        self.episode_steps = 0
        self.episode_wall_hits = 0
        self.success = False
        self.exploration_count = 0
        self.training = False
        self.step_ready = True
        self.speed_multiplier = 1.0
        self.step_accumulator = 0.0
        self.step_interval = 0.08
        self.episode_path: list[tuple[int, int]] = []
        self.best_path: list[tuple[int, int]] = []
        self.best_reward = -1e18
        self.best_steps = 1_000_000
        self.shortest_path = maze.bfs_shortest_path(maze.start, maze.goal)
        self.finished = False
        self.recent_rewards = deque(maxlen=50)

    def start(self, episodes=DEFAULT_EPISODES):
        self.total_episodes = episodes
        self.episode = 0
        self.training = True
        self.finished = False
        self.start_episode()

    def start_episode(self):
        self.env.reset()
        self.episode_reward = 0.0
        self.episode_steps = 0
        self.episode_wall_hits = 0
        self.success = False
        self.exploration_count = 0
        self.episode_path = [self.env.state]
        self.step_accumulator = 0.0
        self.step_ready = True

    def tick(self, dt, on_step=None, on_episode_done=None):
        if not self.training:
            return
        self.step_accumulator += dt * self.speed_multiplier
        while self.step_accumulator >= self.step_interval:
            self.step_accumulator -= self.step_interval
            self._do_step(on_step, on_episode_done)
            if not self.training:
                return

    def _do_step(self, on_step, on_episode_done):
        if self.env.done:
            self._finish_episode(on_episode_done)
            return
        state = self.env.state
        # epsilon-greedy
        pre_eps = self.agent.epsilon
        action = self.agent.choose_action(state, self.env)
        # detect exploration
        if random.random() < pre_eps:
            self.exploration_count += 1
        next_state, reward, done = self.env.step(action)
        self.agent.update(state, action, reward, next_state, done, self.env)
        self.episode_reward += reward
        self.episode_steps += 1
        self.episode_wall_hits = self.env.wall_hits
        self.episode_path.append(self.env.state)
        if on_step:
            on_step(self.env.state, action)
        if done:
            self._finish_episode(on_episode_done)

    def _finish_episode(self, on_episode_done):
        self.success = (self.env.state == self.maze.goal)
        self.stats.record(
            self.episode + 1,
            self.episode_reward,
            self.episode_steps,
            self.success,
            self.episode_wall_hits,
            self.agent.epsilon,
            self.agent.updates,
            self.exploration_count / max(1, self.episode_steps),
        )
        self.recent_rewards.append(self.episode_reward)
        if self.success and (
            self.episode_reward > self.best_reward or
            (abs(self.episode_reward - self.best_reward) < 1e-6 and
             self.episode_steps < self.best_steps)
        ):
            self.best_reward = self.episode_reward
            self.best_steps = self.episode_steps
            self.best_path = list(self.episode_path)
        self.agent.decay()
        self.episode += 1
        if on_episode_done:
            on_episode_done(self.episode, self.success)
        if self.episode >= self.total_episodes:
            self.training = False
            self.finished = True
        else:
            self.start_episode()


# ---------------------------------------------------------------
# REPLAY MANAGER
# ---------------------------------------------------------------
class ReplayManager:
    """Replays the best path smoothly through animation."""

    def __init__(self, path, player: AnimatedPlayer, env: MazeEnvironment):
        self.path = list(path)
        self.player = player
        self.env = env
        self.index = 0
        self.active = False
        self.timer = 0.0
        self.step_duration = 0.18

    def start(self):
        if not self.path:
            return
        self.index = 0
        self.active = True
        self.timer = 0.0
        self.env.reset()
        self.player.set_cell(*self.path[0], instant=True)

    def update(self, dt, particles: ParticleSystem):
        if not self.active:
            return
        self.timer += dt
        if self.timer >= self.step_duration:
            self.timer = 0.0
            self.index += 1
            if self.index >= len(self.path):
                self.active = False
                if particles:
                    gx, gy = self.player.target_px
                    particles.burst(gx, gy, count=50, color=GOAL_COLOR)
                return
            cx, cy = self.path[self.index]
            self.player.set_cell(cx, cy)
            if self.env.state == self.env.goal:
                if particles:
                    gx, gy = self.player.target_px
                    particles.burst(gx, gy, count=50, color=GOAL_COLOR)


# ---------------------------------------------------------------
# MENU
# ---------------------------------------------------------------
@dataclass
class MenuButton:
    label: str
    rect: pygame.Rect
    color: tuple
    hover: bool = False
    pulse: float = 0.0


class Menu:
    """Animated main menu."""

    def __init__(self, screen_w, screen_h, fonts):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.fonts = fonts
        cx = screen_w // 2
        bw, bh = 320, 64
        y0 = screen_h // 2 - 40
        gap = 16
        labels = [
            ("Start Training", (255, 120, 130), "train"),
            ("Human Play", (90, 200, 255), "human"),
            ("AI Play", (140, 255, 180), "ai"),
            ("Replay Best", (255, 210, 110), "replay"),
            ("Quit", (200, 120, 220), "quit"),
        ]
        self.buttons = []
        for i, (lbl, col, action) in enumerate(labels):
            r = pygame.Rect(0, 0, bw, bh)
            r.center = (cx, y0 + i * (bh + gap))
            self.buttons.append(MenuButton(lbl, r, col))
            self.buttons[-1].action = action

        self.title_phase = 0.0
        self.particles = ParticleSystem()
        self._spawn_t = 0.0

    def update(self, dt, mouse_pos):
        self.title_phase += dt
        for b in self.buttons:
            b.hover = b.rect.collidepoint(mouse_pos)
            b.pulse += dt * (3.0 if b.hover else 1.5)

        # ambient particles
        self._spawn_t += dt
        if self._spawn_t > 0.08:
            self._spawn_t = 0.0
            self.particles.particles.append(Particle(
                x=random.uniform(0, self.screen_w),
                y=self.screen_h + 10,
                vx=random.uniform(-20, 20),
                vy=random.uniform(-80, -40),
                life=random.uniform(3, 6),
                color=(80, 120, 200),
                radius=random.uniform(1.5, 3),
            ))
        self.particles.update(dt)

    def draw(self, surf):
        # title
        title = "MAZE  RUNNER  AI"
        pulse = 1.0 + 0.04 * math.sin(self.title_phase * 2.0)
        big = self.fonts["big"].render(title, True, TEXT_ACCENT)
        big = pygame.transform.smoothscale(
            big, (int(big.get_width() * pulse), int(big.get_height() * pulse)))
        surf.blit(big, (self.screen_w // 2 - big.get_width() // 2, 120))

        sub = self.fonts["med"].render(
            "Q-Learning • Pygame • Indie Animated Edition",
            True, TEXT_SECONDARY)
        surf.blit(sub, (self.screen_w // 2 - sub.get_width() // 2,
                        120 + big.get_height() + 10))

        self.particles.draw(surf)

        for b in self.buttons:
            self._draw_button(surf, b)

        # hint
        hint = self.fonts["small"].render(
            "Click a button or use the keyboard shortcuts (T/H/P/B/Q/M/G/F/ESC)",
            True, TEXT_SECONDARY)
        surf.blit(hint, (self.screen_w // 2 - hint.get_width() // 2,
                         self.screen_h - 40))

    def _draw_button(self, surf, b: MenuButton):
        r = b.rect.copy()
        if b.hover:
            r = r.inflate(8, 6)
        s = pygame.Surface((r.width, r.height), pygame.SRCALPHA)
        col = b.color
        # glow
        for i in range(4):
            a = 30 - i * 7 if b.hover else 20 - i * 5
            pygame.draw.rect(s, (*col, max(0, a)),
                             (i * 2, i * 2,
                              r.width - i * 4, r.height - i * 4),
                             border_radius=14)
        pygame.draw.rect(s, (*col, 220 if b.hover else 130),
                         (0, 0, r.width, r.height),
                         width=2, border_radius=14)
        surf.blit(s, r.topleft)
        txt = self.fonts["med"].render(b.label, True,
                                       TEXT_PRIMARY if b.hover else col)
        surf.blit(txt, (r.centerx - txt.get_width() // 2,
                        r.centery - txt.get_height() // 2))

    def click(self, pos):
        for b in self.buttons:
            if b.rect.collidepoint(pos):
                return getattr(b, "action", None)
        return None


# ---------------------------------------------------------------
# GAME
# ---------------------------------------------------------------
class Game:
    """Main game controller."""

    MODE_MENU = "menu"
    MODE_HUMAN = "human"
    MODE_AI = "ai"
    MODE_TRAIN = "train"
    MODE_REPLAY = "replay"

    def __init__(self, maze_size=(15, 15), seed=SEED):
        pygame.init()
        pygame.display.set_caption("Maze Runner AI")
        self.maze_size = maze_size
        self.seed = seed
        # fonts
        self.fonts = {
            "small": pygame.font.SysFont("consolas", 14, bold=False),
            "med": pygame.font.SysFont("consolas", 18, bold=True),
            "big": pygame.font.SysFont("consolas", 56, bold=True),
        }
        # maze
        self._build_maze()
        # window
        self._build_window()
        # RL
        self.env = MazeEnvironment(self.maze)
        self.agent = QLearningAgent(state_size=(self.maze.width, self.maze.height))
        self.stats = Statistics()
        # renderer
        self.renderer = MazeRenderer(self.maze, cell_size=self.cell_size)
        self.renderer.env = self.env
        self.renderer.agent = self.agent
        self.renderer.shortest_path = self.maze.bfs_shortest_path(
            self.maze.start, self.maze.goal)
        # player
        self.player = AnimatedPlayer(self.env, self.cell_size,
                                     self.renderer.offset_x,
                                     self.renderer.offset_y)
        self.particles = ParticleSystem()
        # hud
        self.hud = HUD(self.fonts["small"], self.fonts["med"], self.fonts["big"])
        # training
        self.trainer = TrainingManager(self.env, self.agent, self.stats,
                                       self.maze)
        # replay
        self.replay = ReplayManager(self.trainer.best_path, self.player, self.env)
        # menu
        self.menu = Menu(self.screen_w, self.screen_h, self.fonts)
        # state
        self.mode = Game.MODE_MENU
        self.clock = pygame.time.Clock()
        self.fps = 60
        self.show_fps = True
        self.paused = False
        self.training_episodes_target = DEFAULT_EPISODES
        self.ai_step_timer = 0.0
        self.ai_step_interval = 0.12
        self.train_step_timer = 0.0
        self.current_action = "-"
        self.last_reward = 0.0
        self.last_state_action = None
        self.human_done = False
        self.ai_done = False
        self.message = ""
        self.message_timer = 0.0
        self.frame_count = 0

    # ---------- setup ----------
    def _build_maze(self):
        w, h = self.maze_size
        self.maze = Maze(w, h, seed=self.seed)

    def _compute_cell_size(self):
        # adapt to maze size, fit ~ 1100x800 usable area
        max_w, max_h = 1000, 720
        cs_w = max_w // self.maze.width
        cs_h = max_h // self.maze.height
        cs = max(20, min(48, min(cs_w, cs_h)))
        self.cell_size = cs
        self.screen_w = self.maze.width * cs + 80 + 360
        self.screen_h = max(self.maze.height * cs + 80, 720)

    def _build_window(self):
        self._compute_cell_size()
        self.screen = pygame.display.set_mode(
            (self.screen_w, self.screen_h), pygame.SCALED, vsync=1)

    # ---------- helpers ----------
    def show_msg(self, msg, duration=2.0):
        self.message = msg
        self.message_timer = duration

    def reset_environment(self):
        self.env.reset()
        self.player.set_cell(*self.env.start, instant=True)
        self.particles.particles.clear()
        self.player.trail.points.clear()
        self.human_done = False
        self.ai_done = False

    def set_mode(self, mode):
        self.mode = mode
        self.reset_environment()
        if mode == Game.MODE_TRAIN:
            self.trainer.start(self.training_episodes_target)
            self.show_msg(f"Training {self.training_episodes_target} episodes...",
                          duration=2.0)
        elif mode == Game.MODE_REPLAY:
            if not self.trainer.best_path:
                # use shortest path as a demo
                self.trainer.best_path = list(self.renderer.shortest_path)
                self.show_msg("No best path yet — showing BFS shortest path.",
                              duration=3.0)
            self.replay = ReplayManager(self.trainer.best_path,
                                        self.player, self.env)
            self.replay.start()
        elif mode == Game.MODE_AI:
            self.show_msg("AI Play — using greedy policy.", duration=2.0)

    # ---------- input ----------
    def handle_events(self):
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.quit()
            elif ev.type == pygame.KEYDOWN:
                self.handle_key(ev.key)
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                if self.mode == Game.MODE_MENU:
                    action = self.menu.click(ev.pos)
                    self._handle_menu_action(action)

    def _handle_menu_action(self, action):
        if action == "train":
            self.set_mode(Game.MODE_TRAIN)
        elif action == "human":
            self.set_mode(Game.MODE_HUMAN)
        elif action == "ai":
            self.set_mode(Game.MODE_AI)
        elif action == "replay":
            self.set_mode(Game.MODE_REPLAY)
        elif action == "quit":
            self.quit()

    def handle_key(self, key):
        if key == pygame.K_ESCAPE:
            if self.mode == Game.MODE_MENU:
                self.quit()
            else:
                self.mode = Game.MODE_MENU
                self.menu = Menu(self.screen_w, self.screen_h, self.fonts)
            return
        if key == pygame.K_SPACE:
            self.paused = not self.paused
            return
        if key == pygame.K_r:
            self.reset_environment()
            return
        if key == pygame.K_t:
            self.set_mode(Game.MODE_TRAIN)
            return
        if key == pygame.K_h:
            self.set_mode(Game.MODE_HUMAN)
            return
        if key == pygame.K_p:
            self.set_mode(Game.MODE_AI)
            return
        if key == pygame.K_b:
            self.set_mode(Game.MODE_REPLAY)
            return
        if key == pygame.K_g:
            self.renderer.show_grid = not self.renderer.show_grid
            return
        if key == pygame.K_f:
            self.show_fps = not self.show_fps
            return
        if key == pygame.K_q:
            self.renderer.show_q_overlay = not self.renderer.show_q_overlay
            return
        if key == pygame.K_m:
            self.renderer.show_heatmap = not self.renderer.show_heatmap
            self.renderer.show_q_overlay = False
            return
        if key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self.trainer.speed_multiplier = min(20.0,
                self.trainer.speed_multiplier * 1.5)
            self.show_msg(f"Training speed x{self.trainer.speed_multiplier:.1f}",
                          duration=1.2)
            return
        if key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.trainer.speed_multiplier = max(0.1,
                self.trainer.speed_multiplier / 1.5)
            self.show_msg(f"Training speed x{self.trainer.speed_multiplier:.1f}",
                          duration=1.2)
            return
        if self.mode == Game.MODE_HUMAN and not self.human_done:
            action = None
            if key in (pygame.K_UP, pygame.K_w):
                action = 0
            elif key in (pygame.K_RIGHT, pygame.K_d):
                action = 1
            elif key in (pygame.K_DOWN, pygame.K_s):
                action = 2
            elif key in (pygame.K_LEFT, pygame.K_a):
                action = 3
            if action is not None:
                self._human_step(action)

    def _human_step(self, action):
        if self.env.done:
            return
        s = self.env.state
        ns, r, done = self.env.step(action)
        self.last_reward = r
        self.current_action = DIR_NAMES[action]
        if ns != s:
            self.player.set_cell(*ns)
        if done:
            self.human_done = True
            if ns == self.env.goal:
                px, py = self.player.target_px
                self.particles.burst(px, py, count=60, color=GOAL_COLOR)
                self.show_msg("You reached the goal!", duration=2.5)
            else:
                self.show_msg("Out of steps!", duration=2.0)

    # ---------- update ----------
    def update(self, dt):
        self.frame_count += 1
        if self.message_timer > 0:
            self.message_timer -= dt
        self.renderer.update(dt)
        self.particles.update(dt)

        if self.paused:
            return

        if self.mode == Game.MODE_MENU:
            mp = pygame.mouse.get_pos()
            self.menu.update(dt, mp)
            return

        if self.mode == Game.MODE_HUMAN:
            self.player.update(dt)
            return

        if self.mode == Game.MODE_AI:
            self._update_ai(dt)
            return

        if self.mode == Game.MODE_TRAIN:
            self._update_train(dt)
            return

        if self.mode == Game.MODE_REPLAY:
            self.replay.update(dt, self.particles)
            self.player.update(dt)
            if not self.replay.active and self.replay.index >= len(self.replay.path) - 1:
                # ensure player ends on last cell
                pass
            return

    def _update_ai(self, dt):
        if self.env.done:
            self.player.update(dt)
            if not self.ai_done:
                self.ai_done = True
                if self.env.state == self.env.goal:
                    px, py = self.player.target_px
                    self.particles.burst(px, py, count=60, color=GOAL_COLOR)
                    self.show_msg("AI reached the goal!", duration=2.5)
            return
        self.ai_step_timer += dt
        if self.ai_step_timer >= self.ai_step_interval:
            self.ai_step_timer = 0.0
            s = self.env.state
            a = self.agent.best_action(s, self.env)
            if a is None:
                self.ai_done = True
                return
            ns, r, done = self.env.step(a)
            self.last_reward = r
            self.current_action = DIR_NAMES[a]
            self.player.set_cell(*ns)
            if done and ns == self.env.goal:
                px, py = self.player.target_px
                self.particles.burst(px, py, count=60, color=GOAL_COLOR)
                self.show_msg("AI reached the goal!", duration=2.5)
            elif done:
                self.show_msg("AI ran out of steps.", duration=2.0)
        self.player.update(dt)

    def _update_train(self, dt):
        def on_step(state, action):
            self.current_action = DIR_NAMES[action]
            self.player.set_cell(*state)

        def on_episode_done(ep, success):
            if success:
                self.show_msg(f"Episode {ep}: SUCCESS", duration=0.5)

        self.trainer.tick(dt, on_step=on_step, on_episode_done=on_episode_done)
        self.player.update(dt)
        if self.trainer.finished:
            self._on_training_finished()

    def _on_training_finished(self):
        self.trainer.finished = False
        # save artifacts
        q_path = os.path.join(OUT_DIR, "q_table.npy")
        self.agent.save(q_path)
        csv_path = os.path.join(OUT_DIR, "metrics.csv")
        self.stats.export_csv(csv_path)
        # learned path
        learned = self.agent.policy_path(self.env)
        self.renderer.learned_path = learned
        self.renderer.shortest_path = self.trainer.shortest_path
        graph_path = os.path.join(OUT_DIR, "graphs.png")
        self.stats.plot_graphs(
            self.agent, self.maze,
            len(self.trainer.shortest_path),
            len(learned),
            graph_path,
        )
        self.show_msg(
            f"Training done. Saved → {OUT_DIR}/ "
            f"(q_table.npy, metrics.csv, graphs.png)",
            duration=4.0)

    # ---------- render ----------
    def render(self):
        self.screen.fill(BG_TOP)
        # gradient bg
        self.renderer.draw_background(self.screen)

        if self.mode == Game.MODE_MENU:
            self.menu.draw(self.screen)
            self._draw_mode_label()
            return

        # maze
        self.renderer.draw_maze(self.screen)

        if self.renderer.show_heatmap:
            self.renderer.draw_heatmap(self.screen, self.agent)
        if self.renderer.show_q_overlay:
            self.renderer.draw_q_overlay(self.screen, self.agent,
                                         self.fonts["small"])

        # player + particles
        self.player.draw(self.screen)
        self.particles.draw(self.screen)

        # HUD
        self._draw_hud()
        self._draw_mode_label()
        self._draw_help_bar()

        if self.message_timer > 0:
            self._draw_message()

        if self.paused:
            self._draw_pause_overlay()

    def _draw_hud(self):
        hud_data = {}
        hud_data["Mode"] = self.mode.upper()
        hud_data["Episode"] = (
            f"{self.trainer.episode}/{self.trainer.total_episodes}"
            if self.mode == Game.MODE_TRAIN else "-"
        )
        hud_data["Reward"] = f"{self.last_reward:.3f}"
        hud_data["Ep Reward"] = f"{self.trainer.episode_reward:.3f}"
        hud_data["Steps"] = f"{self.env.steps}"
        hud_data["Ep Steps"] = f"{self.trainer.episode_steps}"
        hud_data["Success Rate"] = f"{self.stats.success_rate() * 100:.1f}%"
        hud_data["Action"] = self.current_action
        hud_data["FPS"] = f"{self.clock.get_fps():.0f}"
        hud_data["Epsilon"] = f"{self.agent.epsilon:.3f}"
        hud_data["Train Speed"] = f"x{self.trainer.speed_multiplier:.1f}"
        hud_data["Visited Cells"] = f"{len(self.env.visited)}"
        hud_data["Wall Hits"] = f"{self.env.wall_hits}"
        hud_data["Q Updates"] = f"{self.agent.updates}"
        hud_data["Best Steps"] = f"{self.trainer.best_steps if self.trainer.best_steps < 1_000_000 else '-'}"
        self.hud.set(hud_data)
        x = self.screen_w - 340
        y = 40
        self.hud.draw(self.screen, x, y, 320, 560)

    def _draw_mode_label(self):
        label = f"Mode: {self.mode.upper()}"
        t = self.fonts["med"].render(label, True, TEXT_ACCENT)
        self.screen.blit(t, (40, 12))

    def _draw_help_bar(self):
        keys = "[T]rain  [H]uman  [P]AI  [B]Replay  [R]eset  [SPACE]Pause  [G]rid  [Q]Q-vals  [M]Heat  [F]FPS  [+/-]Speed  [ESC]Menu"
        t = self.fonts["small"].render(keys, True, TEXT_SECONDARY)
        self.screen.blit(t, (40, self.screen_h - 24))

    def _draw_message(self):
        s = self.fonts["med"].render(self.message, True, TEXT_ACCENT)
        box = pygame.Surface((s.get_width() + 30, s.get_height() + 18),
                             pygame.SRCALPHA)
        box.fill(PANEL_BG)
        pygame.draw.rect(box, (90, 110, 160, 255),
                         (0, 0, box.get_width(), box.get_height()),
                         1, border_radius=10)
        box.blit(s, (15, 9))
        x = self.screen_w // 2 - box.get_width() // 2
        y = 60
        self.screen.blit(box, (x, y))

    def _draw_pause_overlay(self):
        s = pygame.Surface((self.screen_w, self.screen_h), pygame.SRCALPHA)
        s.fill((0, 0, 0, 140))
        self.screen.blit(s, (0, 0))
        t = self.fonts["big"].render("PAUSED", True, TEXT_ACCENT)
        self.screen.blit(t, (self.screen_w // 2 - t.get_width() // 2,
                             self.screen_h // 2 - t.get_height() // 2))

    # ---------- main loop ----------
    def run(self):
        running = True
        while running:
            dt = min(self.clock.tick(self.fps) / 1000.0, 0.05)
            self.handle_events()
            self.update(dt)
            self.render()
            pygame.display.flip()
        pygame.quit()

    def quit(self):
        pygame.quit()
        sys.exit(0)


# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------
def main():
    # Pick a default maze size — supports 10x10, 15x15, 20x20
    sizes = [(10, 10), (15, 15), (20, 20)]
    size_idx = 1  # default 15x15
    if len(sys.argv) > 1:
        try:
            n = int(sys.argv[1])
            if n in (10, 15, 20):
                size_idx = sizes.index((n, n))
        except ValueError:
            pass
    game = Game(maze_size=sizes[size_idx], seed=SEED)
    game.run()


if __name__ == "__main__":
    main()