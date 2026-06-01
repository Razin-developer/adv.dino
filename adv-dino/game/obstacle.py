"""Obstacle definitions and spawning helpers."""

from __future__ import annotations

from dataclasses import dataclass
import random

import pygame

from . import constants, utils


@dataclass(frozen=True)
class ObstacleType:
    name: str
    width: int
    height: int
    y_pos: int
    min_gap: int
    min_speed: float
    collision_boxes: tuple[utils.CollisionBox, ...]
    speed_offset: float = 0.0
    frame_rate_ms: float | None = None


SMALL_CACTUS = ObstacleType(
    name="small_cactus",
    width=constants.SMALL_CACTUS_WIDTH,
    height=constants.SMALL_CACTUS_HEIGHT,
    y_pos=constants.SMALL_CACTUS_Y,
    min_gap=120,
    min_speed=0.0,
    collision_boxes=(
        utils.CollisionBox(0, 7, 5, 27),
        utils.CollisionBox(4, 0, 6, 34),
        utils.CollisionBox(10, 4, 7, 14),
    ),
)

BIG_CACTUS = ObstacleType(
    name="big_cactus",
    width=constants.BIG_CACTUS_WIDTH,
    height=constants.BIG_CACTUS_HEIGHT,
    y_pos=constants.BIG_CACTUS_Y,
    min_gap=120,
    min_speed=0.0,
    collision_boxes=(
        utils.CollisionBox(0, 12, 7, 38),
        utils.CollisionBox(8, 0, 7, 49),
        utils.CollisionBox(13, 10, 10, 38),
    ),
)

LOW_BIRD = ObstacleType(
    name="low_bird",
    width=constants.BIRD_WIDTH,
    height=constants.BIRD_HEIGHT,
    y_pos=constants.LOW_BIRD_Y,
    min_gap=150,
    min_speed=constants.BIRD_MIN_SPEED,
    collision_boxes=(
        utils.CollisionBox(15, 15, 16, 5),
        utils.CollisionBox(18, 21, 24, 6),
        utils.CollisionBox(2, 14, 4, 3),
        utils.CollisionBox(6, 10, 4, 7),
        utils.CollisionBox(10, 8, 6, 9),
    ),
    speed_offset=constants.BIRD_SPEED_OFFSET,
    frame_rate_ms=1000.0 / 6.0,
)

HIGH_BIRD = ObstacleType(
    name="high_bird",
    width=constants.BIRD_WIDTH,
    height=constants.BIRD_HEIGHT,
    y_pos=constants.HIGH_BIRD_Y,
    min_gap=150,
    min_speed=constants.BIRD_MIN_SPEED,
    collision_boxes=LOW_BIRD.collision_boxes,
    speed_offset=constants.BIRD_SPEED_OFFSET,
    frame_rate_ms=1000.0 / 6.0,
)


OBSTACLE_POOL = (SMALL_CACTUS, BIG_CACTUS, LOW_BIRD, HIGH_BIRD)


class Obstacle:
    """Single obstacle instance in the horizon lane."""

    def __init__(self, obstacle_type: ObstacleType, speed: float) -> None:
        self.type = obstacle_type
        self.width = obstacle_type.width
        self.height = obstacle_type.height
        self.x = float(constants.WORLD_WIDTH)
        self.y = float(obstacle_type.y_pos)
        self.remove = False
        self.followup_gap = self._get_gap(speed)
        self.animation_timer = 0.0
        self.animation_frame = 0
        self.speed_adjustment = 0.0
        if obstacle_type.speed_offset:
            self.speed_adjustment = obstacle_type.speed_offset if random.random() > 0.5 else -obstacle_type.speed_offset

    @property
    def rect(self) -> pygame.Rect:
        return pygame.Rect(int(round(self.x)), int(round(self.y)), self.width, self.height)

    @property
    def collision_rects(self) -> list[pygame.Rect]:
        return [box.to_rect(self.x, self.y) for box in self.type.collision_boxes]

    @property
    def is_visible(self) -> bool:
        return self.x + self.width > 0

    def update(self, delta_ms: float, speed: float) -> None:
        effective_speed = speed + self.speed_adjustment
        frames_elapsed = delta_ms / constants.FIXED_TIMESTEP_MS
        self.x -= effective_speed * frames_elapsed

        if self.type.frame_rate_ms is not None:
            self.animation_timer += delta_ms
            if self.animation_timer >= self.type.frame_rate_ms:
                self.animation_timer = 0.0
                self.animation_frame = 1 - self.animation_frame

        if not self.is_visible:
            self.remove = True

    def render(self, surface: pygame.Surface, debug: bool = False) -> None:
        if "cactus" in self.type.name:
            self._render_cactus(surface)
        else:
            self._render_bird(surface)

        if debug:
            utils.draw_collision_boxes(surface, self.collision_rects, constants.DEBUG_COLOR)

    def _render_cactus(self, surface: pygame.Surface) -> None:
        rect = self.rect
        pygame.draw.rect(surface, constants.OBSTACLE_COLOR, rect, border_radius=2)
        pygame.draw.rect(surface, constants.OBSTACLE_COLOR, (rect.left + 4, rect.top - 9, 5, 15), border_radius=2)
        pygame.draw.rect(surface, constants.OBSTACLE_COLOR, (rect.right - 8, rect.top - 4, 4, 12), border_radius=2)

    def _render_bird(self, surface: pygame.Surface) -> None:
        rect = self.rect
        wing_y = rect.top + (7 if self.animation_frame == 0 else 15)
        body = pygame.Rect(rect.left + 11, rect.top + 14, 20, 10)
        head = pygame.Rect(rect.left + 31, rect.top + 10, 10, 10)
        pygame.draw.ellipse(surface, constants.OBSTACLE_COLOR, body)
        pygame.draw.ellipse(surface, constants.OBSTACLE_COLOR, head)
        pygame.draw.polygon(
            surface,
            constants.OBSTACLE_COLOR,
            [(rect.left + 13, rect.top + 17), (rect.left + 1, wing_y), (rect.left + 18, rect.top + 22)],
        )
        pygame.draw.line(surface, constants.OBSTACLE_COLOR, (rect.left + 35, rect.bottom - 5), (rect.left + 33, rect.bottom + 4), 2)
        pygame.draw.line(surface, constants.OBSTACLE_COLOR, (rect.left + 24, rect.bottom - 4), (rect.left + 26, rect.bottom + 4), 2)

    def _get_gap(self, speed: float) -> int:
        min_gap = round(self.width * speed + self.type.min_gap * constants.GAP_COEFFICIENT)
        max_gap = round(min_gap * constants.MAX_GAP_COEFFICIENT)
        return utils.get_random_num(min_gap, max_gap)


def create_random_obstacle(speed: float) -> Obstacle:
    """Spawn one obstacle using Chrome-like availability rules."""
    candidates = [obstacle for obstacle in OBSTACLE_POOL if speed >= obstacle.min_speed]
    weights = []
    for obstacle in candidates:
        if obstacle.name == "small_cactus":
            weights.append(0.34)
        elif obstacle.name == "big_cactus":
            weights.append(0.26)
        elif obstacle.name == "low_bird":
            weights.append(0.26)
        else:
            weights.append(0.14)
    chosen = random.choices(candidates, weights=weights, k=1)[0]
    return Obstacle(chosen, speed)
