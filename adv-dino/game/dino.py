"""Dino player entity and Chrome-style jump logic."""

from __future__ import annotations

from dataclasses import dataclass

import pygame

from . import constants, utils


@dataclass(frozen=True)
class DinoAnimationFrame:
    leg_lift: int
    body_drop: int


class Dino:
    """Player-controlled runner with Chrome-inspired movement rules."""

    RUNNING = "RUNNING"
    JUMPING = "JUMPING"
    DUCKING = "DUCKING"
    CRASHED = "CRASHED"
    WAITING = "WAITING"

    RUN_COLLISION_BOXES = (
        utils.CollisionBox(22, 0, 17, 16),
        utils.CollisionBox(1, 18, 30, 9),
        utils.CollisionBox(10, 35, 14, 8),
        utils.CollisionBox(1, 24, 29, 5),
        utils.CollisionBox(5, 30, 21, 4),
        utils.CollisionBox(9, 34, 15, 4),
    )
    DUCK_COLLISION_BOXES = (utils.CollisionBox(1, 18, 55, 25),)
    RUN_ANIMATION = (
        DinoAnimationFrame(0, 0),
        DinoAnimationFrame(4, 1),
    )
    DUCK_ANIMATION = (
        DinoAnimationFrame(0, 0),
        DinoAnimationFrame(3, 0),
    )

    def __init__(self) -> None:
        self.x = float(constants.DINO_START_X)
        self.y = float(constants.DINO_GROUND_Y)
        self.status = self.WAITING
        self.jumping = False
        self.ducking = False
        self.speed_drop = False
        self.reached_min_height = False
        self.jump_velocity = 0.0
        self.animation_timer = 0.0
        self.animation_index = 0

    @property
    def width(self) -> int:
        return constants.DINO_DUCK_WIDTH if self.ducking else constants.DINO_RUN_WIDTH

    @property
    def height(self) -> int:
        return constants.DINO_DUCK_HEIGHT if self.ducking else constants.DINO_RUN_HEIGHT

    @property
    def ground_y(self) -> float:
        return float(constants.DINO_DUCK_Y if self.ducking else constants.DINO_GROUND_Y)

    @property
    def min_jump_y(self) -> float:
        return float(constants.DINO_GROUND_Y - constants.MIN_JUMP_HEIGHT)

    @property
    def max_jump_y(self) -> float:
        return float(constants.MAX_JUMP_HEIGHT)

    @property
    def rect(self) -> pygame.Rect:
        return pygame.Rect(int(round(self.x)), int(round(self.y)), self.width, self.height)

    @property
    def grounded(self) -> bool:
        return not self.jumping and self.y >= self.ground_y

    @property
    def collision_rects(self) -> list[pygame.Rect]:
        boxes = self.DUCK_COLLISION_BOXES if self.ducking else self.RUN_COLLISION_BOXES
        return [box.to_rect(self.x, self.y) for box in boxes]

    def start_jump(self, speed: float) -> None:
        if self.jumping:
            return
        self.ducking = False
        self.status = self.JUMPING
        self.jumping = True
        self.speed_drop = False
        self.reached_min_height = False
        self.jump_velocity = constants.INITIAL_JUMP_VELOCITY - speed / 10.0

    def end_jump(self) -> None:
        if self.reached_min_height and self.jump_velocity < constants.DROP_VELOCITY:
            self.jump_velocity = constants.DROP_VELOCITY

    def crash(self) -> None:
        self.status = self.CRASHED
        self.jumping = False
        self.speed_drop = False
        self.ducking = False

    def update(self, delta_ms: float, wants_duck: bool, active: bool) -> None:
        if not active:
            self._update_animation(delta_ms)
            return

        if self.jumping:
            self._update_jump(delta_ms)

        if not self.jumping:
            self.ducking = wants_duck
            self.status = self.DUCKING if self.ducking else self.RUNNING
            self.y = float(constants.DINO_DUCK_Y if self.ducking else constants.DINO_GROUND_Y)
        elif wants_duck:
            self.speed_drop = True

        self._update_animation(delta_ms)

    def render(self, surface: pygame.Surface, debug: bool = False) -> None:
        rect = self.rect

        if self.ducking:
            frame = self.DUCK_ANIMATION[self.animation_index]
            body = pygame.Rect(rect.left + 2, rect.top + 10, 42, 14)
            head = pygame.Rect(rect.left + 39, rect.top + 6, 18, 14)
            pygame.draw.rect(surface, constants.DINO_COLOR, body, border_radius=3)
            pygame.draw.rect(surface, constants.DINO_COLOR, head, border_radius=3)
            pygame.draw.rect(surface, constants.DINO_COLOR, (rect.left + 10, rect.bottom - 6, 10, 6 - frame.leg_lift))
            pygame.draw.rect(surface, constants.DINO_COLOR, (rect.left + 28, rect.bottom - 4, 10, 4 - frame.leg_lift // 2))
            pygame.draw.rect(surface, constants.BG_COLOR, (head.right - 6, head.top + 3, 3, 3))
        else:
            frame = self.RUN_ANIMATION[self.animation_index]
            body = pygame.Rect(rect.left + 4, rect.top + 16 + frame.body_drop, 26, 18)
            head = pygame.Rect(rect.left + 18, rect.top, 20, 20)
            tail = [(body.left, body.top + 6), (body.left - 8, body.top + 2), (body.left, body.top + 12)]
            pygame.draw.rect(surface, constants.DINO_COLOR, body, border_radius=3)
            pygame.draw.rect(surface, constants.DINO_COLOR, head, border_radius=3)
            pygame.draw.polygon(surface, constants.DINO_COLOR, tail)
            pygame.draw.rect(surface, constants.BG_COLOR, (head.right - 7, head.top + 5, 3, 3))
            pygame.draw.rect(surface, constants.DINO_COLOR, (rect.left + 8, rect.bottom - 10 + frame.leg_lift, 6, 10 - frame.leg_lift))
            pygame.draw.rect(surface, constants.DINO_COLOR, (rect.left + 22, rect.bottom - 10, 6, 10 - (4 - frame.leg_lift)))

        if debug:
            utils.draw_collision_boxes(surface, self.collision_rects, constants.DEBUG_COLOR)

    def _update_jump(self, delta_ms: float) -> None:
        frames_elapsed = delta_ms / constants.FIXED_TIMESTEP_MS
        velocity_multiplier = constants.SPEED_DROP_COEFFICIENT if self.speed_drop else 1.0
        self.y += round(self.jump_velocity * velocity_multiplier * frames_elapsed)
        self.jump_velocity += constants.GRAVITY * frames_elapsed

        if self.y < self.min_jump_y or self.speed_drop:
            self.reached_min_height = True

        if self.y < self.max_jump_y or self.speed_drop:
            self.end_jump()

        if self.y > constants.DINO_GROUND_Y:
            self.y = float(constants.DINO_GROUND_Y)
            self.jumping = False
            self.speed_drop = False
            self.reached_min_height = False

    def _update_animation(self, delta_ms: float) -> None:
        if self.status in {self.JUMPING, self.CRASHED, self.WAITING}:
            return

        frame_time = 1000.0 / (8 if self.ducking else 12)
        self.animation_timer += delta_ms
        if self.animation_timer >= frame_time:
            self.animation_timer = 0.0
            self.animation_index = 1 - self.animation_index
