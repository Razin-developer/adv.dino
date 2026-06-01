"""Scrolling horizon, track, and clouds."""

from __future__ import annotations

from dataclasses import dataclass

import pygame

from . import constants, utils


@dataclass
class Cloud:
    x: float
    y: int
    gap: int

    @property
    def remove(self) -> bool:
        return self.x < -50


class Ground:
    """Chrome-style horizon with a lightweight cloud system."""

    def __init__(self) -> None:
        self.track_offset = 0.0
        self.clouds: list[Cloud] = [self._create_cloud(initial_x=constants.WORLD_WIDTH - 40)]

    def update(self, delta_ms: float, speed: float, active: bool) -> None:
        if active:
            frames_elapsed = delta_ms / constants.FIXED_TIMESTEP_MS
            self.track_offset = (self.track_offset + speed * frames_elapsed) % 120.0

            cloud_speed = constants.BG_CLOUD_SPEED / 1000.0 * delta_ms * speed
            for cloud in self.clouds:
                cloud.x -= cloud_speed
            self.clouds = [cloud for cloud in self.clouds if not cloud.remove]

        if len(self.clouds) < constants.MAX_CLOUDS:
            if not self.clouds:
                self.clouds.append(self._create_cloud())
            else:
                last_cloud = self.clouds[-1]
                if (constants.WORLD_WIDTH - last_cloud.x) > last_cloud.gap and constants.CLOUD_FREQUENCY > utils.get_random_num(0, 100) / 100:
                    self.clouds.append(self._create_cloud())

    def render(self, surface: pygame.Surface) -> None:
        for cloud in self.clouds:
            self._render_cloud(surface, cloud)

        ground_y = constants.GROUND_Y
        pygame.draw.line(surface, constants.TRACK_COLOR, (0, ground_y), (constants.WORLD_WIDTH, ground_y), 2)

        for index in range(-1, 7):
            start_x = int(index * 100 - self.track_offset)
            pygame.draw.line(surface, constants.TRACK_COLOR, (start_x, ground_y + 7), (start_x + 42, ground_y + 7), 1)
            pygame.draw.line(surface, constants.TRACK_COLOR, (start_x + 55, ground_y + 10), (start_x + 82, ground_y + 10), 1)

    def _create_cloud(self, initial_x: float | None = None) -> Cloud:
        return Cloud(
            x=float(initial_x if initial_x is not None else constants.WORLD_WIDTH + 20),
            y=utils.get_random_num(constants.MIN_CLOUD_Y, constants.MAX_CLOUD_Y),
            gap=utils.get_random_num(constants.MIN_CLOUD_GAP, constants.MAX_CLOUD_GAP),
        )

    def _render_cloud(self, surface: pygame.Surface, cloud: Cloud) -> None:
        base_x = int(round(cloud.x))
        base_y = cloud.y
        pygame.draw.ellipse(surface, constants.CLOUD_COLOR, (base_x, base_y + 6, 30, 10))
        pygame.draw.ellipse(surface, constants.CLOUD_COLOR, (base_x + 10, base_y, 18, 12))
        pygame.draw.ellipse(surface, constants.CLOUD_COLOR, (base_x + 20, base_y + 5, 22, 10))
