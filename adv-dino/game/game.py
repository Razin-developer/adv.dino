"""Main game controller and reusable simulation API."""

from __future__ import annotations

from dataclasses import dataclass
import sys
from pathlib import Path

import pygame

from . import constants, utils
from .dino import Dino
from .ground import Ground
from .obstacle import Obstacle, create_random_obstacle


@dataclass
class NextObstacleState:
    distance: float
    width: float
    height: float
    y: float
    obstacle_type: int


class DinoGame:
    """Shared game engine for manual play, AI playback, and RL training."""

    def __init__(
        self,
        *,
        render_mode: str | None = "human",
        realtime: bool = True,
        speed_multiplier: float = 1.0,
        title: str = "adv.dino",
        leaderboard_path: Path | None = None,
    ) -> None:
        self.render_mode = render_mode
        self.realtime = realtime
        self.speed_multiplier = max(0.1, speed_multiplier)
        self.title = title
        self.leaderboard_path = leaderboard_path or utils.project_root() / "data" / "leaderboard.json"

        self.screen: pygame.Surface | None = None
        self.world_surface: pygame.Surface | None = None
        self.clock: pygame.time.Clock | None = None
        self.ui_font: pygame.font.Font | None = None
        self.title_font: pygame.font.Font | None = None
        self.small_font: pygame.font.Font | None = None

        self.quit_requested = False
        self.debug_mode = False
        self.best_score = 0
        self.overlay_lines: list[str] = []
        self.last_action = constants.ACTION_NOTHING
        self.last_action_name = utils.action_to_name(constants.ACTION_NOTHING)
        self.episode_number = 0

        if self.render_mode == "human":
            pygame.init()
            pygame.display.set_caption(self.title)
            self.screen = pygame.display.set_mode((constants.WINDOW_WIDTH, constants.WINDOW_HEIGHT))
            self.world_surface = pygame.Surface((constants.WORLD_WIDTH, constants.WORLD_HEIGHT))
            self.clock = pygame.time.Clock()
            self.ui_font = pygame.font.SysFont("consolas", 14)
            self.title_font = pygame.font.SysFont("consolas", 22, bold=True)
            self.small_font = pygame.font.SysFont("consolas", 11)

        self.reset(start_immediately=False)

    def reset(self, seed: int | None = None, start_immediately: bool = True) -> dict[str, object]:
        utils.seed_random(seed)
        self.best_score = max(self.best_score, getattr(self, "score", 0))
        self.episode_number += 1

        self.dino = Dino()
        self.ground = Ground()
        self.obstacle: Obstacle | None = None
        self.started = start_immediately
        self.game_over = False
        self.elapsed_ms = 0.0
        self.game_over_time_ms = 0.0
        self.current_speed = constants.INITIAL_GAME_SPEED
        self.distance_ran = 0.0
        self.score = 0
        self.obstacles_cleared = 0
        self.next_spawn_buffer = 120.0
        self.current_obstacle_passed = False
        self.just_passed_obstacle = False
        self.just_collided = False
        self.last_action = constants.ACTION_NOTHING
        self.last_action_name = utils.action_to_name(constants.ACTION_NOTHING)

        return self.get_info()

    def step(self, action: int) -> dict[str, object]:
        self.last_action = int(action)
        self.last_action_name = utils.action_to_name(self.last_action)
        self.just_passed_obstacle = False
        self.just_collided = False

        wants_duck = self._apply_action(self.last_action)
        active = self.started and not self.game_over

        if active:
            self.elapsed_ms += constants.FIXED_TIMESTEP_MS
            self.current_speed = min(constants.MAX_GAME_SPEED, self.current_speed + constants.ACCELERATION)
            self.distance_ran += self.current_speed
            self.score = round(self.distance_ran * constants.SCORE_COEFFICIENT)

            self.dino.update(constants.FIXED_TIMESTEP_MS, wants_duck=wants_duck, active=True)
            self.ground.update(constants.FIXED_TIMESTEP_MS, self.current_speed, active=True)
            self._update_obstacle()

            if self.obstacle and utils.collision_detect(self.dino.collision_rects, self.obstacle.collision_rects):
                self.game_over = True
                self.game_over_time_ms = 0.0
                self.best_score = max(self.best_score, self.score)
                self.just_collided = True
                self.dino.crash()
        else:
            self.dino.update(constants.FIXED_TIMESTEP_MS, wants_duck=False, active=False)
            self.ground.update(constants.FIXED_TIMESTEP_MS, self.current_speed, active=False)
            if self.game_over:
                self.game_over_time_ms += constants.FIXED_TIMESTEP_MS

        return self.get_info()

    def render(self, overlay_lines: list[str] | None = None) -> None:
        if self.render_mode != "human" or self.screen is None or self.world_surface is None:
            return

        if overlay_lines is not None:
            self.overlay_lines = overlay_lines

        self.screen.fill(constants.BG_COLOR)
        self.world_surface.fill(constants.BG_COLOR)

        self.ground.render(self.world_surface)
        if self.obstacle:
            self.obstacle.render(self.world_surface, debug=self.debug_mode)
        self.dino.render(self.world_surface, debug=self.debug_mode)

        self._render_hud()
        if not self.started and not self.game_over:
            self._render_start_prompt()
        if self.game_over:
            self._render_game_over()
        if self.debug_mode:
            self._render_debug_panel()

        scaled_surface = pygame.transform.smoothscale(
            self.world_surface,
            (constants.VIEWPORT_WIDTH, constants.VIEWPORT_HEIGHT),
        )
        self.screen.blit(scaled_surface, (constants.VIEWPORT_X, constants.VIEWPORT_Y))
        pygame.display.flip()

    def tick(self) -> None:
        if self.clock is None or not self.realtime:
            return
        target_fps = max(1, int(constants.FPS * self.speed_multiplier))
        self.clock.tick(target_fps)

    def process_events(self) -> dict[str, bool]:
        events = {"quit": False, "jump": False, "restart": False}
        if self.render_mode != "human":
            return events

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.quit_requested = True
                events["quit"] = True
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.quit_requested = True
                    events["quit"] = True
                elif event.key == pygame.K_d:
                    self.debug_mode = not self.debug_mode
                elif event.key in (pygame.K_SPACE, pygame.K_UP):
                    events["jump"] = True
                elif event.key == pygame.K_r:
                    events["restart"] = True
            elif event.type == pygame.KEYUP:
                if event.key in (pygame.K_SPACE, pygame.K_UP):
                    self.dino.end_jump()

        return events

    def close(self) -> None:
        if self.render_mode == "human" and pygame.get_init():
            pygame.quit()

    def run(self) -> None:
        if self.render_mode != "human":
            raise RuntimeError("Manual run requires render_mode='human'.")

        self.reset(start_immediately=False)
        logged_episode = False

        while not self.quit_requested:
            events = self.process_events()
            if events["quit"]:
                break

            if self.game_over and events["restart"]:
                self.reset(start_immediately=False)
                logged_episode = False

            action = constants.ACTION_NOTHING
            if not self.game_over:
                if events["jump"]:
                    action = constants.ACTION_JUMP
                elif pygame.key.get_pressed()[pygame.K_DOWN]:
                    action = constants.ACTION_DUCK

            self.step(action)

            if self.game_over and not logged_episode:
                utils.append_leaderboard_entry(
                    self.leaderboard_path,
                    mode="human",
                    score=self.score,
                    episode_number=self.episode_number,
                )
                logged_episode = True

            self.render()
            self.tick()

        self.close()
        sys.exit()

    def set_overlay_lines(self, lines: list[str]) -> None:
        self.overlay_lines = lines

    def get_info(self) -> dict[str, object]:
        obstacle_state = self.get_next_obstacle_state()
        return {
            "score": self.score,
            "best_score": self.best_score,
            "game_over": self.game_over,
            "started": self.started,
            "current_speed": self.current_speed,
            "dino_y": float(self.dino.y),
            "dino_velocity_y": float(self.dino.jump_velocity if self.dino.jumping else 0.0),
            "is_jumping": self.dino.jumping,
            "is_ducking": self.dino.ducking,
            "passed_obstacle": self.just_passed_obstacle,
            "collided": self.just_collided,
            "obstacles_cleared": self.obstacles_cleared,
            "episode_number": self.episode_number,
            "action": self.last_action,
            "action_name": self.last_action_name,
            "next_obstacle_distance": obstacle_state.distance,
            "next_obstacle_width": obstacle_state.width,
            "next_obstacle_height": obstacle_state.height,
            "next_obstacle_y": obstacle_state.y,
            "next_obstacle_type": obstacle_state.obstacle_type,
        }

    def get_next_obstacle_state(self) -> NextObstacleState:
        if self.obstacle is None:
            return NextObstacleState(
                distance=float(constants.WORLD_WIDTH),
                width=0.0,
                height=0.0,
                y=0.0,
                obstacle_type=0,
            )

        return NextObstacleState(
            distance=max(0.0, self.obstacle.x - self.dino.x),
            width=float(self.obstacle.width),
            height=float(self.obstacle.height),
            y=float(self.obstacle.y),
            obstacle_type=utils.obstacle_type_to_id(self.obstacle.type.name),
        )

    def get_observation_vector(self, normalized: bool = True) -> list[float]:
        obstacle_state = self.get_next_obstacle_state()
        velocity = self.dino.jump_velocity if self.dino.jumping else 0.0

        if not normalized:
            return [
                obstacle_state.distance,
                obstacle_state.width,
                obstacle_state.height,
                obstacle_state.y,
                float(obstacle_state.obstacle_type),
                self.current_speed,
                float(self.dino.y),
                float(velocity),
                float(self.dino.jumping),
                float(self.dino.ducking),
            ]

        return [
            min(2.0, obstacle_state.distance / constants.WORLD_WIDTH),
            obstacle_state.width / constants.BIRD_WIDTH,
            obstacle_state.height / constants.BIG_CACTUS_HEIGHT,
            obstacle_state.y / constants.WORLD_HEIGHT,
            obstacle_state.obstacle_type / 4.0,
            self.current_speed / constants.MAX_GAME_SPEED,
            self.dino.y / constants.GROUND_Y,
            max(-1.0, min(1.0, velocity / 15.0)),
            float(self.dino.jumping),
            float(self.dino.ducking),
        ]

    def _apply_action(self, action: int) -> bool:
        wants_duck = action == constants.ACTION_DUCK

        if action == constants.ACTION_JUMP and not self.game_over:
            if not self.started:
                self.started = True
            self.dino.start_jump(self.current_speed)

        return wants_duck

    def _update_obstacle(self) -> None:
        if self.obstacle is not None:
            self.obstacle.update(constants.FIXED_TIMESTEP_MS, self.current_speed)

            if not self.current_obstacle_passed and (self.obstacle.x + self.obstacle.width) < self.dino.x:
                self.current_obstacle_passed = True
                self.just_passed_obstacle = True
                self.obstacles_cleared += 1

            if self.obstacle.remove:
                self.next_spawn_buffer = max(40.0, self.obstacle.followup_gap * 0.22)
                self.obstacle = None
            return

        if self.elapsed_ms < constants.CLEAR_TIME_MS:
            return

        self.next_spawn_buffer -= self.current_speed
        if self.next_spawn_buffer <= 0:
            self.obstacle = create_random_obstacle(self.current_speed)
            self.current_obstacle_passed = False
            self.next_spawn_buffer = 0.0

    def _render_hud(self) -> None:
        assert self.world_surface is not None
        assert self.ui_font is not None
        assert self.small_font is not None

        score_text = utils.format_score(self.score)
        best_text = utils.format_score(self.best_score)
        utils.draw_text(self.world_surface, self.ui_font, score_text, constants.TEXT_COLOR, (540, 10))
        utils.draw_text(self.world_surface, self.ui_font, f"HI {best_text}", constants.TEXT_COLOR, (462, 10))
        utils.draw_text(self.world_surface, self.small_font, "D debug", constants.ACCENT_COLOR, (8, 8))

        for index, line in enumerate(self.overlay_lines[:6]):
            utils.draw_text(self.world_surface, self.small_font, line, constants.TEXT_COLOR, (8, 24 + index * 10))

    def _render_start_prompt(self) -> None:
        assert self.world_surface is not None
        assert self.ui_font is not None
        utils.draw_centered_text(
            self.world_surface,
            self.ui_font,
            "Press SPACE or UP to start",
            constants.TEXT_COLOR,
            (constants.WORLD_WIDTH // 2, 46),
        )

    def _render_game_over(self) -> None:
        assert self.world_surface is not None
        assert self.title_font is not None
        assert self.ui_font is not None
        assert self.small_font is not None

        overlay = pygame.Surface((constants.WORLD_WIDTH, constants.WORLD_HEIGHT), pygame.SRCALPHA)
        overlay.fill(constants.OVERLAY_COLOR)
        self.world_surface.blit(overlay, (0, 0))

        center_x = constants.WORLD_WIDTH // 2
        utils.draw_centered_text(self.world_surface, self.title_font, "GAME OVER", constants.TEXT_COLOR, (center_x, 42))
        utils.draw_centered_text(
            self.world_surface,
            self.ui_font,
            f"Score {utils.format_score(self.score)}   Best {utils.format_score(self.best_score)}",
            constants.TEXT_COLOR,
            (center_x, 68),
        )
        utils.draw_centered_text(
            self.world_surface,
            self.small_font,
            "Press R to restart or ESC to quit",
            constants.ACCENT_COLOR,
            (center_x, 92),
        )

    def _render_debug_panel(self) -> None:
        assert self.world_surface is not None
        assert self.small_font is not None

        panel_rect = pygame.Rect(8, constants.WORLD_HEIGHT - constants.DEBUG_PANEL_HEIGHT - 6, 255, constants.DEBUG_PANEL_HEIGHT)
        pygame.draw.rect(self.world_surface, (255, 255, 255), panel_rect)
        pygame.draw.rect(self.world_surface, constants.DEBUG_COLOR, panel_rect, 1)

        obstacle_name = self.obstacle.type.name if self.obstacle else "none"
        obstacle_x = f"{self.obstacle.x:.1f}" if self.obstacle else "-"
        lines = utils.format_debug_lines(
            [
                ("state", self.dino.status),
                ("jumping", self.dino.jumping),
                ("ducking", self.dino.ducking),
                ("speed_drop", self.dino.speed_drop),
                ("speed", f"{self.current_speed:.2f}"),
                ("score", self.score),
                ("obstacle", obstacle_name),
                ("obstacle_x", obstacle_x),
            ]
        )

        for index, line in enumerate(lines[:4]):
            utils.draw_text(self.world_surface, self.small_font, line, constants.TEXT_COLOR, (14, panel_rect.top + 7 + index * 10))
        for index, line in enumerate(lines[4:]):
            utils.draw_text(self.world_surface, self.small_font, line, constants.TEXT_COLOR, (140, panel_rect.top + 7 + index * 10))
