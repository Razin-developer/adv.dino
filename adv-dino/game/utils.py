"""Utility helpers shared across the game modules."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import random
from typing import Any, Iterable

import pygame

from . import constants


@dataclass(frozen=True)
class CollisionBox:
    """Axis-aligned collision box in world coordinates."""

    x: int
    y: int
    width: int
    height: int

    def to_rect(self, offset_x: float = 0.0, offset_y: float = 0.0) -> pygame.Rect:
        return pygame.Rect(
            int(round(offset_x + self.x)),
            int(round(offset_y + self.y)),
            self.width,
            self.height,
        )


def draw_text(
    surface: pygame.Surface,
    font: pygame.font.Font,
    text: str,
    color: tuple[int, int, int],
    position: tuple[int, int],
) -> None:
    text_surface = font.render(text, True, color)
    surface.blit(text_surface, position)


def draw_centered_text(
    surface: pygame.Surface,
    font: pygame.font.Font,
    text: str,
    color: tuple[int, int, int],
    center: tuple[int, int],
) -> None:
    text_surface = font.render(text, True, color)
    surface.blit(text_surface, text_surface.get_rect(center=center))


def get_random_num(minimum: int, maximum: int) -> int:
    """Return an inclusive random integer like Chromium's helper."""
    return random.randint(minimum, maximum)


def format_debug_lines(values: Iterable[tuple[str, object]]) -> list[str]:
    return [f"{name}: {value}" for name, value in values]


def format_score(score: int) -> str:
    return f"{score:0{constants.SCORE_DIGITS}d}"


def collision_detect(
    first: Iterable[pygame.Rect],
    second: Iterable[pygame.Rect],
) -> bool:
    """Collision check using fine-grained collision boxes."""
    return any(first_box.colliderect(second_box) for first_box in first for second_box in second)


def draw_collision_boxes(
    surface: pygame.Surface,
    rects: Iterable[pygame.Rect],
    color: tuple[int, int, int],
) -> None:
    for rect in rects:
        pygame.draw.rect(surface, color, rect, 1)


def seed_random(seed: int | None) -> None:
    if seed is not None:
        random.seed(seed)


def obstacle_type_to_id(name: str | None) -> int:
    mapping = {
        None: 0,
        "small_cactus": 1,
        "big_cactus": 2,
        "low_bird": 3,
        "high_bird": 4,
    }
    return mapping[name]


def action_to_name(action: int) -> str:
    mapping = {
        constants.ACTION_NOTHING: "nothing",
        constants.ACTION_JUMP: "jump",
        constants.ACTION_DUCK: "duck",
    }
    return mapping.get(action, "unknown")


def timestamp_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return default


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def append_json_list(path: Path, entry: dict[str, Any]) -> None:
    payload = load_json(path, [])
    if not isinstance(payload, list):
        payload = []
    payload.append(entry)
    save_json(path, payload)


def append_leaderboard_entry(
    path: Path,
    *,
    mode: str,
    score: int,
    model_name: str | None = None,
    episode_number: int | None = None,
) -> None:
    append_json_list(
        path,
        {
            "mode": mode,
            "score": int(score),
            "timestamp": timestamp_now(),
            "model_name": model_name,
            "episode_number": episode_number,
        },
    )


def append_training_stats(path: Path, run_stats: dict[str, Any]) -> None:
    payload = load_json(path, {"runs": []})
    if not isinstance(payload, dict) or "runs" not in payload or not isinstance(payload["runs"], list):
        payload = {"runs": []}
    payload["runs"].append(run_stats)
    save_json(path, payload)
