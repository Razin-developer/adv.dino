"""Custom callbacks used during RL training."""

from __future__ import annotations

import time
import json
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from game import utils


class DinoTrainingCallback(BaseCallback):
    """Track episode-level metrics and write them to disk for later analysis."""

    def __init__(self, episode_log_path: Path, model_name: str, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self.episode_log_path = episode_log_path
        self.model_name = model_name
        self.training_start_timestamp = ""
        self.episode_rewards: list[float] = []
        self.episode_scores: list[int] = []
        self.final_timesteps = 0

    def _on_training_start(self) -> None:
        self.episode_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.training_start_timestamp = utils.timestamp_now()

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for info, done in zip(infos, dones):
            if not done:
                continue

            episode_info = info.get("episode")
            if not episode_info:
                continue

            reward = float(episode_info["r"])
            score = int(info.get("score", 0))
            record = {
                "timestamp": utils.timestamp_now(),
                "model_name": self.model_name,
                "timestep": int(self.num_timesteps),
                "reward": reward,
                "score": score,
                "length": int(episode_info["l"]),
            }
            self.episode_rewards.append(reward)
            self.episode_scores.append(score)

            with self.episode_log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

        return True

    def _on_training_end(self) -> None:
        self.final_timesteps = int(self.num_timesteps)

    def build_summary(self, *, requested_timesteps: int, model_path: str) -> dict[str, object]:
        average_reward = sum(self.episode_rewards) / len(self.episode_rewards) if self.episode_rewards else 0.0
        return {
            "model_name": self.model_name,
            "requested_timesteps": int(requested_timesteps),
            "total_timesteps": int(self.final_timesteps or requested_timesteps),
            "best_reward": max(self.episode_rewards) if self.episode_rewards else 0.0,
            "average_reward": average_reward,
            "best_score": max(self.episode_scores) if self.episode_scores else 0,
            "training_start_timestamp": self.training_start_timestamp,
            "training_end_timestamp": utils.timestamp_now(),
            "model_path": model_path,
            "episodes_logged": len(self.episode_rewards),
        }


class MaxSecondsCallback(BaseCallback):
    """Stop training cleanly after a wall-clock limit."""

    def __init__(self, max_seconds: float, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self.max_seconds = float(max_seconds)
        self.start_time = 0.0

    def _on_training_start(self) -> None:
        self.start_time = time.perf_counter()

    def _on_step(self) -> bool:
        elapsed = time.perf_counter() - self.start_time
        if elapsed >= self.max_seconds:
            if self.verbose > 0:
                print(f"Stopping training after reaching the wall-clock limit of {self.max_seconds:.0f} seconds.")
            return False
        return True
