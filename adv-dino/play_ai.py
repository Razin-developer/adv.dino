"""Load a trained model and watch it play the Dino game visually."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import DQN

from env import DinoEnv
from game import constants, utils


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Watch a trained Dino DQN model play.")
    parser.add_argument("--model", type=str, default="models/dino_dqn.zip", help="Path to the trained model.")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model_path = Path(args.model)
    model = DQN.load(str(model_path))
    env = DinoEnv(render_mode="human", speed=args.speed)
    observation, _ = env.reset()

    logged_episode = False
    death_timer_ms = 0.0

    while not env.game.quit_requested:
        events = env.game.process_events()
        if events["quit"]:
            break

        if env.game.game_over:
            if not logged_episode:
                utils.append_leaderboard_entry(
                    utils.project_root() / "data" / "leaderboard.json",
                    mode="ai",
                    score=env.game.score,
                    model_name=model_path.stem,
                    episode_number=env.game.episode_number,
                )
                logged_episode = True

            death_timer_ms += constants.FIXED_TIMESTEP_MS
            env.game.set_overlay_lines(
                [
                    "Mode: ai",
                    f"Model: {model_path.stem}",
                    f"Action: {env.game.last_action_name}",
                    f"FPS: {env.game.clock.get_fps():.1f}" if env.game.clock is not None else "FPS: n/a",
                    "Restarting...",
                ]
            )
            env.render()

            if death_timer_ms >= constants.GAMEOVER_CLEAR_TIME_MS:
                observation, _ = env.reset()
                death_timer_ms = 0.0
                logged_episode = False
            continue

        action, _ = model.predict(observation, deterministic=True)
        action = int(action)
        env.game.set_overlay_lines(
            [
                "Mode: ai",
                f"Model: {model_path.stem}",
                f"Action: {utils.action_to_name(action)}",
                f"FPS: {env.game.clock.get_fps():.1f}" if env.game.clock is not None else "FPS: n/a",
            ]
        )
        observation, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            death_timer_ms = 0.0

    env.close()


if __name__ == "__main__":
    main()
