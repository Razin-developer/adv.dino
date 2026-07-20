"""Evaluate a trained DQN model over multiple Dino episodes."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import DQN

from env import DinoEnv
from game import constants, utils


def evaluate_model(
    *,
    model_path: str | Path,
    episodes: int = 20,
    render: bool = False,
    speed: float = 1.0,
) -> tuple[dict[str, object], Path]:
    model_path = Path(model_path)
    project_root = utils.project_root()
    exports_dir = project_root / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)

    env = DinoEnv(render_mode="human" if render else None, speed=speed, max_episode_steps=5_000)
    model = DQN.load(str(model_path))

    scores: list[int] = []
    rewards: list[float] = []

    for _ in range(episodes):
        observation, info = env.reset()
        done = False
        episode_reward = 0.0

        while not done and not env.game.quit_requested:
            if render:
                events = env.game.process_events()
                if events["quit"]:
                    break

            action, _ = model.predict(observation, deterministic=True)
            env.game.set_overlay_lines(
                [
                    f"Mode: evaluate",
                    f"Model: {model_path.stem}",
                    f"Action: {utils.action_to_name(int(action))}",
                ]
            )
            observation, reward, terminated, truncated, info = env.step(int(action))
            episode_reward += reward
            done = terminated or truncated

        if env.game.quit_requested:
            break

        scores.append(int(info["score"]))
        rewards.append(float(episode_reward))

    env.close()

    summary = {
        "model_name": model_path.stem,
        "model_path": str(model_path),
        "episodes_requested": int(episodes),
        "episodes_completed": len(scores),
        "average_score": sum(scores) / len(scores) if scores else 0.0,
        "best_score": max(scores) if scores else 0,
        "worst_score": min(scores) if scores else 0,
        "average_reward": sum(rewards) / len(rewards) if rewards else 0.0,
        "timestamp": utils.timestamp_now(),
    }
    output_path = exports_dir / f"evaluation_{model_path.stem}_{utils.timestamp_now().replace(':', '-')}.json"
    utils.save_json(output_path, summary)
    return summary, output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a trained Dino DQN model.")
    parser.add_argument("--model", type=str, default="models/dino_dqn.zip", help="Path to the model zip file.")
    parser.add_argument("--episodes", type=int, default=20, help="Number of episodes to evaluate.")
    parser.add_argument("--render", action="store_true", help="Render evaluation episodes.")
    parser.add_argument("--speed", type=float, default=1.0, help="Render speed multiplier.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    summary, output_path = evaluate_model(
        model_path=args.model,
        episodes=args.episodes,
        render=args.render,
        speed=args.speed,
    )
    print(f"Average score: {summary['average_score']:.2f}")
    print(f"Best score: {summary['best_score']}")
    print(f"Worst score: {summary['worst_score']}")
    print(f"Saved evaluation summary to {output_path}")


if __name__ == "__main__":
    main()
