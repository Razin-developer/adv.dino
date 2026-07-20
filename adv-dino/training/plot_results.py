"""Plot reward and score curves from logged training episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from game import utils


def plot_training_results(model_name: str | None = None, output_path: str | Path | None = None) -> Path:
    logs_dir = utils.project_root() / "logs"

    if model_name is not None:
        episode_log_path = logs_dir / f"{model_name}_episodes.jsonl"
    else:
        candidates = sorted(logs_dir.glob("*_episodes.jsonl"), key=lambda path: path.stat().st_mtime, reverse=True)
        if not candidates:
            raise FileNotFoundError("No episode logs were found in logs/.")
        episode_log_path = candidates[0]

    records = []
    with episode_log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        raise ValueError(f"No training records found in {episode_log_path}.")

    timesteps = [record["timestep"] for record in records]
    rewards = [record["reward"] for record in records]
    scores = [record["score"] for record in records]

    output = Path(output_path) if output_path is not None else utils.project_root() / "exports" / "training_plot.png"
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(timesteps, rewards, color="#2b6eb7")
    axes[0].set_ylabel("Episode Reward")
    axes[0].set_title("adv.dino Training Reward")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(timesteps, scores, color="#2f7d32")
    axes[1].set_xlabel("Timesteps")
    axes[1].set_ylabel("Score")
    axes[1].set_title("adv.dino Episode Score")
    axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot training rewards and scores for adv.dino.")
    parser.add_argument("--model-name", type=str, default=None, help="Model name prefix used in the logs directory.")
    parser.add_argument("--output", type=str, default=None, help="Output image path.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    output_path = plot_training_results(model_name=args.model_name, output_path=args.output)
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
