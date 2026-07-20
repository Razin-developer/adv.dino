"""Train a DQN agent on the Dino Gymnasium environment."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
import torch

from env import DinoEnv
from game import utils
from .callbacks import DinoTrainingCallback, MaxSecondsCallback


def train_dqn(
    *,
    timesteps: int = 200_000,
    model_name: str = "dino_dqn",
    render: bool = False,
    speed: float = 1.0,
    use_gpu: bool = False,
    hours: float | None = None,
) -> Path:
    project_root = utils.project_root()
    models_dir = project_root / "models"
    logs_dir = project_root / "logs"
    exports_dir = project_root / "exports"
    data_dir = project_root / "data"

    for directory in (models_dir, logs_dir, exports_dir, data_dir):
        directory.mkdir(parents=True, exist_ok=True)

    device = resolve_device(use_gpu)
    env = Monitor(
        DinoEnv(render_mode="human" if render else None, speed=speed, max_episode_steps=5_000),
        filename=str(logs_dir / f"{model_name}_train.monitor.csv"),
    )
    eval_env = Monitor(
        DinoEnv(render_mode=None, speed=1.0, max_episode_steps=2_000),
        filename=str(logs_dir / f"{model_name}_eval.monitor.csv"),
    )

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=5e-4,
        buffer_size=50_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=0.99,
        train_freq=4,
        target_update_interval=1_000,
        exploration_fraction=0.25,
        exploration_final_eps=0.05,
        tensorboard_log=str(logs_dir / "tensorboard"),
        device=device,
        verbose=1,
    )

    stats_callback = DinoTrainingCallback(logs_dir / f"{model_name}_episodes.jsonl", model_name=model_name)
    callback_list = [stats_callback]
    checkpoint_callback = CheckpointCallback(
        save_freq=10_000,
        save_path=str(logs_dir / "checkpoints"),
        name_prefix=model_name,
    )
    callback_list.append(checkpoint_callback)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(logs_dir / "best_model"),
        log_path=str(logs_dir / "eval"),
        eval_freq=max(5_000, timesteps // 20),
        n_eval_episodes=2,
        deterministic=True,
        render=False,
        verbose=1,
    )
    callback_list.append(eval_callback)

    if hours is not None:
        callback_list.append(MaxSecondsCallback(max_seconds=hours * 3600.0, verbose=1))

    model.learn(
        total_timesteps=int(timesteps),
        callback=CallbackList(callback_list),
        tb_log_name=model_name,
    )

    model_path = models_dir / f"{model_name}.zip"
    model.save(str(model_path))

    export_path = exports_dir / f"{model_name}_{utils.timestamp_now().replace(':', '-')}.zip"
    shutil.copy2(model_path, export_path)

    training_summary = stats_callback.build_summary(requested_timesteps=timesteps, model_path=str(model_path))
    training_summary["export_path"] = str(export_path)
    training_summary["device"] = device
    utils.append_training_stats(data_dir / "training_stats.json", training_summary)

    env.close()
    eval_env.close()
    return model_path


def resolve_device(use_gpu: bool) -> str:
    if not use_gpu:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"

    raise RuntimeError(
        "The --gpu flag was provided, but CUDA is not available in the current PyTorch installation. "
        "Install a CUDA-enabled PyTorch build and confirm torch.cuda.is_available() returns True."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a DQN agent for adv.dino.")
    parser.add_argument("--timesteps", type=int, default=200_000, help="Number of training timesteps.")
    parser.add_argument("--model-name", type=str, default="dino_dqn", help="Output model name without extension.")
    parser.add_argument("--render", action="store_true", help="Render the game while training.")
    parser.add_argument("--speed", type=float, default=1.0, help="Render speed multiplier when --render is used.")
    parser.add_argument("--gpu", action="store_true", help="Train on CUDA GPU instead of CPU.")
    parser.add_argument("--hours", type=float, default=None, help="Optional wall-clock training limit in hours.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    model_path = train_dqn(
        timesteps=args.timesteps,
        model_name=args.model_name,
        render=args.render,
        speed=args.speed,
        use_gpu=args.gpu,
        hours=args.hours,
    )
    print(f"Saved trained model to {model_path}")


if __name__ == "__main__":
    main()
