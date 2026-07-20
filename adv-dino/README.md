# adv.dino

`adv.dino` is a Chrome Dino-inspired Python project that now supports both manual play and reinforcement learning.

The project started as a clean Pygame runner in V1 and has been upgraded through V2 to V6 so the same game simulation can now be used by a human player, a Gymnasium environment, Stable-Baselines3 training, visual AI playback, evaluation scripts, and saved stats.

## What V1 Includes

- Manual human-playable Dino runner in Pygame
- Jump and duck controls
- Cactus and bird obstacles
- Score, best score, game over, restart, and debug mode

## What V2-V6 Add

- Headless game stepping for faster RL training
- Action-based simulation API with:
  - `0 = do nothing`
  - `1 = jump`
  - `2 = duck`
- Gymnasium numeric-state environment
- Stable-Baselines3 DQN training
- Visual AI playback in the Pygame window
- Evaluation script for trained models
- Leaderboard and training stats saved to JSON
- Exported model copies and training plots

## Installation

Use Python 3.10+ and install the project dependencies:

```bash
pip install -r requirements.txt
```

## How To Play Manually

```bash
python play_human.py
```

`main.py` also still launches the manual game:

```bash
python main.py
```

Controls:

- `SPACE` or `UP`: start and jump
- `DOWN`: duck
- `D`: toggle debug mode
- `R`: restart after game over
- `ESC`: quit

## How To Train AI

```bash
python train.py --timesteps 200000 --model-name dino_dqn
```

Optional training flags:

- `--timesteps`: total training steps
- `--model-name`: saved model name in `models/`
- `--render`: watch training live
- `--speed`: render speed multiplier when using `--render`
- `--gpu`: require CUDA GPU training
- `--hours`: stop training cleanly after a wall-clock limit

Example 1-hour GPU run:

```bash
python train.py --timesteps 2000000 --model-name dino_dqn --gpu --hours 1
```

Default training output:

- model: `models/dino_dqn.zip`
- logs: `logs/`
- exported copy: `exports/`
- training stats: `data/training_stats.json`

## How To Watch AI

```bash
python play_ai.py --model models/dino_dqn.zip
```

The AI playback window shows:

- score
- best score
- current action
- model name
- FPS

After each death, playback restarts automatically and writes the run to the leaderboard.

## How To Evaluate AI

```bash
python evaluate.py --model models/dino_dqn.zip --episodes 20
```

This prints:

- average score
- best score
- worst score

It also saves a JSON summary to `exports/`.

## Reward System

The Gymnasium environment uses a numeric reward signal designed to encourage survival and cleaner actions:

- `+0.1` for each frame the agent stays alive
- `+10.0` when an obstacle is successfully passed
- `-100.0` on collision/death
- `-0.2` for jumping when the next obstacle is too far away or missing
- `-0.2` for ducking when a low bird is not close enough to matter

## Observation / State

The agent uses a numeric observation vector instead of pixels:

```python
[
    distance_to_next_obstacle,
    next_obstacle_width,
    next_obstacle_height,
    next_obstacle_y,
    next_obstacle_type,
    game_speed,
    dino_y,
    dino_velocity_y,
    is_jumping,
    is_ducking,
]
```

Most values are normalized to stable ranges for learning. The obstacle type is encoded numerically:

- `0 = none`
- `1 = small_cactus`
- `2 = big_cactus`
- `3 = low_bird`
- `4 = high_bird`

## Plotting Results

If episode logs are available, you can generate reward and score plots with:

```bash
python -m training.plot_results --model-name dino_dqn
```

The plot is saved to `exports/training_plot.png` by default.

## Project Structure

```txt
adv-dino/
|-- game/
|   |-- __init__.py
|   |-- constants.py
|   |-- dino.py
|   |-- obstacle.py
|   |-- ground.py
|   |-- game.py
|   `-- utils.py
|-- env/
|   |-- __init__.py
|   `-- dino_env.py
|-- training/
|   |-- __init__.py
|   |-- train_dqn.py
|   |-- evaluate.py
|   |-- callbacks.py
|   `-- plot_results.py
|-- models/
|   `-- .gitkeep
|-- logs/
|   `-- .gitkeep
|-- exports/
|   `-- .gitkeep
|-- data/
|   |-- leaderboard.json
|   `-- training_stats.json
|-- main.py
|-- play_human.py
|-- play_ai.py
|-- train.py
|-- evaluate.py
|-- requirements.txt
`-- README.md
```

## Core Commands

```bash
pip install -r requirements.txt
python play_human.py
python train.py --timesteps 200000
python play_ai.py --model models/dino_dqn.zip
python evaluate.py --model models/dino_dqn.zip --episodes 20
```

## Future Upgrade Ideas

- Pixel-based observations and CNN policies
- PPO or Double DQN comparisons
- Curriculum difficulty schedules
- Better visualization of training progress
- Sound, sprites, and UI polish
- More analytics around action quality and obstacle handling
