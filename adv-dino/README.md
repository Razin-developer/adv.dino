# adv.dino V1

`adv.dino` is a manual Pygame remake of the Chrome Dino runner with a cleaner Python codebase and a foundation that is easier to extend later.

This version only covers the normal hand-played game. It does not include reinforcement learning, Gymnasium, training code, model saving, dashboards, or web export.

## Install

1. Use Python 3.10 or newer.
2. Install the dependency:

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Controls

- `SPACE` or `UP`: Start and jump
- `DOWN`: Duck or drop faster while airborne
- `D`: Toggle debug mode
- `R`: Restart after game over
- `ESC`: Quit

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
|-- assets/
|   `-- README.md
|-- main.py
|-- requirements.txt
`-- README.md
```

## What V1 Includes

- Chrome-inspired 600x150 gameplay simulation rendered into a larger 900x350 window
- Fixed-step game loop for more stable physics and easier future RL integration
- Chrome-style jump arc, early jump release, and fast fall on duck
- Gradually increasing speed based on the original runner pacing
- Score based on Chrome-style distance accumulation
- One active obstacle at a time, with gradual difficulty scaling
- Small cactus, big cactus, low bird, and high bird obstacle types
- Fine-grained collision boxes and a `D` debug overlay
- Session best score plus restart flow after game over
- No external image assets required yet

## Design Notes

- The engine simulates in a virtual Chrome-sized world and scales that view to the desktop window.
- Collision uses multiple hitboxes instead of broad rectangles, which makes jumps and ducks feel more fair.
- Rendering still uses simple shapes, but the physics and pacing are much closer to the real Chrome Dino runner.

## What V2 Will Add

- RL environment hooks around the simulation
- Gymnasium-friendly state and action wrappers
- Optional sprites, sounds, and visual polish
- Better instrumentation for training and evaluation

## Explicitly Not In V1

- Gymnasium
- Stable-Baselines3
- DQN or any training loop
- Model saving or loading
- Dashboards
- Browser or web export
