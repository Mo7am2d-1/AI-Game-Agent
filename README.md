# AI Game Agent — Reinforcement Learning

A complete 2D Grid Survival game where an AI agent learns with Deep Q-Learning (DQN).

## Features
- PyGame environment
- Player, enemy, walls, goal
- DQN agent with replay memory and target network
- Training with epsilon-greedy exploration
- Model save/load
- Training curves
- Watch trained AI
- Human vs AI mode

## Install
```bash
pip install -r requirements.txt
```

## Run
Train:
```bash
python main.py --mode train --episodes 1500
```

Watch AI:
```bash
python main.py --mode watch
```

Play against AI:
```bash
python main.py --mode human
```

## Results
The included model was trained for 1500 episodes. In the training curve, the 20-episode average reward rises from about -55 at the start to roughly +20 to +30 later on. It is still noisy, with occasional bad episodes, so the agent is improved but not perfect.

![DQN training curve](models/training_curve.png)

This is a learning project on a small 10x10 grid.

## Controls
Arrow keys or WASD to move the human player.
R = restart.
ESC = quit.
