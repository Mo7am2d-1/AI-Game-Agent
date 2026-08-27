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
python main.py --mode train --episodes 800
```

Watch AI:
```bash
python main.py --mode watch
```

Play against AI:
```bash
python main.py --mode human
```

## Controls
Arrow keys or WASD to move the human player.
R = restart.
ESC = quit.
