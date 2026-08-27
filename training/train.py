import os
import numpy as np
import matplotlib.pyplot as plt
from config import STATE_SIZE, ACTION_SIZE, MODEL_PATH, REWARD_PLOT
from game.environment import GridGame
from agents.dqn_agent import DQNAgent

def train(episodes=800):
    os.makedirs("models", exist_ok=True)

    env = GridGame(seed=42)
    agent = DQNAgent(STATE_SIZE, ACTION_SIZE)

    rewards = []
    wins = []

    for episode in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0.0
        loss_values = []
        result = "timeout"

        for _ in range(150):
            action = agent.act(state, training=True)
            next_state, reward, done, info = env.step(action)

            agent.remember(state, action, reward, next_state, done)
            loss = agent.learn()

            if loss is not None:
                loss_values.append(loss)

            state = next_state
            total_reward += reward

            if done:
                result = info.get("result", "unknown")
                break

        if episode % agent.target_update == 0:
            agent.update_target()

        agent.decay_epsilon()
        rewards.append(total_reward)
        wins.append(1 if result == "win" else 0)

        if episode % 20 == 0:
            avg_reward = np.mean(rewards[-20:])
            win_rate = np.mean(wins[-20:]) * 100
            avg_loss = np.mean(loss_values) if loss_values else 0
            print(
                f"Episode {episode:4d}/{episodes} | "
                f"Reward {avg_reward:7.2f} | "
                f"Win Rate {win_rate:5.1f}% | "
                f"Loss {avg_loss:.4f} | "
                f"Epsilon {agent.epsilon:.3f}"
            )

    agent.update_target()
    agent.save(MODEL_PATH)

    plt.figure(figsize=(10, 5))
    plt.plot(rewards, alpha=0.35, label="Episode Reward")
    if len(rewards) >= 20:
        moving = np.convolve(rewards, np.ones(20)/20, mode="valid")
        plt.plot(range(19, len(rewards)), moving, label="20-Episode Average")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("DQN Training Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REWARD_PLOT, dpi=150)
    plt.close()

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Training curve saved to: {REWARD_PLOT}")
