import argparse
import os
import pygame
from config import STATE_SIZE, ACTION_SIZE, MODEL_PATH
from game.environment import GridGame
from game.render import Renderer
from agents.dqn_agent import DQNAgent
from training.train import train

def watch():
    if not os.path.exists(MODEL_PATH):
        print("No trained model found. Run: python main.py --mode train")
        return

    env = GridGame(seed=7)
    agent = DQNAgent(STATE_SIZE, ACTION_SIZE)
    agent.load(MODEL_PATH)

    renderer = Renderer()
    state = env.reset()
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                state = env.reset()

        if not env.done:
            action = agent.act(state, training=False)
            state, _, _, _ = env.step(action)
        else:
            pygame.time.wait(800)
            state = env.reset()

        renderer.draw(env, "AI Watching")
        renderer.tick(10)

    renderer.close()

def human():
    env = GridGame(seed=11)
    renderer = Renderer()
    state = env.reset()
    running = True

    while running:
        action = None
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    state = env.reset()
                elif event.key in (pygame.K_UP, pygame.K_w):
                    action = 0
                elif event.key in (pygame.K_DOWN, pygame.K_s):
                    action = 1
                elif event.key in (pygame.K_LEFT, pygame.K_a):
                    action = 2
                elif event.key in (pygame.K_RIGHT, pygame.K_d):
                    action = 3

        if action is not None and not env.done:
            state, _, _, _ = env.step(action)

        renderer.draw(env, "Human Player")
        renderer.tick(30)

    renderer.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "watch", "human"], default="train")
    parser.add_argument("--episodes", type=int, default=800)
    args = parser.parse_args()

    if args.mode == "train":
        train(args.episodes)
    elif args.mode == "watch":
        watch()
    else:
        human()

if __name__ == "__main__":
    main()

# python E:\Ai\AI-Game-Agent\main.py --mode watch