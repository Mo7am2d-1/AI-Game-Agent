import pygame
from config import GRID_SIZE, CELL_SIZE, WINDOW_SIZE, GOAL_POS

class Renderer:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
        pygame.display.set_caption("AI Game Agent - DQN")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 24)

    def draw(self, env, title="AI Game Agent"):
        self.screen.fill((25, 25, 30))

        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                rect = pygame.Rect(x*CELL_SIZE, y*CELL_SIZE, CELL_SIZE, CELL_SIZE)
                pygame.draw.rect(self.screen, (55,55,65), rect, 1)

        for x, y in env.walls:
            rect = pygame.Rect(x*CELL_SIZE+2, y*CELL_SIZE+2, CELL_SIZE-4, CELL_SIZE-4)
            pygame.draw.rect(self.screen, (90,90,100), rect)

        gx, gy = GOAL_POS
        rect = pygame.Rect(gx*CELL_SIZE+8, gy*CELL_SIZE+8, CELL_SIZE-16, CELL_SIZE-16)
        pygame.draw.rect(self.screen, (60, 190, 90), rect)

        ex, ey = env.enemy
        pygame.draw.circle(
            self.screen, (220, 70, 70),
            (ex*CELL_SIZE + CELL_SIZE//2, ey*CELL_SIZE + CELL_SIZE//2),
            CELL_SIZE//3
        )

        px, py = env.player
        pygame.draw.circle(
            self.screen, (70, 140, 240),
            (px*CELL_SIZE + CELL_SIZE//2, py*CELL_SIZE + CELL_SIZE//2),
            CELL_SIZE//3
        )

        text = self.font.render(f"{title} | Steps: {env.steps}", True, (240,240,240))
        self.screen.blit(text, (8, 8))
        pygame.display.flip()

    def tick(self, fps=12):
        self.clock.tick(fps)

    def close(self):
        pygame.quit()
