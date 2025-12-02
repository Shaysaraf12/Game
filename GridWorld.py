import random
import pygame

class GridWorld:
    def __init__(self, size=10, checkpoints=None, slippery_cells=None, enemy=None, walls=None):
        self.size = size
        self.agent_start = (0, 0)
        self.goal = (size - 1, size - 1)
        self.max_steps = 500
        self.CELL_SIZE = 60

        self.checkpoints = checkpoints if checkpoints is not None else [(3, 3), (6, 6), (8, 2)]
        self.slippery_cells = slippery_cells if slippery_cells is not None else [(1, 1), (2, 2), (3, 4)]
        self.reward_cells = [(2, 5), (4, 1)]    # פרסים חיוביים
        self.penalty_cells = [(1, 4), (5, 2)]   # עונשים שליליים
        self.walls = walls if walls is not None else [(3, 1), (4, 1), (5, 1), (5, 0)]

        self.enemy = enemy
        self.enemy_pos = self.enemy.pos if self.enemy else None

        # Load images
        self.reward_img = pygame.transform.scale(pygame.image.load("reward.jpg"), (self.CELL_SIZE, self.CELL_SIZE))
        self.negative_reward_img = pygame.transform.scale(pygame.image.load("negativReword.jpg"), (self.CELL_SIZE, self.CELL_SIZE))
        self.slippery_img = pygame.transform.scale(pygame.image.load("slippery.jpg"), (self.CELL_SIZE, self.CELL_SIZE))
        self.robot_img = pygame.transform.scale(pygame.image.load("robot.jpg"), (self.CELL_SIZE, self.CELL_SIZE))
        self.goal_img = pygame.transform.scale(pygame.image.load("goal.jpg"), (self.CELL_SIZE, self.CELL_SIZE))

        self.menu_title = "Q-Learning Room"
        self.MENU_BG = (50, 50, 50)
        self.MENU_TEXT = (200, 200, 200)
        self.episode_count = 0
        self.score = 0
        self.steps_in_episode = 0

        self.reset()

    def reset(self):
        self.agent_pos = self.agent_start
        self.visited_checkpoints = set()
        self.steps = 0
        if self.enemy:
            self.enemy_pos = self.enemy.pos
        else:
            self.enemy_pos = None
        return self.get_state()

    def is_terminal(self):
        return self.agent_pos == self.goal and len(self.visited_checkpoints) == len(self.checkpoints)

    def is_checkpoint(self, pos):
        return pos in self.checkpoints

    def is_slippery(self, pos):
        return pos in self.slippery_cells

    def is_wall(self, pos):
        return pos in self.walls

    def move_enemy(self):
        if not self.enemy:
            return
        if self.enemy.movement_type == "fixed":
            self.enemy.pos = self.enemy._fixed_move()
        elif self.enemy.movement_type == "random":
            self.enemy.pos = self.enemy._random_move(self.size)
        self.enemy_pos = self.enemy.pos

    def move_agent(self, direction):
        x, y = self.agent_pos

        if self.is_slippery((x, y)):
            direction = random.choice(["up", "down", "left", "right"])

        new_x, new_y = x, y
        if direction == "up" and x > 0:
            new_x -= 1
        elif direction == "down" and x < self.size - 1:
            new_x += 1
        elif direction == "left" and y > 0:
            new_y -= 1
        elif direction == "right" and y < self.size - 1:
            new_y += 1

        if not self.is_wall((new_x, new_y)):
            self.agent_pos = (new_x, new_y)

    def step(self, action):
        self.steps += 1
        done = False
        reward = 0

        self.move_agent(action)
        self.move_enemy()

        pos = self.agent_pos

        # התנגשות עם אויב
        if self.enemy and pos == self.enemy_pos:
            reward = -300
            done = True

        # תאי חיזוק חיובי
        elif pos in self.reward_cells:
            reward = 10

        # תאי חיזוק שלילי
        elif pos in self.penalty_cells:
            reward = -10

        # צ'קפוינט שלא ביקרו בו עדיין
        elif self.is_checkpoint(pos) and pos not in self.visited_checkpoints:
            self.visited_checkpoints.add(pos)
            reward = 20

        # סיום מוצלח
        if self.is_terminal():
            reward = 100
            done = True

        if self.steps >= self.max_steps:
            done = True

        return self.get_state(), reward, done

    def get_state(self):
        return (self.agent_pos, self.enemy_pos, tuple(sorted(self.visited_checkpoints)))

    def draw(self, screen):
        # Draw grid
        for x in range(self.size):
            for y in range(self.size):
                rect = pygame.Rect(y * self.CELL_SIZE, x * self.CELL_SIZE, self.CELL_SIZE, self.CELL_SIZE)
                pygame.draw.rect(screen, (200, 200, 200), rect, 1)

        # Draw reward cells
        for cell in self.reward_cells:
            screen.blit(self.reward_img, (cell[1] * self.CELL_SIZE, cell[0] * self.CELL_SIZE))

        # Draw penalty cells
        for cell in self.penalty_cells:
            screen.blit(self.negative_reward_img, (cell[1] * self.CELL_SIZE, cell[0] * self.CELL_SIZE))

        # Draw checkpoints
        for cp in self.checkpoints:
            if cp not in self.visited_checkpoints:
                screen.blit(self.reward_img, (cp[1] * self.CELL_SIZE, cp[0] * self.CELL_SIZE))

        # Draw slippery cells
        for sp in self.slippery_cells:
            screen.blit(self.slippery_img, (sp[1] * self.CELL_SIZE, sp[0] * self.CELL_SIZE))

        # Draw enemy
        if self.enemy_pos:
            screen.blit(self.negative_reward_img, (self.enemy_pos[1] * self.CELL_SIZE, self.enemy_pos[0] * self.CELL_SIZE))

        # Draw agent
        screen.blit(self.robot_img, (self.agent_pos[1] * self.CELL_SIZE, self.agent_pos[0] * self.CELL_SIZE))

        # Draw goal
        screen.blit(self.goal_img, (self.goal[1] * self.CELL_SIZE, self.goal[0] * self.CELL_SIZE))

        self.draw_menu(screen)

    def draw_menu(self, screen):
        menu_rect = pygame.Rect(self.size * self.CELL_SIZE, 0, 300, self.size * self.CELL_SIZE)
        pygame.draw.rect(screen, self.MENU_BG, menu_rect)
        
        # Draw menu title
        font_title = pygame.font.SysFont('Arial', 24, bold=True)
        title = font_title.render(self.menu_title, True, self.MENU_TEXT)
        screen.blit(title, (self.size * self.CELL_SIZE + 20, 20))
        
        # Draw episode number
        episode_text = font_title.render(f"Episode: {self.episode_count}", True, self.MENU_TEXT)
        screen.blit(episode_text, (self.size * self.CELL_SIZE + 20, 50))
        
        # Draw score and steps
        font_main = pygame.font.SysFont('Arial', 20)
        score_text = font_main.render(f"Score: {int(self.score)}", True, self.MENU_TEXT)
        steps_text = font_main.render(f"Steps: {self.steps_in_episode}", True, self.MENU_TEXT)
        screen.blit(score_text, (self.size * self.CELL_SIZE + 20, 85))
        screen.blit(steps_text, (self.size * self.CELL_SIZE + 20, 115))

        # Draw instructions
        instructions = [
            "Press SPACE to reset",
            "Collect rewards (+10)",
            "Avoid negative rewards (-10)",
            "Reach goal with score ≥ 100",
            "Max 100 steps per episode"
        ]
        font_small = pygame.font.SysFont('Arial', 16)
        for i, text in enumerate(instructions):
            instruction = font_small.render(text, True, self.MENU_TEXT)
            screen.blit(instruction, (self.size * self.CELL_SIZE + 20, 220 + i * 22))

        if self.goal_reached:
            button_rect = pygame.Rect(self.size * self.CELL_SIZE + 20, self.size * self.CELL_SIZE - 60, 260, 40)
            pygame.draw.rect(screen, (0, 255, 0), button_rect)
            next_text = font_main.render("Next Room", True, (0, 0, 0))
            screen.blit(next_text, (self.size * self.CELL_SIZE + 100, self.size * self.CELL_SIZE - 50))
