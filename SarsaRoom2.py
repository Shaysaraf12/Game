import pygame
import numpy as np
import random
import sys
import os

# Constants for menu
BUTTON_WIDTH = 260
BUTTON_HEIGHT = 40

class SarsaRoom:
    def __init__(self):
        # Set up grid size and window dimensions
        self.ROWS = 10
        self.COLS = 10
        self.CELL_SIZE = 60
        self.WINDOW_WIDTH = self.COLS * self.CELL_SIZE + 300
        self.WINDOW_HEIGHT = self.ROWS * self.CELL_SIZE
        
        # Initialize Pygame
        pygame.init()
        self.screen = pygame.display.set_mode((self.WINDOW_WIDTH, self.WINDOW_HEIGHT))
        pygame.display.set_caption("SARSA Room")
        
        # Reset window size to ensure consistent menu size
        pygame.display.set_mode((self.WINDOW_WIDTH, self.WINDOW_HEIGHT))
        
        # Colors
        self.WHITE = (255, 255, 255)
        self.BLACK = (0, 0, 0)
        self.GRAY = (200, 200, 200)
        self.BLUE = (100, 150, 255)
        self.DARK_BLUE = (70, 100, 200)
        self.GREEN = (100, 200, 100)
        self.DARK_GREEN = (70, 150, 70)
        self.RED = (255, 100, 100)
        self.DARK_RED = (200, 70, 70)
        self.MENU_BG = (50, 50, 50)
        self.MENU_TEXT = (200, 200, 200)
        
        # Robot position and score
        self.robot_pos = [0, 0]
        self.score = 0
        self.total_rewards = 0
        self.total_negative_rewards = 0
        self.steps_since_change = 0
        self.goal_reached = False
        self.episode_ended = False
        self.steps_in_episode = 0
        self.steps_since_start = 0  # מונה הצעדים מאז תחילת האפיזודה
        
        # Rewards and negative rewards
        self.changing_cells = [[1, 1], [1, 8], [0, 5], [8, 8], [2, 4], [6, 4], [4, 2]]
        self.reward_values = [20, 30, 50, 40, 80, 70, 60]
        self.negative_cells = []  # יתמלא עם מיקום המפלצת
        self.slippery_cells = [[3, 3], [3, 6], [6, 3], [6, 6]]
        
        # Monster parameters
        self.monster_min_row = 5
        self.monster_max_row = 7
        self.monster_min_col = 1
        self.monster_max_col = 3
        self.monster_pos = [self.monster_min_row, self.monster_min_col]
        self.negative_cells = [self.monster_pos]  # התחלתי עם המפלצת במיקום ההתחלתי
        
        # Q-table
        self.q_table = {}
        self.learning_rate = 0.1
        self.discount_factor = 0.99  # עדכון ה-discount factor ל-0.99
        self.epsilon = 0.3
        for i in range(self.ROWS):
            for j in range(self.COLS):
                state = (i, j)
                self.q_table[state] = {0: 0, 1: 0, 2: 0, 3: 0}
        
        # Goal and rewards
        self.goal_pos = [self.ROWS//2, self.COLS//2]
        self.goal_score = 100
        self.negative_reward = -1000
        self.bonus_reward = 10
        self.goal_reward = 1000
        self.slippery_probability = 0.8
        self.episode_count = 0
        self.visited_positions = []
        self.max_visited_history = 5
        
        # Load images
        try:
            self.reward_img = pygame.transform.scale(pygame.image.load("reward.jpg"), (self.CELL_SIZE, self.CELL_SIZE))
            self.negative_reward_img = pygame.transform.scale(pygame.image.load("negativReword.jpg"), (self.CELL_SIZE, self.CELL_SIZE))
            self.slippery_img = pygame.transform.scale(pygame.image.load("slippery.jpg"), (self.CELL_SIZE, self.CELL_SIZE))
            self.robot_img = pygame.transform.scale(pygame.image.load("robot.jpg"), (self.CELL_SIZE, self.CELL_SIZE))
            self.goal_img = pygame.transform.scale(pygame.image.load("goal.jpg"), (self.CELL_SIZE, self.CELL_SIZE))
        except Exception as e:
            print(f"Image loading error: {e}")
            import sys; sys.exit(1)
        
        # Animation colors
        self.CONGRATS_COLORS = [
            (255, 0, 0),    # Red
            (0, 255, 0),    # Green
            (0, 0, 255),    # Blue
            (255, 255, 0),  # Yellow
            (255, 0, 255),  # Magenta
            (0, 255, 255)   # Cyan
        ]
        self.color_index = 0
        self.last_color_change = 0
        self.COLOR_CHANGE_DELAY = 500  # Change color every 500ms

        # Load fonts
        try:
            self.congrats_font_large = pygame.font.SysFont("Comic Sans MS", 60, bold=True)
            self.congrats_font_medium = pygame.font.SysFont("Comic Sans MS", 40, bold=True)
        except:
            # Fallback to default font if Comic Sans MS is not available
            self.congrats_font_large = pygame.font.Font(None, 60)
            self.congrats_font_medium = pygame.font.Font(None, 40)

        # Game state
        self.max_steps_per_episode = 1000  # Maximum steps per episode
        self.steps_since_change = 0

        # Initialize the game
        self.update_changing_cells()

        self.slippery_count = 0
        self.rewards = 0
        self.negative_rewards = 0
        self.total_reward = 0

        # בתוך __init__ (אחרי self.MENU_TEXT = (200, 200, 200)):
        self.menu_title = "SARSA Room"
        self.menu_start_x = self.COLS * self.CELL_SIZE

        self.training_active = False
        self.auto_play_active = False
        self.game_mode = "menu"  # "menu", "train", "play"
        self.train_episodes = 1000
        self.episode_rewards = []
        self.last_10_avg = 0
        self.best_avg_score = float('-inf')
        self.episodes_since_improvement = 0
        self.min_epsilon = 0.01
        self.epsilon_decay = 0.995
        self.epsilon_reduction = 0.5
        self.train_button_y = 160
        self.play_button_y = self.train_button_y + BUTTON_HEIGHT + 20
        self.next_room_button_y = self.play_button_y + BUTTON_HEIGHT + 20
        self.train_button_x = self.COLS * self.CELL_SIZE + 20
        self.play_button_x = self.train_button_x
        self.next_room_button_x = self.train_button_x
        self.train_button_width = BUTTON_WIDTH
        self.train_button_height = BUTTON_HEIGHT
        self.font = pygame.font.SysFont('Arial', 20, bold=True)
        self.auto_play_delay = 500  # ms (slower for play mode)
        self.last_auto_play_time = 0
        self.game_over = False
        self.learning_rate_input = ""
        self.learning_rate_box_active = False
        self.learning_rate_cursor_visible = True
        self.learning_rate_last_blink = pygame.time.get_ticks()
        self.learning_rate_box_rect = None

    def get_random_direction(self, current_direction):
        directions = ["UP", "DOWN", "LEFT", "RIGHT"]
        directions.remove(current_direction)
        return random.choice(directions)

    def get_reward(self):
        """Get reward for current state"""
        row, col = self.robot_pos
        
        # Calculate distance to goal
        distance_to_goal = abs(row - self.goal_pos[0]) + abs(col - self.goal_pos[1])
        previous_distance = abs(self.robot_pos[0] - self.goal_pos[0]) + abs(self.robot_pos[1] - self.goal_pos[1])
        
        # אם יש מספיק נקודות, נגדיל את התגמול על התקרבות ל-GOAL
        if self.score >= self.goal_score:
            if distance_to_goal < previous_distance:
                reward = 5 * (self.discount_factor ** self.steps_since_start)  # תגמול גדול על התקרבות ל-GOAL
            elif distance_to_goal > previous_distance:
                reward = -5 * (self.discount_factor ** self.steps_since_start)  # עונש גדול על התרחקות מ-GOAL
            else:
                reward = -1 * (self.discount_factor ** self.steps_since_start)  # עונש קטן על צעד רגיל
        else:
            # התנהגות רגילה כשאין מספיק נקודות
            if distance_to_goal < previous_distance:
                reward = 1 * (self.discount_factor ** self.steps_since_start)
            elif distance_to_goal > previous_distance:
                reward = -1 * (self.discount_factor ** self.steps_since_start)
            else:
                reward = -0.1 * (self.discount_factor ** self.steps_since_start)
            
        # Check if at goal
        if row == self.goal_pos[0] and col == self.goal_pos[1]:
            if self.score >= self.goal_score:
                self.total_rewards += self.goal_reward * (self.discount_factor ** self.steps_since_start)
                return self.goal_reward * (self.discount_factor ** self.steps_since_start)  # תגמול גדול על הגעה ל-GOAL
            return -0.1 * (self.discount_factor ** self.steps_since_start)  # עונש קטן אם מנסה להגיע ל-GOAL בלי מספיק נקודות
            
        # Check for reward cells
        if [row, col] in self.changing_cells:
            cell_index = self.changing_cells.index([row, col])
            reward_value = self.reward_values[cell_index] * (self.discount_factor ** self.steps_since_start)
            self.total_rewards += reward_value
            print(f"נגע ב-REWARD! קיבל {reward_value} נקודות")
            return reward_value
            
        # Check for negative cells
        if [row, col] in self.negative_cells:
            # If the negative cell is the monster's position, give -300, else keep the regular negative reward
            if [row, col] == self.monster_pos:
                negative_value = -300 * (self.discount_factor ** self.steps_since_start)
            else:
                negative_value = -10 * (self.discount_factor ** self.steps_since_start)
            self.total_negative_rewards += abs(negative_value)
            print(f"נגע ב-NEGATIVE REWARD! קיבל {negative_value} נקודות")
            return negative_value
            
        return reward

    def update_changing_cells(self):
        # Only update negative reward cells (NEGATIVE REWORDS)
        self.negative_cells = []
        num_negative = random.randint(2, 4)
        for _ in range(num_negative):
            row = random.randint(0, self.ROWS-1)
            col = random.randint(0, self.COLS-1)
            cell = [row, col]
            if cell not in self.changing_cells and cell not in self.negative_cells and cell not in self.slippery_cells and cell != [0,0] and cell != [self.ROWS-1, self.COLS-1]:
                self.negative_cells.append(cell)

    def move_monster(self):
        """הזזת המפלצת בתחום המוגדר"""
        # בחירת כיוון תנועה רנדומלי
        direction = random.choice([0, 1, 2, 3])  # 0: Up, 1: Right, 2: Down, 3: Left
        
        # חישוב מיקום חדש
        new_row = self.monster_pos[0]
        new_col = self.monster_pos[1]
        
        if direction == 0:  # Up
            new_row = max(self.monster_min_row, new_row - 1)
        elif direction == 1:  # Right
            new_col = min(self.monster_max_col, new_col + 1)
        elif direction == 2:  # Down
            new_row = min(self.monster_max_row, new_row + 1)
        elif direction == 3:  # Left
            new_col = max(self.monster_min_col, new_col - 1)
        
        # וידוא שהמיקום החדש לא חופף לתאי תגמול או תאי החלקלקות
        if [new_row, new_col] not in self.changing_cells and [new_row, new_col] not in self.slippery_cells:
            self.monster_pos = [new_row, new_col]
            self.negative_cells = [self.monster_pos]  # עדכון רשימת התאים השליליים

    def move_robot(self, action):
        """Move robot based on action"""
        if self.episode_ended or self.goal_reached or self.game_over:
            return False
        
        # Check if current position is slippery
        if self.robot_pos in self.slippery_cells:
            if random.random() > self.slippery_probability:  # 20% chance to slip
                # Choose a random direction different from the intended one
                possible_actions = [0, 1, 2, 3]
                possible_actions.remove(action)
                action = random.choice(possible_actions)
        
        # Calculate new position
        new_pos = self.robot_pos.copy()
        if action == 0:  # Up
            new_pos[0] = max(0, new_pos[0] - 1)
        elif action == 1:  # Right
            new_pos[1] = min(self.COLS - 1, new_pos[1] + 1)
        elif action == 2:  # Down
            new_pos[0] = min(self.ROWS - 1, new_pos[0] + 1)
        elif action == 3:  # Left
            new_pos[1] = max(0, new_pos[1] - 1)
        
        # Check if trying to reach goal without enough points
        if new_pos == self.goal_pos:
            if self.score < self.goal_score:
                # במקום לחזור למשבצת הקודמת, נבחר פעולה אחרת
                possible_actions = [0, 1, 2, 3]
                possible_actions.remove(action)
                action = random.choice(possible_actions)
                # Recalculate new position
                new_pos = self.robot_pos.copy()
                if action == 0:  # Up
                    new_pos[0] = max(0, new_pos[0] - 1)
                elif action == 1:  # Right
                    new_pos[1] = min(self.COLS - 1, new_pos[1] + 1)
                elif action == 2:  # Down
                    new_pos[0] = min(self.ROWS - 1, new_pos[0] + 1)
                elif action == 3:  # Left
                    new_pos[1] = max(0, new_pos[1] - 1)
        
        # Check if we're in a loop
        if new_pos in self.visited_positions:
            # Try a different action
            possible_actions = [0, 1, 2, 3]
            possible_actions.remove(action)
            action = random.choice(possible_actions)
            # Recalculate new position
            new_pos = self.robot_pos.copy()
            if action == 0:  # Up
                new_pos[0] = max(0, new_pos[0] - 1)
            elif action == 1:  # Right
                new_pos[1] = min(self.COLS - 1, new_pos[1] + 1)
            elif action == 2:  # Down
                new_pos[0] = min(self.ROWS - 1, new_pos[0] + 1)
            elif action == 3:  # Left
                new_pos[1] = max(0, new_pos[1] - 1)
        
        # Update visited positions
        self.visited_positions.append(new_pos.copy())
        if len(self.visited_positions) > self.max_visited_history:
            self.visited_positions.pop(0)
        
        # Update position
        self.robot_pos = new_pos
        self.steps_in_episode += 1
        self.steps_since_start += 1  # עדכון מונה הצעדים
        
        # Move monster
        self.move_monster()
        
        # Get reward for new position
        reward = self.get_reward()
        self.score = self.total_rewards - self.total_negative_rewards  # עדכון ה-SCORE
        
        # Check if goal is reached
        if self.robot_pos == self.goal_pos and self.score >= self.goal_score:
            self.goal_reached = True
            self.episode_ended = True
            return False
        
        # Check if max steps reached
        if self.steps_in_episode >= 100:
            self.episode_ended = True
            self.game_over = True
            # Give a penalty of -300 for not reaching the terminal state in time
            self.total_negative_rewards += 300
            return False
        
        return True

    def reset_game(self):
        self.robot_pos = [0, 0]
        self.score = 0
        self.total_rewards = 0
        self.total_negative_rewards = 0
        self.steps_since_change = 0
        self.goal_reached = False
        self.episode_ended = False
        self.steps_in_episode = 0
        self.steps_since_start = 0  # איפוס מונה הצעדים
        self.visited_positions = []  # Reset visited positions
        self.update_changing_cells()
        self.game_over = False

    def draw_button(self, screen, text, x, y, is_hovered=False):
        # Modern button style like Q_Learning
        if "Train" in text:
            color, hover_color = (0, 100, 200), (0, 70, 140)
        elif "Play" in text:
            color, hover_color = (0, 150, 0), (0, 100, 0)
        elif "Next Room" in text:
            color, hover_color = (255, 140, 0), (200, 100, 0)
        else:
            color, hover_color = (100, 100, 100), (150, 150, 150)
        # Shadow
        shadow_rect = pygame.Rect(x+4, y+4, self.train_button_width, self.train_button_height)
        pygame.draw.rect(screen, (0,0,0,80), shadow_rect, border_radius=16)
        # Button
        button_color = hover_color if is_hovered else color
        pygame.draw.rect(screen, button_color, (x, y, self.train_button_width, self.train_button_height), border_radius=16)
        pygame.draw.rect(screen, (255,255,255), (x, y, self.train_button_width, self.train_button_height), 2, border_radius=16)
        # Text (white, with shadow)
        text_surface = self.font.render(text, True, (255,255,255))
        text_shadow = self.font.render(text, True, (0,0,0))
        text_rect = text_surface.get_rect(center=(x + self.train_button_width//2, y + self.train_button_height//2))
        screen.blit(text_shadow, text_rect.move(2,2))
        screen.blit(text_surface, text_rect)
    
    def is_button_clicked(self, mouse_pos, x, y, width, height):
        """Check if a button was clicked"""
        return (x <= mouse_pos[0] <= x + width and 
                y <= mouse_pos[1] <= y + height)
    
    def draw_menu(self):
        """Draw the menu panel"""
        # Draw menu background
        pygame.draw.rect(self.screen, self.WHITE, (self.COLS * self.CELL_SIZE, 0, self.WINDOW_WIDTH - self.COLS * self.CELL_SIZE, self.WINDOW_HEIGHT))
        pygame.draw.line(self.screen, self.BLACK, (self.COLS * self.CELL_SIZE, 0), (self.COLS * self.CELL_SIZE, self.WINDOW_HEIGHT), 2)
        
        # Draw episode number
        episode_text = self.font.render(f"Episode: {self.episode_count}", True, self.BLACK)
        self.screen.blit(episode_text, (self.COLS * self.CELL_SIZE + 20, 50))
        
        # Draw score and steps
        font_main = pygame.font.SysFont('Arial', 26)
        score_text = font_main.render(f"Score: {int(self.score)}", True, self.BLACK)
        steps_text = font_main.render(f"Steps: {self.steps_in_episode}", True, self.BLACK)
        
        self.screen.blit(score_text, (self.COLS * self.CELL_SIZE + 20, 85))
        self.screen.blit(steps_text, (self.COLS * self.CELL_SIZE + 20, 115))
        
        # Draw buttons
        mouse_pos = pygame.mouse.get_pos()
        train_hover = self.is_button_clicked(mouse_pos, self.train_button_x, self.train_button_y, self.train_button_width, self.train_button_height)
        play_hover = self.is_button_clicked(mouse_pos, self.play_button_x, self.play_button_y, self.train_button_width, self.train_button_height)
        next_room_hover = self.is_button_clicked(mouse_pos, self.next_room_button_x, self.next_room_button_y, self.train_button_width, self.train_button_height)
        train_button_text = "Stop Training" if self.training_active else "Train"
        self.draw_button(self.screen, train_button_text, self.train_button_x, self.train_button_y, is_hovered=train_hover)
        self.draw_button(self.screen, "Play", self.play_button_x, self.play_button_y, is_hovered=play_hover)
        self.draw_button(self.screen, "Next Room", self.next_room_button_x, self.next_room_button_y, is_hovered=next_room_hover)
        # Show training info always below buttons (not just in TRAIN mode)
        font_small = pygame.font.SysFont('Arial', 20)
        base_y = self.next_room_button_y + self.train_button_height + 30
        episode_text = font_small.render(f"Episode: {self.episode_count}/{self.train_episodes}", True, self.BLACK)
        avg_score_text = font_small.render(f"Last 10 Avg: {self.last_10_avg:.1f}", True, self.BLACK)
        best_avg_text = font_small.render(f"Best Avg: {self.best_avg_score:.1f}", True, self.BLACK)
        self.screen.blit(episode_text, (self.COLS * self.CELL_SIZE + 20, base_y))
        self.screen.blit(avg_score_text, (self.COLS * self.CELL_SIZE + 20, base_y + 20))
        self.screen.blit(best_avg_text, (self.COLS * self.CELL_SIZE + 20, base_y + 40))

        # Draw learning rate input box below stats
        font_small = pygame.font.SysFont('Arial', 20)
        lr_label = font_small.render("Learning Rate:", True, self.BLACK)
        lr_x = self.COLS * self.CELL_SIZE + 20
        lr_y = base_y + 80
        self.screen.blit(lr_label, (lr_x, lr_y))
        box_x = lr_x + 140
        box_y = lr_y - 2
        box_width = 80
        box_height = 32
        self.learning_rate_box_rect = pygame.Rect(box_x, box_y, box_width, box_height)
        pygame.draw.rect(self.screen, self.WHITE, self.learning_rate_box_rect)
        pygame.draw.rect(self.screen, self.BLUE if self.learning_rate_box_active else self.BLACK, self.learning_rate_box_rect, 2)
        # Draw text or placeholder
        if self.learning_rate_input:
            lr_text = font_small.render(self.learning_rate_input, True, self.BLACK)
        else:
            lr_text = font_small.render("0.1", True, (150,150,150))
        self.screen.blit(lr_text, (box_x + 5, box_y + 5))
        # Draw cursor if active
        if self.learning_rate_box_active and self.learning_rate_cursor_visible:
            cursor_x = box_x + 5 + lr_text.get_width()
            cursor_y = box_y + 5
            pygame.draw.line(self.screen, self.BLACK, (cursor_x, cursor_y), (cursor_x, cursor_y + 22), 2)

    def draw(self, screen=None):
        if screen is None:
            screen = self.screen
        screen.fill(self.WHITE)
        # Always draw the board (grid, rewards, negatives, etc.)
        for row in range(self.ROWS):
            for col in range(self.CELL_SIZE):
                rect = pygame.Rect(col * self.CELL_SIZE, row * self.CELL_SIZE, self.CELL_SIZE, self.CELL_SIZE)
                pygame.draw.rect(screen, self.GRAY, rect, 1)
                if [row, col] in self.changing_cells:
                    screen.blit(self.reward_img, (col * self.CELL_SIZE, row * self.CELL_SIZE))
                    # Draw the reward value on the candy
                    cell_index = self.changing_cells.index([row, col])
                    value = self.reward_values[cell_index]
                    value_text = self.font.render(str(value), True, self.BLACK)
                    text_rect = value_text.get_rect(center=(col * self.CELL_SIZE + self.CELL_SIZE//2, row * self.CELL_SIZE + self.CELL_SIZE//2))
                    screen.blit(value_text, text_rect)
                if [row, col] in self.negative_cells:
                    screen.blit(self.negative_reward_img, (col * self.CELL_SIZE, row * self.CELL_SIZE))
                if [row, col] in self.slippery_cells:
                    screen.blit(self.slippery_img, (col * self.CELL_SIZE, row * self.CELL_SIZE))
        screen.blit(self.goal_img, (self.goal_pos[1] * self.CELL_SIZE, self.goal_pos[0] * self.CELL_SIZE))
        # Only draw the robot in PLAY mode
        if self.game_mode == "play":
            screen.blit(self.robot_img, (self.robot_pos[1] * self.CELL_SIZE, self.robot_pos[0] * self.CELL_SIZE))
        self.draw_menu()
        # Draw congratulation message if goal is reached
        if self.goal_reached and self.game_mode == "play":
            current_time = pygame.time.get_ticks()
            if current_time - self.last_color_change > self.COLOR_CHANGE_DELAY:
                self.color_index = (self.color_index + 1) % len(self.CONGRATS_COLORS)
                self.last_color_change = current_time
            overlay = pygame.Surface((self.WINDOW_WIDTH, self.WINDOW_HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 128))
            screen.blit(overlay, (0, 0))
            text = "CONGRATULATIONS!"
            text_surface = self.congrats_font_large.render(text, True, self.CONGRATS_COLORS[self.color_index])
            text_rect = text_surface.get_rect(center=(self.WINDOW_WIDTH // 2, self.WINDOW_HEIGHT // 2 - 30))
            screen.blit(text_surface, text_rect)
            text = "You've completed Room 2!"
            text_surface = self.congrats_font_medium.render(text, True, self.CONGRATS_COLORS[self.color_index])
            text_rect = text_surface.get_rect(center=(self.WINDOW_WIDTH // 2, self.WINDOW_HEIGHT // 2 + 15))
            screen.blit(text_surface, text_rect)
        # Draw game over message if failed
        if self.game_over and self.game_mode == "play":
            current_time = pygame.time.get_ticks()
            if current_time - self.last_color_change > self.COLOR_CHANGE_DELAY:
                self.color_index = (self.color_index + 1) % len(self.CONGRATS_COLORS)
                self.last_color_change = current_time
            overlay = pygame.Surface((self.WINDOW_WIDTH, self.WINDOW_HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 128))
            screen.blit(overlay, (0, 0))
            text = "GAME OVER!"
            text_surface = self.congrats_font_large.render(text, True, self.CONGRATS_COLORS[self.color_index])
            text_rect = text_surface.get_rect(center=(self.WINDOW_WIDTH // 2, self.WINDOW_HEIGHT // 2 - 30))
            screen.blit(text_surface, text_rect)
            text = "You ran out of steps!"
            text_surface = self.congrats_font_medium.render(text, True, self.CONGRATS_COLORS[self.color_index])
            text_rect = text_surface.get_rect(center=(self.WINDOW_WIDTH // 2, self.WINDOW_HEIGHT // 2 + 15))
            screen.blit(text_surface, text_rect)

    def update(self):
        self.steps_since_change += 1
        if self.steps_since_change >= self.CHANGE_INTERVAL:
            self.update_changing_cells()
            self.steps_since_change = 0

    def check_goal(self):
        if self.robot_pos[0] == self.goal_pos[0] and self.robot_pos[1] == self.goal_pos[1]:
            if self.score >= self.goal_score and not self.goal_reached:
                print("\n" + "="*50)
                print("🎉 CONGRATULATIONS! 🎉")
                print("You've successfully completed Room 2!")
                print(f"Final score: {self.score}")
                print(f"Total rewards collected: {self.total_rewards}")
                print(f"Total negative rewards: {self.total_negative_rewards}")
                print("You are now ready to move to the next room!")
                print("="*50 + "\n")
                self.goal_reached = True
                # Force the message to be displayed immediately
                pygame.display.flip()
        return False

    def is_next_room_clicked(self, pos):
        if not self.goal_reached:
            return False
        menu_x = self.COLS * self.CELL_SIZE
        button_rect = pygame.Rect(menu_x + 20, self.WINDOW_HEIGHT - 60, 260, 40)
        return button_rect.collidepoint(pos)

    def get_state(self):
        """Get the current state of the environment"""
        return tuple(self.robot_pos)

    def choose_action(self, state):
        """Choose action using epsilon-greedy policy"""
        state_tuple = tuple(state)
        
        # אם המצב לא קיים בטבלה, נוסיף אותו
        if state_tuple not in self.q_table:
            self.q_table[state_tuple] = {0: 0, 1: 0, 2: 0, 3: 0}
        
        # אם יש מספיק נקודות, נקטין את הסיכוי לבחור פעולה אקראית
        if self.score >= self.goal_score:
            epsilon = self.epsilon * 0.5  # מקטינים את הסיכוי לבחור פעולה אקראית
        else:
            epsilon = self.epsilon
        
        if random.random() < epsilon:
            # אם יש מספיק נקודות, נעדיף פעולות שמקרבות ל-GOAL
            if self.score >= self.goal_score:
                possible_actions = []
                current_row, current_col = state_tuple
                goal_row, goal_col = self.goal_pos
                
                # מוסיפים פעולות שמקרבות ל-GOAL
                if current_row > goal_row:
                    possible_actions.append(0)  # Up
                if current_row < goal_row:
                    possible_actions.append(2)  # Down
                if current_col > goal_col:
                    possible_actions.append(3)  # Left
                if current_col < goal_col:
                    possible_actions.append(1)  # Right
                
                # אם אין פעולות שמקרבות ל-GOAL, נחזיר פעולה אקראית
                if not possible_actions:
                    return random.choice([0, 1, 2, 3])
                return random.choice(possible_actions)
            else:
                return random.choice([0, 1, 2, 3])  # Random action
        else:
            return max(self.q_table[state_tuple].items(), key=lambda x: x[1])[0]

    def update_q_value(self, state, action, reward, next_state, next_action):
        """Update Q-value using SARSA algorithm"""
        state_tuple = tuple(state)
        next_state_tuple = tuple(next_state)
        
        # אם המצבים לא קיימים בטבלה, נוסיף אותם
        if state_tuple not in self.q_table:
            self.q_table[state_tuple] = {0: 0, 1: 0, 2: 0, 3: 0}
        if next_state_tuple not in self.q_table:
            self.q_table[next_state_tuple] = {0: 0, 1: 0, 2: 0, 3: 0}
        
        current_q = self.q_table[state_tuple][action]
        next_q = self.q_table[next_state_tuple][next_action]
        
        # SARSA update
        self.q_table[state_tuple][action] = current_q + self.learning_rate * (
            reward + self.discount_factor * next_q - current_q
        )

    def train_episode_sarsa(self):
        """Train for one SARSA episode"""
        self.reset_game()
        state = self.get_state()
        action = self.choose_action(state)
        total_reward = 0
        steps = 0
        done = False
        while not self.goal_reached and not self.episode_ended and steps < 100:
            prev_state = state
            prev_action = action
            self.move_robot(action)
            state = self.get_state()
            reward = self.get_reward()
            total_reward += reward
            action = self.choose_action(state)
            self.update_q_value(prev_state, prev_action, reward, state, action)
            steps += 1
        return total_reward, steps, self.goal_reached

    def get_best_action(self, state):
        """Get the best action based on learned Q-values (no exploration)"""
        state_tuple = tuple(state)
        if state_tuple not in self.q_table:
            return random.choice([0, 1, 2, 3])
        return max(self.q_table[state_tuple].items(), key=lambda x: x[1])[0]

    def auto_play_step(self):
        if self.goal_reached or self.episode_ended:
            return False
        state = self.get_state()
        action = self.get_best_action(state)
        self.move_robot(action)
        return True

def main_menu():
    """Return to main menu"""
    from main import main_menu
    main_menu()

def run_sarsa_room():
    """Main function to run the SARSA room"""
    print("Starting main loop")
    room = SarsaRoom()
    running = True
    clock = pygame.time.Clock()
    room.game_mode = "menu"  # Always start in menu mode
    while running:
        print(f"In main loop, game_mode={room.game_mode}")
        room.screen.fill(room.WHITE)
        # Training logic
        if room.game_mode == "train" and room.training_active and room.episode_count < room.train_episodes:
            # Fast training, no board drawing
            episode_reward, episode_steps, episode_won = room.train_episode_sarsa()
            room.episode_count += 1
            room.episode_rewards.append(episode_reward)
            if len(room.episode_rewards) >= 10:
                room.last_10_avg = sum(room.episode_rewards[-10:]) / 10
            else:
                room.last_10_avg = sum(room.episode_rewards) / len(room.episode_rewards) if room.episode_rewards else 0
            if room.last_10_avg > room.best_avg_score:
                room.best_avg_score = room.last_10_avg
                room.episodes_since_improvement = 0
            else:
                room.episodes_since_improvement += 1
            if room.last_10_avg > 0 and room.epsilon > room.min_epsilon:
                room.epsilon *= room.epsilon_reduction
                room.epsilon = max(room.min_epsilon, room.epsilon)
            if room.episodes_since_improvement >= 100 and room.episode_count >= 110:
                room.training_active = False
                room.game_mode = "menu"
            room.epsilon = max(room.min_epsilon, room.epsilon * room.epsilon_decay)
            if room.episode_count % 10 == 0:
                pygame.display.flip()
                clock.tick(60)
        elif room.game_mode == "play" and room.auto_play_active:
            room.auto_play_delay = 500  # ms (normal speed for play)
            current_time = pygame.time.get_ticks()
            if current_time - room.last_auto_play_time > room.auto_play_delay:
                step_success = room.auto_play_step()
                room.last_auto_play_time = current_time
                if not step_success or room.goal_reached or room.episode_ended or room.game_over:
                    room.auto_play_active = False
        room.draw()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if room.learning_rate_box_active:
                    if event.key == pygame.K_RETURN:
                        # Try to update learning rate
                        try:
                            val = float(room.learning_rate_input)
                            if val > 0:
                                room.learning_rate = val
                        except:
                            pass
                        room.learning_rate_box_active = False
                    elif event.key == pygame.K_ESCAPE:
                        room.learning_rate_box_active = False
                    elif event.key == pygame.K_BACKSPACE:
                        room.learning_rate_input = room.learning_rate_input[:-1]
                    elif event.key == pygame.K_DELETE:
                        room.learning_rate_input = ""
                    else:
                        char = event.unicode
                        if char.isdigit() or char in '.-':
                            if char == '.' and '.' in room.learning_rate_input:
                                continue
                            if char == '-' and '-' in room.learning_rate_input:
                                continue
                            if char == '-' and room.learning_rate_input:
                                continue
                            room.learning_rate_input += char
                elif event.key == pygame.K_SPACE:
                    room.reset_game()
                    print("Game Reset! Score: 0")
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mouse_pos = pygame.mouse.get_pos()
                if room.learning_rate_box_rect and room.learning_rate_box_rect.collidepoint(mouse_pos):
                    room.learning_rate_box_active = True
                else:
                    room.learning_rate_box_active = False
                if room.is_button_clicked(mouse_pos, room.train_button_x, room.train_button_y, room.train_button_width, room.train_button_height):
                    if not room.training_active:
                        room.training_active = True
                        room.game_mode = "train"
                        room.episode_count = 0
                        room.episode_rewards = []
                        room.last_10_avg = 0
                        room.best_avg_score = float('-inf')
                        room.episodes_since_improvement = 0
                        room.epsilon = 0.1
                    else:
                        room.training_active = False
                        room.game_mode = "menu"
                elif room.is_button_clicked(mouse_pos, room.play_button_x, room.play_button_y, room.train_button_width, room.train_button_height):
                    room.reset_game()
                    room.auto_play_active = True
                    room.game_mode = "play"
                elif room.is_button_clicked(mouse_pos, room.next_room_button_x, room.next_room_button_y, room.train_button_width, room.train_button_height):
                    return "next_room"
        pygame.display.flip()
        clock.tick(30)
    return False

def main():
    result = run_sarsa_room()
    if result == "next_room":
        print("Moving to next room...")
    pygame.quit()

if __name__ == "__main__":
    main()