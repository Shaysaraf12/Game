import pygame
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import torch.nn.functional as F


# אתחול של Pygame
pygame.init()
reward_history = []
#אתחול של כפתורים
button_positions = []

#אתחול של הבננות
banana_positions = []

#אתחול מפלצות
monster_positions = []

#מצב הקפאה
monster_frozen = False
monster_freeze_timer = 0
monster_freeze_start = 0

# מצב פאקמן
power_mode = False
power_start_time = 0

#מפלצת נאכלה
monster_eaten = False
monster_eaten_time = 0

#כמות מפלצות
NUM_MONSTERS = 2  # 


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# לולאת המשחק הראשונית (רק להצגה בסיסית)
running = True
clock = pygame.time.Clock()

robot_move_counter = 0
MONSTER_MOVE_INTERVAL = 3  # Monsters move one step for every 3 agent steps

#מספר אפיזודות
episode_count = 0
episode_reward = 0

 # שניות בין צעדים


# הגדרת משתנים בסיסיים
ROWS, COLS = 10, 10            # גודל הרשת
CELL_SIZE = 60    
STATE_SIZE = 6
ACTION_SIZE = 4
EPSILON = 0.3  
LEARNING_RATE = 0.001
BATCH_SIZE = 64
GAMMA = 0.99
EPSILON_MIN = 0.1
EPSILON_DECAY = 0.999


WIDTH, HEIGHT = COLS * CELL_SIZE, ROWS * CELL_SIZE #גודל כל תא



# מיקומים התחלתיים לדמויות
# מיקומים התחלתיים
robot_pos = [0, 0]
goal_pos = [ROWS // 2, COLS // 2]

INFO_WIDTH = 300
screen = pygame.display.set_mode((WIDTH + INFO_WIDTH, HEIGHT))

# צבעים בסיסיים
WHITE = (255, 255, 255)
GRAY = (200, 200, 200)

# Fixed positions for monsters, bananas, and buttons
FIXED_MONSTER_POSITIONS = [[0, 9], [9, 0]]
FIXED_BANANA_POSITIONS = [[2, 2], [7, 7]]
FIXED_BUTTON_POSITIONS = [[1, 8], [8, 1], [5, 5], [3, 3]]

# יצירת חלון המשחק
pygame.display.set_caption("DQN Room - Grid Setup")

# טעינת תמונות הדמויות
robot_img = pygame.image.load("robot.jpg")
robot_img = pygame.transform.scale(robot_img, (CELL_SIZE, CELL_SIZE))

monster_img_red = pygame.image.load("monster.png")
monster_img_red = pygame.transform.scale(monster_img_red, (CELL_SIZE, CELL_SIZE))

goal_img = pygame.image.load("goal.jpg")
goal_img = pygame.transform.scale(goal_img, (CELL_SIZE, CELL_SIZE))

banana_img = pygame.image.load("banana.png")
banana_img = pygame.transform.scale(banana_img, (CELL_SIZE, CELL_SIZE))

button_img = pygame.image.load("button.png")
button_img = pygame.transform.scale(button_img, (CELL_SIZE, CELL_SIZE))

monster_img_blue = pygame.image.load("bluemonster.png")
monster_img_blue = pygame.transform.scale(monster_img_blue, (CELL_SIZE, CELL_SIZE))

#רשת נוירונים עמוקה! 20 מטר עומק משהו מטורף
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 64)
        self.fc5 = nn.Linear(64, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = torch.relu(self.fc4(x))
        return self.fc5(x)
#ReplayBuffer 
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)

MEMORY_SIZE = 50000
memory = ReplayBuffer(MEMORY_SIZE)


#train_dqn
def train_dqn(dqn, target_dqn, memory, optimizer, batch_size, gamma, device):
    if len(memory) < batch_size:
        return  # לא מספיק דאטה

    batch = memory.sample(batch_size)
    states, actions, rewards, next_states, dones = zip(*batch)

    states = torch.FloatTensor(states).to(device)
    actions = torch.LongTensor(actions).unsqueeze(1).to(device)
    rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
    next_states = torch.FloatTensor(next_states).to(device)
    dones = torch.FloatTensor(dones).unsqueeze(1).to(device)

    q_values = dqn(states).gather(1, actions)
    next_q_values = target_dqn(next_states).max(1)[0].detach().unsqueeze(1)
    target = rewards + (1 - dones) * gamma * next_q_values

    loss = F.mse_loss(q_values, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


# יצירת הרשת הראשית
dqn = DQN(STATE_SIZE, ACTION_SIZE).to(device)

# יצירת רשת יעד
target_dqn = DQN(STATE_SIZE, ACTION_SIZE).to(device)
target_dqn.load_state_dict(dqn.state_dict())

# אופטימייזר
optimizer = optim.Adam(dqn.parameters(), lr=LEARNING_RATE)


# פונקציה לקבלת מצב הסביבה
def get_state(robot_pos, monster_pos, goal_pos):
    dist_x = abs(robot_pos[0] - goal_pos[0])
    dist_y = abs(robot_pos[1] - goal_pos[1])
    state = np.array([
        robot_pos[0], robot_pos[1],
        monster_pos[0], monster_pos[1],
        dist_x, dist_y
    ], dtype=np.float32)
    return state

#הגדרת מפלצות
def generate_monsters(n):
    positions = []
    while len(positions) < n:
        pos = [random.randint(0, ROWS - 1), random.randint(0, COLS - 1)]
        if pos != robot_pos and pos != goal_pos and pos not in positions:
            positions.append(pos)
    return positions
monster_positions = generate_monsters(NUM_MONSTERS)


#מקבלת מצב
def select_action(state, dqn, epsilon, device):
    if random.random() < epsilon:
        return random.randint(0, 3)  # חוקר - בוחר פעולה רנדומלית
    else:
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            q_values = dqn(state_tensor)
        return q_values.argmax().item()  # מנצל - בוחר את הפעולה עם Q הכי גבוה
# פונקציה לציור הרשת
def draw_grid():
    for row in range(ROWS):
        for col in range(COLS):
            rect = pygame.Rect(col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(screen, GRAY, rect, 1)



#תזוזת המפלצת
def get_next_monster_move(monster_pos, robot_pos):
    if monster_frozen:
        return monster_pos  # המפלצת קפואה – לא זזה

    row_diff = robot_pos[0] - monster_pos[0]
    col_diff = robot_pos[1] - monster_pos[1]

    if abs(row_diff) > abs(col_diff):
        if row_diff > 0 and monster_pos[0] < ROWS - 1:
            monster_pos[0] += 1
        elif row_diff < 0 and monster_pos[0] > 0:
            monster_pos[0] -= 1
    else:
        if col_diff > 0 and monster_pos[1] < COLS - 1:
            monster_pos[1] += 1
        elif col_diff < 0 and monster_pos[1] > 0:
            monster_pos[1] -= 1

    return monster_pos




#הודעה לסיום שלב
def draw_message(text, color):
    font = pygame.font.Font(None, 72)
    text_surface = font.render(text, True, color)
    rect = text_surface.get_rect(center=(WIDTH // 2, HEIGHT // 2))
    screen.blit(text_surface, rect)



#הוספת נקודות אקראיות
def generate_coins():
    coins = []
    for row in range(ROWS):
        for col in range(COLS):
            pos = [row, col]
            if pos != robot_pos and pos not in monster_positions and pos != goal_pos:
                if random.random() < 0.8:  # 80% סיכוי להכניס מטבע
                    coins.append(pos)
    return coins


def generate_bananas(coin_positions):
    bananas = []
    num_bananas = random.randint(1, 5)
    while len(bananas) < num_bananas:
        pos = [random.randint(0, ROWS - 1), random.randint(0, COLS - 1)]
        if (
            pos != robot_pos
            and pos not in monster_positions
            and pos != goal_pos
            and pos not in coin_positions
            and pos not in bananas
        ):
            bananas.append(pos)
    return bananas


coin_positions = generate_coins()
banana_positions = generate_bananas(coin_positions)


def generate_buttons(n):
    positions = []
    while len(positions) < n:
        pos = [random.randint(0, ROWS - 1), random.randint(0, COLS - 1)]
        if (
            pos != robot_pos
            and pos != goal_pos
            and pos not in monster_positions
            and pos not in coin_positions
            and pos not in banana_positions
            and pos not in positions
        ):
            positions.append(pos)
    return positions

button_positions = generate_buttons(4)



#תפריט צד
def draw_info(episode, reward, epsilon, reward_history):
    font = pygame.font.Font(None, 28)
    x_offset = WIDTH + 10

    # טקסטים עיקריים
    screen.blit(font.render(f"Episode: {episode}", True, (0, 0, 0)), (x_offset, 30))
    screen.blit(font.render(f"Reward: {reward:.2f}", True, (0, 0, 0)), (x_offset, 60))
    screen.blit(font.render(f"Epsilon: {epsilon:.2f}", True, (0, 0, 0)), (x_offset, 90))

    # ממוצע 10 אפיזודות אחרונות
    if len(reward_history) >= 10:
        avg_reward = sum(reward_history[-10:]) / 10
        screen.blit(font.render(f"Avg (10): {avg_reward:.2f}", True, (0, 0, 0)), (x_offset, 120))

    # כפתור QUIT
    quit_rect = pygame.Rect(WIDTH + 40, 150, 120, 40)
    pygame.draw.rect(screen, (200, 50, 50), quit_rect)
    quit_text = font.render("QUIT", True, (255, 255, 255))
    screen.blit(quit_text, (WIDTH + 75 - quit_text.get_width() // 2, 160))

    return quit_rect

def draw_power_text():
    font = pygame.font.Font(None, 48)
    text_surface = font.render("POWER MODE ON!", True, (0, 0, 255))
    text_rect = text_surface.get_rect(center=(WIDTH // 2, 30))
    screen.blit(text_surface, text_rect)


# משתנים לשליטה על תזמון הצעד
last_move_time = 0
MOVE_DELAY = 0.1

# --- MENU SCREEN ---
def draw_menu():
    screen.fill(WHITE)
    font = pygame.font.Font(None, 60)
    title = font.render("DQN Room", True, (0, 0, 0))
    screen.blit(title, (WIDTH // 2 - title.get_width() // 2, 60))
    
    button_font = pygame.font.Font(None, 48)
    train_rect = pygame.Rect(WIDTH // 2 - 100, 200, 200, 60)
    play_rect = pygame.Rect(WIDTH // 2 - 100, 300, 200, 60)
    pygame.draw.rect(screen, (50, 150, 50), train_rect)
    pygame.draw.rect(screen, (50, 50, 200), play_rect)
    train_text = button_font.render("Train", True, WHITE)
    play_text = button_font.render("Play", True, WHITE)
    screen.blit(train_text, (train_rect.x + 60, train_rect.y + 10))
    screen.blit(play_text, (play_rect.x + 65, play_rect.y + 10))
    pygame.display.flip()
    return train_rect, play_rect

def draw_modern_button(screen, x, y, width, height, text, color, hover_color, is_hovered=False):
    border_radius = 16
    # Shadow
    shadow_rect = pygame.Rect(x+4, y+4, width, height)
    pygame.draw.rect(screen, (0,0,0,80), shadow_rect, border_radius=border_radius)
    # Button
    button_color = hover_color if is_hovered else color
    pygame.draw.rect(screen, button_color, (x, y, width, height), border_radius=border_radius)
    pygame.draw.rect(screen, (255,255,255), (x, y, width, height), 2, border_radius=border_radius)
    # Text (white, with shadow)
    font = pygame.font.SysFont('Arial', 32, bold=True)
    text_surface = font.render(text, True, (255,255,255))
    text_shadow = font.render(text, True, (0,0,0))
    text_rect = text_surface.get_rect(center=(x + width//2, y + height//2))
    screen.blit(text_shadow, text_rect.move(2,2))
    screen.blit(text_surface, text_rect)

def draw_side_menu(mode=None, episode=None, reward=None, epsilon=None, reward_history=None, last_100_avg=None, steps=None):
    menu_x = WIDTH
    menu_width = INFO_WIDTH
    menu_height = HEIGHT
    pygame.draw.rect(screen, (255,255,255), (menu_x, 0, menu_width, menu_height))
    pygame.draw.rect(screen, (0,0,0), (menu_x, 0, menu_width, menu_height), 2)
    # Title
    font = pygame.font.SysFont('Arial', 36, bold=True)
    title = font.render("DQN Room", True, (0, 0, 0))
    screen.blit(title, (menu_x + (menu_width - title.get_width()) // 2, 40))
    # Buttons
    BUTTON_WIDTH = 160
    BUTTON_HEIGHT = 50
    BUTTON_MARGIN = 30
    start_y = 120
    button_colors = {
        'train': ((0, 100, 200), (0, 70, 140)),
        'play': ((0, 150, 0), (0, 100, 0)),
        'Next Room': ((255, 140, 0), (200, 100, 0)),  # Orange for Next Room
    }
    mouse_pos = pygame.mouse.get_pos()
    buttons = []
    for i, (name, label) in enumerate([('train', 'Train'), ('play', 'Play'), ('Next Room', 'Next Room')]):
        x = menu_x + (menu_width - BUTTON_WIDTH) // 2
        y = start_y + i * (BUTTON_HEIGHT + BUTTON_MARGIN)
        is_hovered = x <= mouse_pos[0] <= x + BUTTON_WIDTH and y <= mouse_pos[1] <= y + BUTTON_HEIGHT
        draw_modern_button(screen, x, y, BUTTON_WIDTH, BUTTON_HEIGHT, label, *button_colors[name], is_hovered)
        buttons.append((name, pygame.Rect(x, y, BUTTON_WIDTH, BUTTON_HEIGHT)))
    # Info area under buttons
    info_y = start_y + 3 * (BUTTON_HEIGHT + BUTTON_MARGIN) + 10
    info_font = pygame.font.SysFont('Arial', 22)
    if mode == 'train' and episode is not None:
        screen.blit(info_font.render(f"Episode: {episode}", True, (0,0,0)), (menu_x + 20, info_y))
        screen.blit(info_font.render(f"Epsilon: {epsilon:.2f}", True, (0,0,0)), (menu_x + 20, info_y+30))
        if reward_history and len(reward_history) >= 10:
            avg10 = sum(reward_history[-10:]) / 10
            screen.blit(info_font.render(f"Avg(10): {avg10:.2f}", True, (0,0,0)), (menu_x + 20, info_y+60))
        if last_100_avg is not None:
            screen.blit(info_font.render(f"Avg(100): {last_100_avg:.2f}", True, (0,0,0)), (menu_x + 20, info_y+90))
    elif mode == 'play' and episode is not None:
        screen.blit(info_font.render(f"Reward: {reward:.2f}", True, (0,0,0)), (menu_x + 20, info_y))
        if steps is not None:
            screen.blit(info_font.render(f"Steps: {steps}", True, (0,0,0)), (menu_x + 20, info_y+30))
    return buttons

# Try to load a coin image, otherwise use a yellow circle for coins
try:
    coin_img = pygame.image.load("coin.png")
    coin_img = pygame.transform.scale(coin_img, (CELL_SIZE, CELL_SIZE))
except:
    coin_img = None

def draw_game_elements(robot_pos, monster_positions, coin_positions, banana_positions, button_positions, goal_pos, power_mode=False):
    # Draw coins (regular)
    for pos in coin_positions:
        if coin_img:
            screen.blit(coin_img, (pos[1] * CELL_SIZE, pos[0] * CELL_SIZE))
        else:
            center = (pos[1] * CELL_SIZE + CELL_SIZE // 2, pos[0] * CELL_SIZE + CELL_SIZE // 2)
            pygame.draw.circle(screen, (255, 215, 0), center, CELL_SIZE // 3)
    # Draw a coin at every banana, button, and goal position (even if not in coin_positions)
    special_positions = set(tuple(pos) for pos in banana_positions + button_positions + [goal_pos])
    for pos in special_positions:
        if coin_img:
            screen.blit(coin_img, (pos[1] * CELL_SIZE, pos[0] * CELL_SIZE))
        else:
            center = (pos[1] * CELL_SIZE + CELL_SIZE // 2, pos[0] * CELL_SIZE + CELL_SIZE // 2)
            pygame.draw.circle(screen, (255, 215, 0), center, CELL_SIZE // 3)
    # Draw bananas
    for pos in banana_positions:
        screen.blit(banana_img, (pos[1] * CELL_SIZE, pos[0] * CELL_SIZE))
    # Draw buttons
    for pos in button_positions:
        screen.blit(button_img, (pos[1] * CELL_SIZE, pos[0] * CELL_SIZE))
    # Draw monsters
    for i, pos in enumerate(monster_positions):
        if pos != [-1, -1]:
            img = monster_img_blue if power_mode else monster_img_red
            screen.blit(img, (pos[1] * CELL_SIZE, pos[0] * CELL_SIZE))
    # Draw goal
    screen.blit(goal_img, (goal_pos[1] * CELL_SIZE, goal_pos[0] * CELL_SIZE))
    # Draw robot
    screen.blit(robot_img, (robot_pos[1] * CELL_SIZE, robot_pos[0] * CELL_SIZE))

# Add at the top (after imports)
CONGRATS_COLORS = [
    (255, 0, 0),    # Red
    (0, 255, 0),    # Green
    (0, 0, 255),    # Blue
    (255, 255, 0),  # Yellow
    (255, 0, 255),  # Magenta
    (0, 255, 255)   # Cyan
]
color_index = 0
last_color_change = 0
COLOR_CHANGE_DELAY = 500  # ms

# Replace show_end_message with this:
def show_end_message_sarsa_style(win, robot_pos=None, monster_positions=None, coin_positions=None, banana_positions=None, button_positions=None, goal_pos=None, power_mode=False, episode_count=None, episode_reward=None):
    global color_index, last_color_change
    waiting = True
    clock = pygame.time.Clock()
    while waiting:
        # Redraw the board and menu so the game is visible behind the overlay
        screen.fill(WHITE)
        draw_grid()
        if robot_pos is not None and monster_positions is not None and coin_positions is not None and banana_positions is not None and button_positions is not None and goal_pos is not None:
            draw_game_elements(robot_pos, monster_positions, coin_positions, banana_positions, button_positions, goal_pos, power_mode)
        draw_side_menu(mode='play', episode=episode_count, reward=episode_reward)
        # Only overlay the grid area, not the right menu
        overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 128))
        screen.blit(overlay, (0, 0))
        now = pygame.time.get_ticks()
        if now - last_color_change > COLOR_CHANGE_DELAY:
            color_index = (color_index + 1) % len(CONGRATS_COLORS)
            last_color_change = now
        color = CONGRATS_COLORS[color_index]
        font_large = pygame.font.SysFont('Arial', 60, bold=True)
        font_medium = pygame.font.SysFont('Arial', 36, bold=True)
        if win:
            text1 = "CONGRATULATIONS!"
            text2 = "You've completed the DQN Room!"
        else:
            text1 = "GAME OVER!"
            text2 = "You ran out of steps!"
        text_surface1 = font_large.render(text1, True, color)
        text_rect1 = text_surface1.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 30))
        screen.blit(text_surface1, text_rect1)
        text_surface2 = font_medium.render(text2, True, color)
        text_rect2 = text_surface2.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 15))
        screen.blit(text_surface2, text_rect2)
        pygame.display.flip()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                waiting = False
            elif event.type == pygame.KEYDOWN or event.type == pygame.MOUSEBUTTONDOWN:
                waiting = False
        clock.tick(30)

# --- TRAINING LOOP ---
def train_agent(num_episodes=3000):
    global EPSILON, episode_count, episode_reward
    reward_history.clear()
    hundred_avgs = []
    prev_hundred_avg = None
    last_100_avg = None
    last_100_ep = 0
    best_reward = float('-inf')
    for episode in range(1, num_episodes + 1):
        robot_pos = [0, 0]
        goal_pos = [ROWS // 2, COLS // 2]
        monster_positions = [pos[:] for pos in FIXED_MONSTER_POSITIONS]
        coin_positions = generate_coins()  # Reset coins every episode
        banana_positions = [pos[:] for pos in FIXED_BANANA_POSITIONS]
        button_positions = [pos[:] for pos in FIXED_BUTTON_POSITIONS]
        episode_reward = 0
        done = False
        step_count = 0
        power_mode = False
        while not done:
            screen.fill(WHITE)
            draw_grid()
            draw_game_elements(robot_pos, monster_positions, coin_positions, banana_positions, button_positions, goal_pos, power_mode)
            draw_side_menu(mode='train', episode=episode, epsilon=EPSILON, reward_history=reward_history, last_100_avg=last_100_avg)
            pygame.display.flip()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
            nearest_monster = min(
                monster_positions,
                key=lambda m: abs(robot_pos[0] - m[0]) + abs(robot_pos[1] - m[1])
            )
            state = get_state(robot_pos, nearest_monster, goal_pos)
            action = select_action(state, dqn, EPSILON, device)
            prev_pos = robot_pos[:]
            valid_actions = []
            if robot_pos[0] > 0:
                valid_actions.append(0)
            if robot_pos[0] < ROWS - 1:
                valid_actions.append(1)
            if robot_pos[1] > 0:
                valid_actions.append(2)
            if robot_pos[1] < COLS - 1:
                valid_actions.append(3)
            if action not in valid_actions:
                action = random.choice(valid_actions)
            if action == 0:
                robot_pos[0] -= 1
            elif action == 1:
                robot_pos[0] += 1
            elif action == 2:
                robot_pos[1] -= 1
            elif action == 3:
                robot_pos[1] += 1
            if robot_pos in button_positions:
                power_mode = True
                power_start_time = time.time()
                button_positions.remove(robot_pos)
            if robot_pos in banana_positions:
                banana_positions.remove(robot_pos)
                monster_frozen = True
                monster_freeze_start = time.time()
                reward = 20 * (0.99 ** step_count)
                episode_reward += reward
            else:
                reward = 0
            for i in range(len(monster_positions)):
                monster_positions[i] = get_next_monster_move(monster_positions[i], robot_pos)
            done = False
            if robot_pos in coin_positions:
                coin_positions.remove(robot_pos)
                reward = 10 * (0.99 ** step_count)
                episode_reward += reward
            if robot_pos == goal_pos:
                if episode_reward >= 100:
                    reward = 1000 * (0.99 ** step_count)
                    episode_reward += reward
                    done = True
            for i, pos in enumerate(monster_positions):
                if robot_pos == pos:
                    reward = -100 * (0.99 ** step_count)
                    episode_reward += reward
                    done = True
                    break
            nearest_monster = min(
                monster_positions,
                key=lambda m: abs(robot_pos[0] - m[0]) + abs(robot_pos[1] - m[1])
            )
            next_state = get_state(robot_pos, nearest_monster, goal_pos)
            memory.push(state, action, reward, next_state, done)
            train_dqn(dqn, target_dqn, memory, optimizer, BATCH_SIZE, GAMMA, device)
            if robot_pos != prev_pos:
                step_count += 1
        reward_history.append(episode_reward)
        # Save best weights if this episode is the best so far
        if episode_reward > best_reward:
            best_reward = episode_reward
            torch.save(dqn.state_dict(), "best_dqn_weights.pth")
        EPSILON = max(EPSILON_MIN, EPSILON * EPSILON_DECAY)
        if episode % 100 == 0:
            last_100_avg = sum(reward_history[-100:]) / 100
            last_100_ep = episode
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
        if episode % 5 == 0:
            target_dqn.load_state_dict(dqn.state_dict())
        if episode % 100 == 0:
            hundred_avg = last_100_avg
            hundred_avgs.append(hundred_avg)
            if len(hundred_avgs) > 1 and hundred_avg <= hundred_avgs[-2]:
                pygame.time.wait(2000)
                break
    # After training, load the best weights
    if os.path.exists("best_dqn_weights.pth"):
        dqn.load_state_dict(torch.load("best_dqn_weights.pth"))

# --- PLAY LOOP (EVALUATION) ---
def draw_penalty_reward(reward):
    font = pygame.font.Font(None, 72)
    text_surface = font.render(f"{reward:.2f}", True, (255, 0, 0))
    rect = text_surface.get_rect(center=(WIDTH // 2, HEIGHT // 2))
    screen.blit(text_surface, rect)
    pygame.display.flip()
    pygame.time.delay(2000)

def play_game():
    global EPSILON, episode_count, episode_reward, running, MOVE_DELAY
    EPSILON = 0.0
    MOVE_DELAY = 0.5
    while True:
        # Reset the board for each episode
        robot_pos = [0, 0]
        goal_pos = [ROWS // 2, COLS // 2]
        monster_positions = [pos[:] for pos in FIXED_MONSTER_POSITIONS]
        coin_positions = generate_coins()  # Reset coins every episode
        banana_positions = [pos[:] for pos in FIXED_BANANA_POSITIONS]
        button_positions = [pos[:] for pos in FIXED_BUTTON_POSITIONS]
        monster_frozen = False
        monster_freeze_start = 0
        power_mode = False
        power_start_time = 0
        monster_eaten = False
        monster_eaten_time = 0
        episode_reward = 0
        robot_move_counter = 0
        running = True
        last_move_time = 0
        step_count = 0
        reached_goal = False
        while running:
            screen.fill(WHITE)
            draw_grid()
            draw_game_elements(robot_pos, monster_positions, coin_positions, banana_positions, button_positions, goal_pos, power_mode)
            draw_side_menu(mode='play', episode=episode_count, reward=episode_reward, steps=step_count)
            pygame.display.flip()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    return
            nearest_monster = min(
                monster_positions,
                key=lambda m: abs(robot_pos[0] - m[0]) + abs(robot_pos[1] - m[1])
            )
            state = get_state(robot_pos, nearest_monster, goal_pos)
            action = select_action(state, dqn, EPSILON, device)
            current_time = time.time()
            reward = 0
            done = False
            prev_pos = robot_pos[:]
            if current_time - last_move_time >= MOVE_DELAY:
                valid_actions = []
                if robot_pos[0] > 0:
                    valid_actions.append(0)
                if robot_pos[0] < ROWS - 1:
                    valid_actions.append(1)
                if robot_pos[1] > 0:
                    valid_actions.append(2)
                if robot_pos[1] < COLS - 1:
                    valid_actions.append(3)
                if action not in valid_actions:
                    action = random.choice(valid_actions)
                if action == 0:
                    robot_pos[0] -= 1
                elif action == 1:
                    robot_pos[0] += 1
                elif action == 2:
                    robot_pos[1] -= 1
                elif action == 3:
                    robot_pos[1] += 1
                last_move_time = current_time
                if robot_pos in button_positions:
                    power_mode = True
                    power_start_time = time.time()
                    button_positions.remove(robot_pos)
                    reward = 0
                if robot_pos in banana_positions:
                    banana_positions.remove(robot_pos)
                    monster_frozen = True
                    monster_freeze_start = time.time()
                    reward = 20 * (0.99 ** step_count)
                    episode_reward += reward
                if monster_eaten and time.time() - monster_eaten_time > 5:
                    for i in range(len(monster_positions)):
                        if monster_positions[i] == [-1, -1]:
                            monster_positions[i] = [ROWS - 1, 0]
                            break
                    monster_eaten = False
                robot_move_counter += 1
                if robot_move_counter >= MONSTER_MOVE_INTERVAL:
                    for i in range(len(monster_positions)):
                        monster_positions[i] = get_next_monster_move(monster_positions[i], robot_pos)
                    robot_move_counter = 0
                if monster_frozen and time.time() - monster_freeze_start > 3:
                    monster_frozen = False
                if power_mode and time.time() - power_start_time > 7:
                    power_mode = False
                done = False
                if robot_pos in coin_positions:
                    coin_positions.remove(robot_pos)
                    reward = 10 * (0.99 ** step_count)
                    episode_reward += reward
                if robot_pos == goal_pos:
                    if episode_reward >= 100:
                        reward = 1000 * (0.99 ** step_count)
                        episode_reward += reward
                        done = True
                        reached_goal = True
                for i, pos in enumerate(monster_positions):
                    if robot_pos == pos and not monster_eaten:
                        if power_mode:
                            reward = 50 * (0.99 ** step_count)
                            monster_positions[i] = [-1, -1]
                            monster_eaten = True
                            monster_eaten_time = time.time()
                            episode_reward += reward
                        else:
                            reward = -100 * (0.99 ** step_count)
                            episode_reward += reward
                            done = True
                        break
                if done:
                    show_end_message_sarsa_style(reached_goal, robot_pos, monster_positions, coin_positions, banana_positions, button_positions, goal_pos, power_mode, episode_count, episode_reward)
                    break
                if robot_pos != prev_pos:
                    step_count += 1
            clock.tick(60)
        # After episode ends, loop will restart and board will be reset

# --- MAIN MENU LOOP ---
def main():
    mode = None  # None, 'train', or 'play'
    running = True
    while running:
        if mode is None:
            screen.fill(WHITE)
            draw_grid()
            buttons = draw_side_menu()
            pygame.display.flip()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    for name, rect in buttons:
                        if rect.collidepoint(event.pos):
                            if name == 'train':
                                mode = 'train'
                            elif name == 'play':
                                mode = 'play'
                            elif name == 'Next Room':
                                running = False
            pygame.time.wait(100)
        elif mode == 'train':
            train_agent()
            mode = None
        elif mode == 'play':
            play_game()
            mode = None

if __name__ == "__main__":
    main()
    

       


