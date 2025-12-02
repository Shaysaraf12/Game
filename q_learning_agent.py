import pygame
import os
import random
import numpy as np

# Q-Learning parameters
LEARNING_RATE = 0.1  # α (alpha)
DISCOUNT_FACTOR = 0.99  # γ (gamma) - already defined, but will use for Q-learning
EPSILON = 1  # For epsilon-greedy exploration (increased from 0.1)
EPSILON_DECAY = 0.995  # Decay rate for epsilon
MIN_EPSILON = 0.01  # Minimum epsilon value
EPSILON_REDUCTION = 0.5  # Reduce epsilon by 50% when reaching positive average

# Multi-armed bandit parameters
BANDIT_EPSILON = 0.3  # Epsilon for bandit exploration
BANDIT_POSITION = (5, 4)  # Position of the bandit cell
BANDIT_MACHINES = 3  # Number of machines
BANDIT_PROBABILITIES = [0.4, 0.7, 0.1]  # Winning probabilities for each machine
BANDIT_MAX_PULLS = 200  # Maximum number of pulls allowed
BANDIT_EPSILON_DECAY = 0.9  # Decay factor for bandit epsilon
BANDIT_DECAY_INTERVAL = 20  # Decay epsilon every 20 pulls

# Initialize Pygame
pygame.init()

# Grid size
ROWS, COLS = 10, 10
CELL_SIZE = 60
GRID_WIDTH = COLS * CELL_SIZE
GRID_HEIGHT = ROWS * CELL_SIZE
MENU_WIDTH = 300
BANDIT_MENU_WIDTH = 250
WIDTH = GRID_WIDTH + MENU_WIDTH + BANDIT_MENU_WIDTH
HEIGHT = GRID_HEIGHT

# Colors
WHITE = (255, 255, 255)
GRAY = (200, 200, 200)
BLACK = (0, 0, 0)
BLUE = (100, 150, 255)
DARK_BLUE = (70, 100, 200)
GREEN = (100, 200, 100)
DARK_GREEN = (70, 150, 70)
RED = (255, 100, 100)
DARK_RED = (200, 70, 70)

# Game parameters
TERMINAL_REWARD = 1000
REQUIRED_REWARDS = 100

# Create screen
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Escape Room - Room 3")

# Load images
robot_img = pygame.image.load("robot.jpg")
robot_img = pygame.transform.scale(robot_img, (CELL_SIZE, CELL_SIZE))

terminal_img = pygame.image.load("terminal_state.png")
terminal_img = pygame.transform.scale(terminal_img, (CELL_SIZE, CELL_SIZE))

closed_img = pygame.image.load("closed.jpg")
closed_img = pygame.transform.scale(closed_img, (CELL_SIZE, CELL_SIZE))

positive_img = pygame.image.load("positive_reward.jpg")
positive_img = pygame.transform.scale(positive_img, (CELL_SIZE, CELL_SIZE))

negative_img = pygame.image.load("negative_reward.jpg")
negative_img = pygame.transform.scale(negative_img, (CELL_SIZE, CELL_SIZE))

slippery_img = pygame.image.load("slippery.jpeg")
slippery_img = pygame.transform.scale(slippery_img, (CELL_SIZE, CELL_SIZE))

wall_img = pygame.image.load("wall.jpg")
wall_img = pygame.transform.scale(wall_img, (CELL_SIZE, CELL_SIZE))

bandit_img = pygame.image.load("bandit.png")
bandit_img = pygame.transform.scale(bandit_img, (CELL_SIZE, CELL_SIZE))

# Game state
robot_pos = [0, 0]  # (row, col)
total_reward = 0
accumulated_rewards = 0  # For tracking if terminal should be open
steps = 0
game_over = False
game_won = False
terminal_opened = False  # Track if terminal has been opened

# Multi-armed bandit state
bandit_pulls = [0, 0, 0]  # Number of pulls for each machine
bandit_wins = [0, 0, 0]   # Number of wins for each machine
bandit_rewards = [0, 0, 0]  # Total rewards from each machine
current_bandit_reward = 0  # Current reward from bandit cell
bandit_remaining_pulls = BANDIT_MAX_PULLS  # Remaining pulls available
agent_in_bandit_cell = False  # Track if agent is currently in bandit cell
bandit_accumulated_reward = 0  # Accumulated reward while in bandit cell
current_bandit_epsilon = BANDIT_EPSILON  # Current bandit epsilon value
bandit_total_pulls = 0  # Total pulls made for epsilon decay tracking

# Menu state
game_mode = "menu"  # "menu", "play", "train"
agent_active = False
training_active = False

# Automatic play state
auto_play_active = False
last_step_time = 0
step_delay = 500  # 0.5 seconds in milliseconds

# Q-Learning state
q_table = {}  # Dictionary to store Q-values: {(state, action): q_value}
current_epsilon = EPSILON
episode_count = 0
training_episodes = 1000
episode_reward = 0
episode_steps = 0

# Training tracking
episode_rewards = []  # List to store rewards of all episodes
last_10_avg = 0  # Average of last 10 episodes
best_avg_score = float('-inf')  # Best average score seen
episodes_since_improvement = 0  # Episodes since last improvement

# Hardcoded slippery cell probabilities
# Each slippery cell has probabilities for UP, DOWN, LEFT, RIGHT
slippery_probabilities = {
    (7, 1): {'UP': 0.3, 'DOWN': 0.2, 'LEFT': 0.3, 'RIGHT': 0.2},
    (6, 3): {'UP': 0.3, 'DOWN': 0.2, 'LEFT': 0.1, 'RIGHT': 0.4},
    (2, 4): {'UP': 0.1, 'DOWN': 0.2, 'LEFT': 0.6, 'RIGHT': 0.1},
    (7, 5): {'UP': 0.0, 'DOWN': 0.3, 'LEFT': 0.2, 'RIGHT': 0.5},
    (7, 9): {'UP': 0.2, 'DOWN': 0.2, 'LEFT': 0.4, 'RIGHT': 0.2},
    (0, 5): {'UP': 0.3, 'DOWN': 0.2, 'LEFT': 0.2, 'RIGHT': 0.3},
    (1, 7): {'UP': 0.1, 'DOWN': 0.3, 'LEFT': 0.3, 'RIGHT': 0.3},
    (9, 8): {'UP': 0.2, 'DOWN': 0.3, 'LEFT': 0.2, 'RIGHT': 0.3}
}

# Wall positions (15 walls)
wall_positions = [
    (1, 1), (1, 2), (1, 3), (2, 1), (2, 2),
    (4, 0), (3, 4), (3, 5), (4, 3), (4, 4),
    (5, 5), (5, 6), (6, 5), (6, 6), (7, 7)
]

# Fixed positive reward positions and values
positive_reward_positions = [
    (7, 2, 8), (0, 7, 8),      
    (1, 5, 20), (2, 7, 20),    
    (8, 1, 10), (4, 6, 30),    
    (7, 6, 20), (6, 9, 40)     
]  # Format: (row, col, reward_value)

# Fixed negative reward positions and values
negative_reward_positions = [
    (0, 4, -30), (8, 4, -30),      
    (7, 8, -40), (3, 8, -20),      
    (4, 2, -20), (5, 7, -30),      
    (6, 1, -20), (7, 3, -10)       
]  # Format: (row, col, reward_value)

# Get random movement from slippery cell
def get_slippery_movement(current_pos):
    row, col = current_pos
    
    # Get probabilities for current cell
    if (row, col) in slippery_probabilities:
        probs = slippery_probabilities[(row, col)]
        
        # Get all possible directions
        directions = ['UP', 'DOWN', 'LEFT', 'RIGHT']
        probabilities = [probs[d] for d in directions]
        
        # Choose direction based on probabilities
        chosen_direction = random.choices(directions, weights=probabilities)[0]
        
        # Calculate new position based on chosen direction
        new_pos = [row, col]
        if chosen_direction == 'UP' and row > 0:
            new_pos[0] = row - 1
        elif chosen_direction == 'DOWN' and row < ROWS - 1:
            new_pos[0] = row + 1
        elif chosen_direction == 'LEFT' and col > 0:
            new_pos[1] = col - 1
        elif chosen_direction == 'RIGHT' and col < COLS - 1:
            new_pos[1] = col + 1
        
        return new_pos
    
    return current_pos

# Multi-armed bandit functions
def get_best_bandit_machine():
    """Get the machine with the highest win rate"""
    best_machine = 0
    best_rate = 0
    
    for i in range(BANDIT_MACHINES):
        if bandit_pulls[i] > 0:
            rate = bandit_wins[i] / bandit_pulls[i]
            if rate > best_rate:
                best_rate = rate
                best_machine = i
    
    return best_machine

def play_bandit_machine(machine_index):
    """Play a specific bandit machine and return reward"""
    global bandit_pulls, bandit_wins, bandit_rewards
    
    # Increment pulls
    bandit_pulls[machine_index] += 1
    
    # Check if win based on probability
    if random.random() < BANDIT_PROBABILITIES[machine_index]:
        # Win
        bandit_wins[machine_index] += 1
        bandit_rewards[machine_index] += 1
        return 1
    else:
        # Lose
        return 0

def play_bandit():
    """Play the bandit using epsilon-greedy algorithm - 4 pulls at once"""
    global current_bandit_reward, bandit_remaining_pulls, bandit_accumulated_reward, current_bandit_epsilon, bandit_total_pulls
    
    # Check if we have remaining pulls
    if bandit_remaining_pulls <= 0:
        return 0  # No more pulls available
    
    # Play 4 pulls at once (or remaining pulls if less than 4)
    pulls_this_turn = min(4, bandit_remaining_pulls)
    total_reward_this_turn = 0
    
    for _ in range(pulls_this_turn):
        # Epsilon-greedy decision
        if random.random() > current_bandit_epsilon:
            # Exploit: play best machine
            best_machine = get_best_bandit_machine()
            reward = play_bandit_machine(best_machine)
        else:
            # Explore: play random machine
            random_machine = random.randint(0, BANDIT_MACHINES - 1)
            reward = play_bandit_machine(random_machine)
        
        total_reward_this_turn += reward
        bandit_total_pulls += 1
        
        # Check for epsilon decay every 20 pulls
        if bandit_total_pulls % BANDIT_DECAY_INTERVAL == 0:
            current_bandit_epsilon *= BANDIT_EPSILON_DECAY
    
    # Decrease remaining pulls
    bandit_remaining_pulls -= pulls_this_turn
    
    # Accumulate reward while in bandit cell
    bandit_accumulated_reward += total_reward_this_turn
    current_bandit_reward += total_reward_this_turn
    
    return total_reward_this_turn

def reset_bandit():
    """Reset bandit state"""
    global bandit_pulls, bandit_wins, bandit_rewards, current_bandit_reward, bandit_remaining_pulls, agent_in_bandit_cell, bandit_accumulated_reward, current_bandit_epsilon, bandit_total_pulls
    bandit_pulls = [0, 0, 0]
    bandit_wins = [0, 0, 0]
    bandit_rewards = [0, 0, 0]
    current_bandit_reward = 0
    bandit_remaining_pulls = BANDIT_MAX_PULLS
    agent_in_bandit_cell = False
    bandit_accumulated_reward = 0
    current_bandit_epsilon = BANDIT_EPSILON
    bandit_total_pulls = 0

# Define reward grid
def create_reward_grid():
    # Create empty grid
    grid = [[0 for _ in range(COLS)] for _ in range(ROWS)]
    
    # Add terminal state (reward 1000) at position (8,5)
    terminal_pos = [8, 5]  # Changed from bottom right corner to (8,5)
    grid[terminal_pos[0]][terminal_pos[1]] = TERMINAL_REWARD
    
    # Add bandit cell at position (7,3) - reward will be calculated dynamically
    grid[BANDIT_POSITION[0]][BANDIT_POSITION[1]] = 0  # Placeholder, actual reward calculated when visited
    
    # Add fixed positive rewards
    for row, col, reward_value in positive_reward_positions:
        grid[row][col] = reward_value
    
    # Add fixed negative rewards
    for row, col, reward_value in negative_reward_positions:
        grid[row][col] = reward_value
    
    return grid

# Initialize reward grid
reward_grid = create_reward_grid()

# Create display grid (for showing original values)
display_grid = [[reward_grid[row][col] for col in range(COLS)] for row in range(ROWS)]

# Font for displaying text
font = pygame.font.Font(None, 36)
small_font = pygame.font.Font(None, 24)

# Button dimensions and positions
BUTTON_WIDTH = 200
BUTTON_HEIGHT = 50
BUTTON_MARGIN = 20

# Calculate button positions (centered in menu area)
menu_start_x = GRID_WIDTH + (MENU_WIDTH - BUTTON_WIDTH) // 2
train_button_y = 200
play_button_y = train_button_y + BUTTON_HEIGHT + BUTTON_MARGIN
close_button_y = play_button_y + BUTTON_HEIGHT + BUTTON_MARGIN

# Game loop
running = True
clock = pygame.time.Clock()

def draw_button(screen, x, y, width, height, text, color, hover_color, is_hovered=False):
    """Draw a button with hover effect"""
    button_color = hover_color if is_hovered else color
    pygame.draw.rect(screen, button_color, (x, y, width, height))
    pygame.draw.rect(screen, BLACK, (x, y, width, height), 2)
    
    text_surface = font.render(text, True, BLACK)
    text_rect = text_surface.get_rect(center=(x + width//2, y + height//2))
    screen.blit(text_surface, text_rect)

def is_button_clicked(mouse_pos, button_x, button_y, button_width, button_height):
    """Check if a button was clicked"""
    x, y = mouse_pos
    return button_x <= x <= button_x + button_width and button_y <= y <= button_y + button_height

def draw_bandit_menu(screen):
    """Draw the bandit menu panel"""
    # Draw bandit menu background
    bandit_menu_x = GRID_WIDTH + MENU_WIDTH
    bandit_menu_rect = pygame.Rect(bandit_menu_x, 0, BANDIT_MENU_WIDTH, HEIGHT)
    pygame.draw.rect(screen, WHITE, bandit_menu_rect)
    pygame.draw.rect(screen, BLACK, bandit_menu_rect, 2)
    
    # Draw title
    title_text = font.render("Bandit Results", True, BLACK)
    title_rect = title_text.get_rect(center=(bandit_menu_x + BANDIT_MENU_WIDTH//2, 50))
    screen.blit(title_text, title_rect)
    
    # Show bandit information
    bandit_start_y = 100
    
    # Show remaining pulls
    remaining_text = small_font.render(f"Pulls Remaining: {bandit_remaining_pulls}/{BANDIT_MAX_PULLS}", True, BLACK)
    remaining_rect = remaining_text.get_rect(center=(bandit_menu_x + BANDIT_MENU_WIDTH//2, bandit_start_y))
    screen.blit(remaining_text, remaining_rect)
    
    # Show total bandit reward
    total_bandit_text = small_font.render(f"Total Reward: {current_bandit_reward}", True, BLACK)
    total_bandit_rect = total_bandit_text.get_rect(center=(bandit_menu_x + BANDIT_MENU_WIDTH//2, bandit_start_y + 25))
    screen.blit(total_bandit_text, total_bandit_rect)
    
    # Show accumulated reward while in bandit cell
    if agent_in_bandit_cell:
        accumulated_text = small_font.render(f"Accumulated: {bandit_accumulated_reward}", True, GREEN)
        accumulated_rect = accumulated_text.get_rect(center=(bandit_menu_x + BANDIT_MENU_WIDTH//2, bandit_start_y + 50))
        screen.blit(accumulated_text, accumulated_rect)
    
    # Show current epsilon value
    epsilon_text = small_font.render(f"Epsilon: {current_bandit_epsilon:.3f}", True, BLACK)
    epsilon_rect = epsilon_text.get_rect(center=(bandit_menu_x + BANDIT_MENU_WIDTH//2, bandit_start_y + 75))
    screen.blit(epsilon_text, epsilon_rect)
    
    # Show individual machine statistics
    if sum(bandit_pulls) > 0:  # Only show if bandit has been used

        
        y_offset = bandit_start_y + 100
        for i in range(BANDIT_MACHINES):
            pulls = bandit_pulls[i]
            wins = bandit_wins[i]
            rewards = bandit_rewards[i]
            win_rate = (wins / pulls * 100) if pulls > 0 else 0
            
            # Color code based on win rate
            color = GREEN if win_rate > 50 else RED if win_rate < 30 else BLACK
            
            # Machine name
            machine_text = small_font.render(f"Machine {i+1}:", True, BLACK)
            machine_rect = machine_text.get_rect(center=(bandit_menu_x + BANDIT_MENU_WIDTH//2, y_offset))
            screen.blit(machine_text, machine_rect)
            
            # Statistics below the name
            stats_text = small_font.render(f"{pulls} pulls, {wins} wins", True, color)
            stats_rect = stats_text.get_rect(center=(bandit_menu_x + BANDIT_MENU_WIDTH//2, y_offset + 20))
            screen.blit(stats_text, stats_rect)
            
            rate_text = small_font.render(f"({win_rate:.1f}%), {rewards} pts", True, color)
            rate_rect = rate_text.get_rect(center=(bandit_menu_x + BANDIT_MENU_WIDTH//2, y_offset + 35))
            screen.blit(rate_text, rate_rect)
            
            y_offset += 55
        
        # Show best machine
        if sum(bandit_pulls) > 0:
            best_machine = get_best_bandit_machine()
            best_text = small_font.render(f"Best Machine: {best_machine + 1}", True, BLUE)
            best_rect = best_text.get_rect(center=(bandit_menu_x + BANDIT_MENU_WIDTH//2, y_offset + 10))
            screen.blit(best_text, best_rect)
    else:
        # Show instructions when bandit hasn't been used
        instruction_text = small_font.render("Visit the bandit cell", True, GRAY)
        instruction_rect = instruction_text.get_rect(center=(bandit_menu_x + BANDIT_MENU_WIDTH//2, bandit_start_y + 100))
        screen.blit(instruction_text, instruction_rect)
        
        instruction2_text = small_font.render("to see statistics", True, GRAY)
        instruction2_rect = instruction2_text.get_rect(center=(bandit_menu_x + BANDIT_MENU_WIDTH//2, bandit_start_y + 120))
        screen.blit(instruction2_text, instruction2_rect)

def draw_menu(screen):
    """Draw the menu panel"""
    # Draw menu background
    menu_rect = pygame.Rect(GRID_WIDTH, 0, MENU_WIDTH, HEIGHT)
    pygame.draw.rect(screen, WHITE, menu_rect)
    pygame.draw.rect(screen, BLACK, menu_rect, 2)
    
    # Draw title
    title_text = font.render("Escape Room", True, BLACK)
    title_rect = title_text.get_rect(center=(GRID_WIDTH + MENU_WIDTH//2, 50))
    screen.blit(title_text, title_rect)
    
    # Draw score and steps
    score_text = font.render(f"Score: {int(total_reward)}", True, BLACK)
    score_rect = score_text.get_rect(center=(GRID_WIDTH + MENU_WIDTH//2, 100))
    screen.blit(score_text, score_rect)
    
    steps_text = font.render(f"Steps: {steps}/100", True, BLACK)
    steps_rect = steps_text.get_rect(center=(GRID_WIDTH + MENU_WIDTH//2, 140))
    screen.blit(steps_text, steps_rect)
    
    # Show auto play status
    if auto_play_active:
        auto_play_text = small_font.render("AUTO PLAY ACTIVE", True, GREEN)
        auto_play_rect = auto_play_text.get_rect(center=(GRID_WIDTH + MENU_WIDTH//2, 160))
        screen.blit(auto_play_text, auto_play_rect)
    
    # Draw training information if training
    if training_active:
        epsilon_text = small_font.render(f"Epsilon: {current_epsilon:.3f}", True, BLACK)
        epsilon_rect = epsilon_text.get_rect(center=(GRID_WIDTH + MENU_WIDTH//2, 180))
        screen.blit(epsilon_text, epsilon_rect)
        
        # Episodes since improvement
        since_improvement_text = small_font.render(f"Since Improvement: {episodes_since_improvement}", True, BLACK)
        since_improvement_rect = since_improvement_text.get_rect(center=(GRID_WIDTH + MENU_WIDTH//2, close_button_y + BUTTON_HEIGHT + 90))
        screen.blit(since_improvement_text, since_improvement_rect)
        
        # Early stopping warning
        if episodes_since_improvement >= 80:  # Show warning when close to stopping (80+ episodes)
            warning_text = small_font.render("Early stopping soon!", True, RED)
            warning_rect = warning_text.get_rect(center=(GRID_WIDTH + MENU_WIDTH//2, close_button_y + BUTTON_HEIGHT + 110))
            screen.blit(warning_text, warning_rect)
    
    # Show training completion information when training is finished
    elif not training_active and episode_count > 0:
        # Show total episodes trained
        total_episodes_text = small_font.render(f"Training Complete!", True, GREEN)
        total_episodes_rect = total_episodes_text.get_rect(center=(GRID_WIDTH + MENU_WIDTH//2, close_button_y + BUTTON_HEIGHT + 30))
        screen.blit(total_episodes_text, total_episodes_rect)
        
        episodes_trained_text = small_font.render(f"Episodes Trained: {episode_count}", True, BLACK)
        episodes_trained_rect = episodes_trained_text.get_rect(center=(GRID_WIDTH + MENU_WIDTH//2, close_button_y + BUTTON_HEIGHT + 50))
        screen.blit(episodes_trained_text, episodes_trained_rect)
        


    # Get mouse position for hover effects
    mouse_pos = pygame.mouse.get_pos()
    
    # Draw buttons with hover effects
    train_hover = is_button_clicked(mouse_pos, menu_start_x, train_button_y, BUTTON_WIDTH, BUTTON_HEIGHT)
    play_hover = is_button_clicked(mouse_pos, menu_start_x, play_button_y, BUTTON_WIDTH, BUTTON_HEIGHT)
    close_hover = is_button_clicked(mouse_pos, menu_start_x, close_button_y, BUTTON_WIDTH, BUTTON_HEIGHT)
    
    # Change train button text based on training state
    train_button_text = "Stop Training" if training_active else "Train"
    train_button_color = RED if training_active else BLUE
    train_button_hover_color = DARK_RED if training_active else DARK_BLUE
    
    draw_button(screen, menu_start_x, train_button_y, BUTTON_WIDTH, BUTTON_HEIGHT, train_button_text, train_button_color, train_button_hover_color, train_hover)
    draw_button(screen, menu_start_x, play_button_y, BUTTON_WIDTH, BUTTON_HEIGHT, "Play", GREEN, DARK_GREEN, play_hover)
    draw_button(screen, menu_start_x, close_button_y, BUTTON_WIDTH, BUTTON_HEIGHT, "Close", RED, DARK_RED, close_hover)
    
    # Draw episode number and average score below buttons
    if training_active:
        # Episode number
        episode_num_text = small_font.render(f"Episode: {episode_count}/{training_episodes}", True, BLACK)
        episode_num_rect = episode_num_text.get_rect(center=(GRID_WIDTH + MENU_WIDTH//2, close_button_y + BUTTON_HEIGHT + 30))
        screen.blit(episode_num_text, episode_num_rect)
        
        # Average score of last 10 episodes
        avg_score_text = small_font.render(f"Last 10 Avg: {last_10_avg:.1f}", True, BLACK)
        avg_score_rect = avg_score_text.get_rect(center=(GRID_WIDTH + MENU_WIDTH//2, close_button_y + BUTTON_HEIGHT + 50))
        screen.blit(avg_score_text, avg_score_rect)
        
        # Best average score
        best_avg_text = small_font.render(f"Best Avg: {best_avg_score:.1f}", True, BLACK)
        best_avg_rect = best_avg_text.get_rect(center=(GRID_WIDTH + MENU_WIDTH//2, close_button_y + BUTTON_HEIGHT + 70))
        screen.blit(best_avg_text, best_avg_rect)
        
        # Episodes since improvement
        since_improvement_text = small_font.render(f"Since Improvement: {episodes_since_improvement}", True, BLACK)
        since_improvement_rect = since_improvement_text.get_rect(center=(GRID_WIDTH + MENU_WIDTH//2, close_button_y + BUTTON_HEIGHT + 90))
        screen.blit(since_improvement_text, since_improvement_rect)
        
        # Early stopping warning
        if episodes_since_improvement >= 80:  # Show warning when close to stopping (80+ episodes)
            warning_text = small_font.render("Early stopping soon!", True, RED)
            warning_rect = warning_text.get_rect(center=(GRID_WIDTH + MENU_WIDTH//2, close_button_y + BUTTON_HEIGHT + 110))
            screen.blit(warning_text, warning_rect)

def reset_game():
    """Reset the game state"""
    global robot_pos, total_reward, accumulated_rewards, steps, game_over, game_won, terminal_opened, reward_grid, display_grid
    robot_pos = [0, 0]
    total_reward = 0
    accumulated_rewards = 0
    steps = 0
    game_over = False
    game_won = False
    terminal_opened = False
    reward_grid = create_reward_grid()
    display_grid = [[reward_grid[row][col] for col in range(COLS)] for row in range(ROWS)]
    reset_bandit()  # Reset bandit state

def get_state():
    """Get current state as a tuple (row, col)"""
    return tuple(robot_pos)

def get_available_actions(state):
    """Get available actions for a given state"""
    row, col = state
    actions = []
    
    if row > 0 and (row-1, col) not in wall_positions:
        actions.append('UP')
    if row < ROWS-1 and (row+1, col) not in wall_positions:
        actions.append('DOWN')
    if col > 0 and (row, col-1) not in wall_positions:
        actions.append('LEFT')
    if col < COLS-1 and (row, col+1) not in wall_positions:
        actions.append('RIGHT')
    
    return actions

def get_q_value(state, action):
    """Get Q-value for a state-action pair"""
    return q_table.get((state, action), 0.0)

def set_q_value(state, action, value):
    """Set Q-value for a state-action pair"""
    q_table[(state, action)] = value

def choose_action(state, epsilon):
    """Choose action using epsilon-greedy policy"""
    available_actions = get_available_actions(state)
    
    if not available_actions:
        return None
    
    # Epsilon-greedy: random action with probability epsilon
    if random.random() < epsilon:
        return random.choice(available_actions)
    
    # Greedy: choose action with highest Q-value
    best_action = None
    best_q_value = float('-inf')
    
    for action in available_actions:
        q_value = get_q_value(state, action)
        if q_value > best_q_value:
            best_q_value = q_value
            best_action = action
    
    return best_action

def get_next_state(state, action):
    """Get next state after taking an action"""
    row, col = state
    
    # Check if current state is slippery
    if state in slippery_probabilities:
        # Use slippery movement logic
        probs = slippery_probabilities[state]
        directions = ['UP', 'DOWN', 'LEFT', 'RIGHT']
        probabilities = [probs[d] for d in directions]
        chosen_direction = random.choices(directions, weights=probabilities)[0]
        
        # Calculate new position based on chosen direction
        new_row, new_col = row, col
        if chosen_direction == 'UP' and row > 0:
            new_row = row - 1
        elif chosen_direction == 'DOWN' and row < ROWS - 1:
            new_row = row + 1
        elif chosen_direction == 'LEFT' and col > 0:
            new_col = col - 1
        elif chosen_direction == 'RIGHT' and col < COLS - 1:
            new_col = col + 1
        
        # Check if new position is a wall
        if (new_row, new_col) in wall_positions:
            return state  # Stay in place if wall
        
        return (new_row, new_col)
    else:
        # Normal movement
        new_row, new_col = row, col
        if action == 'UP' and row > 0:
            new_row = row - 1
        elif action == 'DOWN' and row < ROWS - 1:
            new_row = row + 1
        elif action == 'LEFT' and col > 0:
            new_col = col - 1
        elif action == 'RIGHT' and col < COLS - 1:
            new_col = col + 1
        
        # Check if new position is a wall
        if (new_row, new_col) in wall_positions:
            return state  # Stay in place if wall
        
        return (new_row, new_col)

def get_reward(state):
    """Get reward for current state"""
    row, col = state
    
    # Terminal state reward at position (8,5)
    if state == (8, 5):  # Changed from (ROWS-1, COLS-1) to (8,5)
        if total_reward >= 100:  # Terminal is open
            return TERMINAL_REWARD
        else:
            return 0  # Terminal is closed
    
    # Bandit cell reward at position (4,5)
    if state == BANDIT_POSITION:
        return current_bandit_reward
    
    # Regular reward
    return reward_grid[row][col]

def update_q_value(state, action, reward, next_state):
    """Update Q-value using Q-learning update rule"""
    current_q = get_q_value(state, action)
    
    # Get maximum Q-value for next state
    next_actions = get_available_actions(next_state)
    if next_actions:
        max_next_q = max(get_q_value(next_state, a) for a in next_actions)
    else:
        max_next_q = 0
    
    # Q-learning update rule: Q(s,a) ← Q(s,a) + α[r + γ*max_a' Q(s',a') - Q(s,a)]
    new_q = current_q + LEARNING_RATE * (reward + DISCOUNT_FACTOR * max_next_q - current_q)
    
    set_q_value(state, action, new_q)

def train_episode():
    """Train for one episode"""
    global robot_pos, total_reward, steps, game_over, game_won, episode_reward, episode_steps, agent_in_bandit_cell, bandit_accumulated_reward, accumulated_rewards
    
    # Reset episode
    robot_pos = [0, 0]
        total_reward = 0
        steps = 0
    game_over = False
    game_won = False
    episode_reward = 0
    episode_steps = 0
    
    # Reset reward grid for this episode
    global reward_grid, display_grid
    reward_grid = create_reward_grid()
    display_grid = [[reward_grid[row][col] for col in range(COLS)] for row in range(ROWS)]
    
    # Reset bandit for this episode
    reset_bandit()
    
    while not game_over and steps < 100:
        current_state = get_state()
        action = choose_action(current_state, current_epsilon)
        
        if action is None:
            break
        
        # Take action and get next state
        next_state = get_next_state(current_state, action)
        
        # Check if agent is in bandit cell and still has pulls remaining
        if agent_in_bandit_cell and bandit_remaining_pulls > 0:
            # Stay in bandit cell and play
            robot_pos = list(current_state)  # Don't move, stay in current position
        else:
            # Normal movement
            robot_pos = list(next_state)
        
        # Check if we're on the bandit cell
        if robot_pos == list(BANDIT_POSITION):
            if not agent_in_bandit_cell:
                # Just entered bandit cell
                agent_in_bandit_cell = True
                bandit_accumulated_reward = 0  # Reset accumulated reward
            
            # Play the bandit and accumulate reward
            bandit_reward = play_bandit()
            reward = 0  # No immediate reward, just accumulate
            
            # If we've used all pulls, allow movement out of bandit cell
            if bandit_remaining_pulls <= 0:
                # Add accumulated reward to total when leaving bandit cell
                total_reward += bandit_accumulated_reward
                episode_reward += bandit_accumulated_reward
                agent_in_bandit_cell = False
        elif agent_in_bandit_cell:
            # Still in bandit cell but moved to a different position - this shouldn't happen
            # Reset bandit state and continue
            agent_in_bandit_cell = False
            reward = get_reward(next_state)
            episode_reward += reward
            if reward != 0:
                total_reward += reward
        else:
            # Get reward for other cells
            reward = get_reward(next_state)
            episode_reward += reward
            if reward != 0:
                total_reward += reward
        
        # Update Q-value
        update_q_value(current_state, action, reward, next_state)
        
        # Update game state
        # Only increment steps if not in bandit cell
        if not agent_in_bandit_cell:
            steps += 1
            episode_steps = steps
        
        # Apply discount to rewards (from step 2 onwards)
        if steps > 1:
            for row in range(ROWS):
                for col in range(COLS):
                    if reward_grid[row][col] != 0:
                        reward_grid[row][col] *= DISCOUNT_FACTOR
        
        # Check terminal state
        if next_state == (8, 5):  # Changed from (ROWS-1, COLS-1) to (8,5)
            if total_reward >= 100:
                game_over = True
                game_won = True
            else:
                # Terminal is closed, continue
                pass
    
    # Episode finished
    if steps >= 100:
        game_over = True
        episode_reward -= 1000  # Penalty for running out of steps
    
    return episode_reward, episode_steps, game_won

def get_best_action(state):
    """Get the best action based on learned Q-values (no exploration)"""
    available_actions = get_available_actions(state)
    
    if not available_actions:
        return None
    
    # Choose action with highest Q-value
    best_action = None
    best_q_value = float('-inf')
    
    for action in available_actions:
        q_value = get_q_value(state, action)
        if q_value > best_q_value:
            best_q_value = q_value
            best_action = action
    
    return best_action

def auto_play_step():
    """Execute one step of automatic play"""
    global robot_pos, total_reward, steps, game_over, game_won, last_step_time, agent_in_bandit_cell, bandit_accumulated_reward, accumulated_rewards
    
    current_state = get_state()
    action = get_best_action(current_state)
    
    if action is None:
        return False  # No valid actions
    
    # Take action and get next state
    next_state = get_next_state(current_state, action)
    
    # Check if agent is in bandit cell and still has pulls remaining
    if agent_in_bandit_cell and bandit_remaining_pulls > 0:
        # Stay in bandit cell and play
        robot_pos = list(current_state)  # Don't move, stay in current position
    else:
        # Normal movement
        robot_pos = list(next_state)
    
    # Check if we're on the bandit cell
    if robot_pos == list(BANDIT_POSITION):
        if not agent_in_bandit_cell:
            # Just entered bandit cell
            agent_in_bandit_cell = True
            bandit_accumulated_reward = 0  # Reset accumulated reward
        
        # Play the bandit and accumulate reward
        bandit_reward = play_bandit()
        reward = 0  # No immediate reward, just accumulate
        
        # If we've used all pulls, allow movement out of bandit cell
        if bandit_remaining_pulls <= 0:
            # Add accumulated reward to total when leaving bandit cell
            total_reward += bandit_accumulated_reward
            accumulated_rewards += bandit_accumulated_reward
            agent_in_bandit_cell = False
    elif agent_in_bandit_cell:
        # Still in bandit cell but moved to a different position - this shouldn't happen
        # Reset bandit state and continue
        agent_in_bandit_cell = False
        reward = get_reward(next_state)
        if reward != 0:
            total_reward += reward
    else:
        # Get reward for other cells
        reward = get_reward(next_state)
        if reward != 0:
            total_reward += reward
    
    # Update game state
    # Only increment steps if not in bandit cell
    if not agent_in_bandit_cell:
        steps += 1
    
    # Apply discount to rewards (from step 2 onwards)
    if steps > 1:
        for row in range(ROWS):
            for col in range(COLS):
                if reward_grid[row][col] != 0:
                    reward_grid[row][col] *= DISCOUNT_FACTOR
    
    # Check terminal state
    if next_state == (8, 5):  # Changed from (ROWS-1, COLS-1) to (8,5)
        if total_reward >= 100:
            game_over = True
            game_won = True
        else:
            # Terminal is closed, continue
            pass
    
    # Check for step limit
    if steps >= 100:
        game_over = True
        total_reward -= 2000  # Changed penalty from -1000 to -2000
    
    return True  # Step completed successfully

while running:
    screen.fill(WHITE)

    # Draw grid and rewards (only in grid area)
    for row in range(ROWS):
        for col in range(COLS):
            rect = pygame.Rect(col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(screen, GRAY, rect, 1)
            
            # Check if this is a wall cell
            if (row, col) in wall_positions:
                screen.blit(wall_img, (col * CELL_SIZE, row * CELL_SIZE))
            else:
                # Draw reward cells
                reward = reward_grid[row][col]
                display_value = display_grid[row][col]  # Use original value for display
                
                # Check if this is the terminal position
                is_terminal_position = (row == 8 and col == 5)  # Changed from (row == ROWS-1 and col == COLS-1) to (8,5)
                
                if is_terminal_position:  # Terminal state
                    # Check if terminal is open or closed based on total rewards
                    if total_reward >= 100:
                        screen.blit(terminal_img, (col * CELL_SIZE, row * CELL_SIZE))
                    else:
                        screen.blit(closed_img, (col * CELL_SIZE, row * CELL_SIZE))
                elif reward > 0:  # Positive reward
                    screen.blit(positive_img, (col * CELL_SIZE, row * CELL_SIZE))
                    # Draw original reward value (not discounted)
                    text = font.render(str(int(display_value)), True, BLACK)
                    text_rect = text.get_rect(center=(col * CELL_SIZE + CELL_SIZE//2, row * CELL_SIZE + CELL_SIZE//2))
                    screen.blit(text, text_rect)
                elif reward < 0:  # Negative reward
                    screen.blit(negative_img, (col * CELL_SIZE, row * CELL_SIZE))
                    # Draw original reward value (not discounted)
                    text = font.render(str(int(display_value)), True, BLACK)
                    text_rect = text.get_rect(center=(col * CELL_SIZE + CELL_SIZE//2, row * CELL_SIZE + CELL_SIZE//2))
                    screen.blit(text, text_rect)
                elif (row, col) in slippery_probabilities:  # Slippery cell
                    screen.blit(slippery_img, (col * CELL_SIZE, row * CELL_SIZE))
                elif (row, col) == BANDIT_POSITION:  # Bandit cell
                    screen.blit(bandit_img, (col * CELL_SIZE, row * CELL_SIZE))

    # Draw robot (only if in play mode)
    if game_mode == "play":
        screen.blit(robot_img, (robot_pos[1] * CELL_SIZE, robot_pos[0] * CELL_SIZE))

    # Draw menu
    draw_menu(screen)
    
    # Draw bandit menu
    draw_bandit_menu(screen)

    # Draw game over message (only in play mode)
    if game_mode == "play" and game_over:
        if game_won:
            message = "Game Won! You reached the terminal state!"
        else:
            message = "Game Over! You ran out of steps!"
        game_over_text = font.render(message, True, BLACK)
        text_rect = game_over_text.get_rect(center=(GRID_WIDTH//2, HEIGHT//2))
        screen.blit(game_over_text, text_rect)

    # Event handling
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:  # Left click
                mouse_pos = event.pos
                
                # Check button clicks
                if is_button_clicked(mouse_pos, menu_start_x, train_button_y, BUTTON_WIDTH, BUTTON_HEIGHT):
                    # Train button - toggle training
                    if training_active:
                        # Stop training
                        training_active = False
                        game_mode = "menu"
                    else:
                        # Start training
                        training_active = True
                        game_mode = "train"
                        episode_count = 0
                        current_epsilon = EPSILON
                        q_table.clear()  # Clear previous Q-table
                        episode_rewards = []  # Clear episode rewards
                        last_10_avg = 0
                        best_avg_score = float('-inf')
                        episodes_since_improvement = 0
                elif is_button_clicked(mouse_pos, menu_start_x, play_button_y, BUTTON_WIDTH, BUTTON_HEIGHT):
                    # Play button - start the game
                    game_mode = "play"
                    training_active = False
                    auto_play_active = True
                    last_step_time = pygame.time.get_ticks()
                    reset_game()
                elif is_button_clicked(mouse_pos, menu_start_x, close_button_y, BUTTON_WIDTH, BUTTON_HEIGHT):
                    # Close button - exit the game
                    running = False

    # Key press (only if in play mode and game is not over and not in auto play)
    if game_mode == "play" and not game_over and not auto_play_active:
        keys = pygame.key.get_pressed()
        moved = False
        intended_direction = None
        
        if keys[pygame.K_UP] and robot_pos[0] > 0:
            intended_direction = 'UP'
            moved = True
        elif keys[pygame.K_DOWN] and robot_pos[0] < ROWS - 1:
            intended_direction = 'DOWN'
            moved = True
        elif keys[pygame.K_LEFT] and robot_pos[1] > 0:
            intended_direction = 'LEFT'
            moved = True
        elif keys[pygame.K_RIGHT] and robot_pos[1] < COLS - 1:
            intended_direction = 'RIGHT'
            moved = True
        
        # Handle movement and rewards
        if moved:
            # Calculate intended new position
            intended_new_pos = [robot_pos[0], robot_pos[1]]
            if intended_direction == 'UP':
                intended_new_pos[0] = robot_pos[0] - 1
            elif intended_direction == 'DOWN':
                intended_new_pos[0] = robot_pos[0] + 1
            elif intended_direction == 'LEFT':
                intended_new_pos[1] = robot_pos[1] - 1
            elif intended_direction == 'RIGHT':
                intended_new_pos[1] = robot_pos[1] + 1
            
            # Check if intended position is a wall
            if (intended_new_pos[0], intended_new_pos[1]) in wall_positions:
                moved = False  # Prevent movement into wall
            
            # Check if agent is in bandit cell and still has pulls remaining
            if agent_in_bandit_cell and bandit_remaining_pulls > 0:
                moved = False  # Prevent movement out of bandit cell while pulls remain
            
            if moved:
                # Only increment steps if not in bandit cell
                if not agent_in_bandit_cell:
            steps += 1
                
                # Check if we're on a slippery cell when trying to move
                if (robot_pos[0], robot_pos[1]) in slippery_probabilities:
                    # Get random movement from slippery cell instead of intended direction
                    new_pos = get_slippery_movement(robot_pos)
                    # Check if slippery movement would result in hitting a wall
                    if (new_pos[0], new_pos[1]) not in wall_positions:
                        robot_pos = new_pos
                    # If slippery movement would hit wall, stay in place
                else:
                    # Normal movement - move in intended direction
                    robot_pos = intended_new_pos
                
                # Apply discount factor to all rewards on the grid (only from step 2 onwards)
                if steps > 1:
                    for row in range(ROWS):
                        for col in range(COLS):
                            if reward_grid[row][col] != 0:
                                reward_grid[row][col] *= DISCOUNT_FACTOR
                
                # Check if we're on the bandit cell
                if robot_pos == list(BANDIT_POSITION):
                    if not agent_in_bandit_cell:
                        # Just entered bandit cell
                        agent_in_bandit_cell = True
                        bandit_accumulated_reward = 0  # Reset accumulated reward
                    
                    # Play the bandit and accumulate reward
                    bandit_reward = play_bandit()
                    current_reward = 0  # No immediate reward, just accumulate
                    
                    # If we've used all pulls, allow movement out of bandit cell
                    if bandit_remaining_pulls <= 0:
                        # Add accumulated reward to total when leaving bandit cell
                        total_reward += bandit_accumulated_reward
                        accumulated_rewards += bandit_accumulated_reward
                        agent_in_bandit_cell = False
                elif agent_in_bandit_cell:
                    # Still in bandit cell but moved to a different position - this shouldn't happen
                    # Reset bandit state and continue
                    agent_in_bandit_cell = False
                    current_reward = reward_grid[robot_pos[0]][robot_pos[1]]
                    
                    # Handle normal rewards for the new cell
                    if current_reward != 0:
                        total_reward += current_reward
                        if current_reward > 0 and current_reward != TERMINAL_REWARD:
                            accumulated_rewards += current_reward
                # Check if we're on the terminal state
                elif robot_pos == [8, 5]:  # Changed from [ROWS-1, COLS-1] to [8,5]
                    if total_reward >= 100:
                        # Terminal is open - calculate discounted reward and end game
                        discounted_terminal_reward = TERMINAL_REWARD * (DISCOUNT_FACTOR ** (steps - 1))  # Apply discount from step 2
                        total_reward += discounted_terminal_reward
                        game_over = True
                        game_won = True
                    else:
                        # Terminal is closed - no reward
                        current_reward = 0
                else:
                    # Not on terminal state - handle normal rewards
                    current_reward = reward_grid[robot_pos[0]][robot_pos[1]]
                    if current_reward != 0:
                        total_reward += current_reward
                        
                        # Only add to accumulated rewards if it's a positive reward (not terminal)
                        if current_reward > 0 and current_reward != TERMINAL_REWARD:
                            accumulated_rewards += current_reward
                
                # Check for step limit
                if steps >= 100:
                    game_over = True
                    total_reward -= 2000  # Changed penalty from -1000 to -2000

    # Training logic
    if training_active and episode_count < training_episodes:
        # Train one episode
        episode_reward, episode_steps, episode_won = train_episode()
        episode_count += 1
        
        # Store episode reward
        episode_rewards.append(episode_reward)
        
        # Calculate average of last 10 episodes
        if len(episode_rewards) >= 10:
            last_10_avg = sum(episode_rewards[-10:]) / 10
        else:
            last_10_avg = sum(episode_rewards) / len(episode_rewards) if episode_rewards else 0
        
        # Check for improvement and early stopping
        if last_10_avg > best_avg_score:
            best_avg_score = last_10_avg
            episodes_since_improvement = 0
        else:
            episodes_since_improvement += 1
        
        # Dynamic epsilon reduction when reaching positive average
        if last_10_avg > 0 and current_epsilon > MIN_EPSILON:
            current_epsilon *= EPSILON_REDUCTION  # Reduce epsilon by 50% when reaching positive average
            current_epsilon = max(MIN_EPSILON, current_epsilon)
        
        # Early stopping: if no improvement in last 100 episodes
        if episodes_since_improvement >= 100 and episode_count >= 110:  # Need at least 110 episodes to have 10 for average
            training_active = False
            game_mode = "menu"
        
      
        # Decay epsilon
        current_epsilon = max(MIN_EPSILON, current_epsilon * EPSILON_DECAY)
        
        # Update display every 10 episodes for performance
        if episode_count % 10 == 0:
            pygame.display.flip()
            clock.tick(60)  # Faster training

    # Automatic play logic
    if auto_play_active and game_mode == "play" and not game_over:
        current_time = pygame.time.get_ticks()
        if current_time - last_step_time >= step_delay:
            # Execute one step of automatic play
            step_success = auto_play_step()
            last_step_time = current_time
            
            # If step failed or game is over, stop auto play
            if not step_success or game_over:
                auto_play_active = False

    pygame.display.flip()
    clock.tick(10)

pygame.quit()
