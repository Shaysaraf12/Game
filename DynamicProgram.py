import pygame
import random
import numpy as np

# Initialize Pygame
pygame.init()

# Grid settings
ROWS, COLS = 10, 10
CELL_SIZE = 60
INFO_WIDTH = 300
WIDTH, HEIGHT = COLS * CELL_SIZE, ROWS * CELL_SIZE
screen = pygame.display.set_mode((WIDTH + INFO_WIDTH, HEIGHT))
pygame.display.set_caption("Escape Room - Dynamic Programming")

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)
YELLOW = (255, 255, 0)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
GREEN = (0, 255, 0)

# Load images
def load_image(name):
    try:
        img = pygame.image.load(name)
        return pygame.transform.scale(img, (CELL_SIZE, CELL_SIZE))
    except Exception as e:
        print(f"[ERROR] Could not load image '{name}': {e}")
        # Return a colored placeholder surface (red) so it's visible
        surf = pygame.Surface((CELL_SIZE, CELL_SIZE))
        surf.fill((255, 0, 0))
        return surf

robot_img = load_image("BennyProject/BennyProject/robot.jpg")
reward_img = load_image("BennyProject/BennyProject/Reward.png")
slippery_img = load_image("BennyProject/BennyProject/slippery.jpg")
slippery_red_img = load_image("BennyProject/BennyProject/sliperyred.png")  # Add red slippery image
fire_img = load_image("BennyProject/BennyProject/fire.jpg")
saver_img = load_image("BennyProject/BennyProject/saver.jpg")
goal_img = load_image("BennyProject/BennyProject/goal.jpg")  # Add goal image

# Game state
robot_pos = [0, 0]
goal_pos = [9, 9]
discount_factor = 0.9
max_steps = 50
current_reward = 0
total_reward = 0
game_over = False
message = ""
message_timer = 120
steps = 0
is_paused = False  # Add pause state
reward_visit_counts = {}  # Track number of visits to reward cells

# Directions: up, right, down, left
directions = [(-1, 0), (0, 1), (1, 0), (0, -1)]
V = {}
policy = {}

for row in range(ROWS):
    for col in range(COLS):
        V[(row, col)] = 0.0
        policy[(row, col)] = random.randint(0, 3)

# Set initial values
V[tuple(goal_pos)] = 0  # Goal cell has value 0
V[(goal_pos[0], goal_pos[1]-1)] = 1000  # Cell to the left of goal has value 1000

def generate_random_positions(count):
    positions = []
    while len(positions) < count:
        pos = [random.randint(0, ROWS - 1), random.randint(0, COLS - 1)]
        if pos not in positions and pos != [0, 0] and pos != goal_pos:
            positions.append(pos)
    return positions

reward_cells = generate_random_positions(3)  # Total of 4 reward cells

# Add fixed special slippery cell above goal and saver cell above it
special_slippery_pos = [goal_pos[0] - 1, goal_pos[1]]  # Position above goal
special_saver_pos = [special_slippery_pos[0] - 1, special_slippery_pos[1]]  # Position above special slippery
special_fire_pos = [special_slippery_pos[0], special_slippery_pos[1] - 1]  # Position to the left of special slippery

# Generate random positions for slippery cells (excluding special slippery)
slippery_cells = [special_slippery_pos]  # Start with special slippery
while len(slippery_cells) < 6:  # Total of 6 slippery cells (1 special + 5 regular)
    pos = [random.randint(0, ROWS-1), random.randint(0, COLS-1)]
    if pos not in slippery_cells and pos != goal_pos and pos != special_saver_pos and pos != special_fire_pos:
        slippery_cells.append(pos)

saver_cells = [special_saver_pos]  # Only one saver cell - above the special slippery

# Generate random positions for fire cells (including special fire)
fire_cells = [special_fire_pos]  # Start with special fire
while len(fire_cells) < 3:  # Total of 3 fire cells
    pos = [random.randint(0, ROWS-1), random.randint(0, COLS-1)]
    if pos not in fire_cells and pos not in slippery_cells and pos != goal_pos and pos != special_saver_pos:
        fire_cells.append(pos)

def get_reward(pos):
    if pos == goal_pos:
        return 1000
    elif pos in reward_cells:
        # Check if this reward cell has been visited 3 or more times
        if reward_visit_counts.get(tuple(pos), 0) >= 3:
            return 0  # No reward after 3 visits
        return 50
    elif pos in fire_cells:
        return -20  # Fixed penalty for fire
    elif pos in saver_cells:
        return 50  # Fixed reward of 50 for saver
    return 0

def get_next_state(pos, action):
    dr, dc = directions[action]
    r, c = pos[0] + dr, pos[1] + dc
    if 0 <= r < ROWS and 0 <= c < COLS:
        # Check if the next state is a reward cell that has been visited 3 times
        next_pos = [r, c]
        if next_pos in reward_cells and reward_visit_counts.get(tuple(next_pos), 0) >= 3:
            return pos  # Stay in current position if next cell is a fully visited reward cell
        return next_pos
    return pos

def get_random_adjacent_cell(pos):
    # Get all valid adjacent cells
    valid_moves = []
    for dx, dy in directions:
        new_pos = [pos[0] + dx, pos[1] + dy]
        if 0 <= new_pos[0] < ROWS and 0 <= new_pos[1] < COLS:
            valid_moves.append(new_pos)
    # Always return a different position
    if valid_moves:
        return random.choice(valid_moves)
    return pos  # Fallback, but this should never happen

def policy_evaluation():
    theta = 0.0001  # More precise convergence
    while True:
        delta = 0
        for row in range(ROWS):
            for col in range(COLS):
                state = (row, col)
                if list(state) == goal_pos:
                    V[state] = 0  # Goal cell has value 0
                    continue
                
                # Set value 1000 for the cell to the left of goal
                if [row, col] == [goal_pos[0], goal_pos[1]-1]:
                    V[state] = 1000
                    continue
                
                # If this is a reward cell that has been visited 3 times, set its value to 0
                if [row, col] in reward_cells and reward_visit_counts.get(state, 0) >= 3:
                    V[state] = 0
                    continue
                    
                v = V[state]
                action = policy[state]
                intended = get_next_state(list(state), action)
                others = [get_next_state(list(state), a) for a in range(4) if a != action]
                
                # Bellman equation implementation with penalty for staying in place
                intended_reward = get_reward(intended)
                if intended == list(state):  # If action leads to same state
                    intended_reward -= 5  # Penalty for staying in place
                intended_value = intended_reward + (discount_factor * V[tuple(intended)])
                
                others_rewards = [get_reward(s) for s in others]
                others_values = [r + (discount_factor * V[tuple(s)]) for r, s in zip(others_rewards, others)]
                others_value = sum(others_values) / 3
                
                # Regular slippery cell
                if state in slippery_cells:
                    value = 0.6 * intended_value + 0.4 * others_value  # 60% intended, 40% others
                # Special slippery cell
                elif state == special_slippery_pos:
                    up = (state[0] - 1, state[1])
                    left = (state[0], state[1] - 1)
                    down = (state[0] + 1, state[1])
                    up_value = get_reward(up) + (discount_factor * V[tuple(up)])
                    left_value = get_reward(left) + (discount_factor * V[tuple(left)])
                    down_value = get_reward(down) + (discount_factor * V[tuple(down)])
                    value = 0.1 * up_value + 0.45 * left_value + 0.45 * down_value  # 10% up, 45% left, 45% down
                else:
                    value = intended_value
                
                V[state] = value
                delta = max(delta, abs(v - V[state]))
        
        if delta < theta:
            break

def policy_improvement():
    stable = True
    for row in range(ROWS):
        for col in range(COLS):
            state = (row, col)
            if list(state) == goal_pos:
                continue

            # If this is a reward cell that has been visited 3 times, skip it
            if [row, col] in reward_cells and reward_visit_counts.get(state, 0) >= 3:
                continue

            old_action = policy[state]
            action_values = []
            
            for a in range(4):
                intended = get_next_state(list(state), a)
                others = [get_next_state(list(state), o) for o in range(4) if o != a]
                
                # Bellman equation for each action with penalty for staying in place
                intended_reward = get_reward(intended)
                if intended == list(state):  # If action leads to same state
                    intended_reward -= 5  # Penalty for staying in place
                intended_value = intended_reward + (discount_factor * V[tuple(intended)])
                
                others_rewards = [get_reward(s) for s in others]
                others_values = [r + (discount_factor * V[tuple(s)]) for r, s in zip(others_rewards, others)]
                others_value = sum(others_values) / 3
                
                value = 0.8 * intended_value + 0.2 * others_value
                action_values.append(value)
            
            best_action = int(np.argmax(action_values))
            policy[state] = best_action
            if best_action != old_action:
                stable = False
    
    return stable

def run_policy_iteration(max_iter=100):
    print("Starting policy iteration with discount factor:", discount_factor)
    for i in range(max_iter):
        policy_evaluation()
        if policy_improvement():
            print(f"Policy converged after {i+1} iterations")
            break
        if i == max_iter - 1:
            print("Reached maximum iterations without convergence")

def simulate_agent():
    global robot_pos, current_reward, total_reward, game_over, message, message_timer, steps
    robot_pos = [0, 0]
    steps = 0
    path = [robot_pos[:]]
    rewards = [0]  # Start with 0 reward
    current_reward = 0
    total_reward = 0
    game_over = False
    message = ""
    message_timer = 120
    visited_reward_cells = set()
    visited_saver_cells = set()  # Track visited saver cells
    reward_visit_counts.clear()  # Reset reward visit counts

    while robot_pos != goal_pos and steps < max_steps:
        # Greedy action: choose the action that leads to the neighbor with the highest V
        best_value = -float('inf')
        best_action = 0
        for a in range(4):
            next_pos = get_next_state(robot_pos, a)
            value = V[tuple(next_pos)]
            if value > best_value:
                best_value = value
                best_action = a
        action = best_action
        # Check next position
        next_pos = get_next_state(robot_pos, action)
        # Always move the robot
        if robot_pos in slippery_cells:
            if random.random() < 0.6:
                if next_pos != robot_pos:
                    robot_pos = next_pos
                else:
                    robot_pos = get_random_adjacent_cell(robot_pos)
            else:
                robot_pos = get_random_adjacent_cell(robot_pos)
        elif robot_pos == special_slippery_pos:
            r = random.random()
            if r < 0.1:
                robot_pos = (robot_pos[0] - 1, robot_pos[1])
            elif r < 0.55:
                robot_pos = (robot_pos[0], robot_pos[1] - 1)
            else:
                robot_pos = (robot_pos[0] + 1, robot_pos[1])
        else:
            if next_pos != robot_pos:
                robot_pos = next_pos
            else:
                robot_pos = get_random_adjacent_cell(robot_pos)
        steps += 1
        # Update reward visit count if we're on a reward cell
        if robot_pos in reward_cells:
            reward_visit_counts[tuple(robot_pos)] = reward_visit_counts.get(tuple(robot_pos), 0) + 1
        # Get base reward and apply discount factor
        base_reward = get_reward(robot_pos)
        if robot_pos in saver_cells and tuple(robot_pos) not in visited_saver_cells:
            current_reward = base_reward
            visited_saver_cells.add(tuple(robot_pos))
        elif robot_pos in fire_cells:
            current_reward = base_reward
        else:
            current_reward = base_reward * (discount_factor ** steps)
        total_reward += current_reward
        rewards.append(current_reward)
        path.append(robot_pos[:])
        next_pos = get_next_state(robot_pos, policy[tuple(robot_pos)])
        # Check if the agent has reached the goal
        if robot_pos == goal_pos:
            if total_reward < 50:
                message = "Not enough points! Keep trying!"
            else:
                message = "Congratulations! Level Complete!"
            message_timer = 120
            game_over = True
            break
        if robot_pos == goal_pos:
            message = "Congratulations! Level Complete!"
            message_timer = 120
            game_over = True
        elif steps >= max_steps:
            penalty = -1000
            total_reward += penalty
            rewards[-1] = penalty
            message = "GAME OVER – You took too many steps!"
            message_timer = 120
            game_over = True
    return path, rewards

def draw_grid():
    for row in range(ROWS):
        for col in range(COLS):
            rect = pygame.Rect(col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(screen, GRAY, rect, 1)
            pos = [row, col]
            if pos == goal_pos:
                screen.blit(goal_img, (col * CELL_SIZE, row * CELL_SIZE))
            elif pos in reward_cells:
                screen.blit(reward_img, (col * CELL_SIZE, row * CELL_SIZE))
            elif pos == special_slippery_pos:
                screen.blit(slippery_red_img, (col * CELL_SIZE, row * CELL_SIZE))
            elif pos in slippery_cells:
                screen.blit(slippery_img, (col * CELL_SIZE, row * CELL_SIZE))
            elif pos in fire_cells:
                screen.blit(fire_img, (col * CELL_SIZE, row * CELL_SIZE))
            elif pos in saver_cells:
                screen.blit(saver_img, (col * CELL_SIZE, row * CELL_SIZE))

            font = pygame.font.Font(None, 18)
            val = font.render(f"{V[(row, col)]:.1f}", True, BLACK)
            screen.blit(val, (col * CELL_SIZE + 2, row * CELL_SIZE + 2))

def draw_robot(pos):
    # Draw the robot image at the robot's position
    screen.blit(robot_img, (pos[1] * CELL_SIZE, pos[0] * CELL_SIZE))

# --- Menu constants ---
# Modern button constants and fonts (add after color definitions)
BUTTON_WIDTH = 260
BUTTON_HEIGHT = 50
BUTTON_MARGIN = 20
BUTTON_COLORS = {
    'train': ((0, 100, 200), (0, 70, 140)),
    'play': ((0, 150, 0), (0, 100, 0)),
    'close': ((200, 0, 0), (150, 0, 0)),
    'next': ((255, 140, 0), (200, 100, 0)),
}
font = pygame.font.SysFont('Arial', 24, bold=True)
small_font = pygame.font.SysFont('Arial', 16)
menu_start_x = COLS * CELL_SIZE + (300 - BUTTON_WIDTH) // 2
train_button_y = 200
play_button_y = train_button_y + BUTTON_HEIGHT + BUTTON_MARGIN
next_room_button_y = play_button_y + BUTTON_HEIGHT + BUTTON_MARGIN

# --- Menu state ---
menu_mode = "menu"  # "menu", "train", "play"
training_active = False
current_episode = 0
train_episodes = 1000
last_10_avg = 0
best_avg_score = float('-inf')
training_complete_message = ""

# --- At the top, after policy initialization ---
# At start, show V for random policy
run_policy_iteration_done = False

# Add a variable to track training completion message
training_complete_message = ""

def run_policy_iteration_and_update():
    global run_policy_iteration_done, training_complete_message
    run_policy_iteration()
    run_policy_iteration_done = True
    training_complete_message = "Training complete! Optimal policy found."
    # לחשב שוב את V לפי המדיניות האופטימלית
    policy_evaluation()

# --- Draw menu and buttons ---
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
    text_surface = font.render(text, True, (255,255,255))
    text_shadow = font.render(text, True, (0,0,0))
    text_rect = text_surface.get_rect(center=(x + width//2, y + height//2))
    screen.blit(text_shadow, text_rect.move(2,2))
    screen.blit(text_surface, text_rect)

def draw_menu():
    # Draw menu background
    pygame.draw.rect(screen, WHITE, (COLS * CELL_SIZE, 0, INFO_WIDTH, HEIGHT))
    pygame.draw.line(screen, BLACK, (COLS * CELL_SIZE, 0), (COLS * CELL_SIZE, HEIGHT), 2)
    # Draw episode/score/steps
    font_episode = pygame.font.SysFont('Arial', 32, bold=True)
    episode_text = font_episode.render(f"Episode: {current_episode}", True, BLACK)
    screen.blit(episode_text, (COLS * CELL_SIZE + 20, 50))
    font_main = pygame.font.SysFont('Arial', 26)
    score_text = font_main.render(f"Score: {int(total_reward)}", True, BLACK)
    steps_text = font_main.render(f"Steps: {steps}", True, BLACK)
    screen.blit(score_text, (COLS * CELL_SIZE + 20, 85))
    screen.blit(steps_text, (COLS * CELL_SIZE + 20, 115))
    # Draw modern buttons with hover effects
    mouse_pos = pygame.mouse.get_pos()
    def is_button_hover(x, y):
        return x <= mouse_pos[0] <= x + BUTTON_WIDTH and y <= mouse_pos[1] <= y + BUTTON_HEIGHT
    train_hover = is_button_hover(menu_start_x, train_button_y)
    play_hover = is_button_hover(menu_start_x, play_button_y)
    next_room_hover = is_button_hover(menu_start_x, next_room_button_y)
    draw_modern_button(screen, menu_start_x, train_button_y, BUTTON_WIDTH, BUTTON_HEIGHT, "Train", *BUTTON_COLORS['train'], train_hover)
    draw_modern_button(screen, menu_start_x, play_button_y, BUTTON_WIDTH, BUTTON_HEIGHT, "Play", *BUTTON_COLORS['play'], play_hover)
    draw_modern_button(screen, menu_start_x, next_room_button_y, BUTTON_WIDTH, BUTTON_HEIGHT, "Next Room", *BUTTON_COLORS['next'], next_room_hover)
    # Show training info at the bottom if in TRAIN mode
    if training_active or menu_mode == "train":
        font_small = pygame.font.SysFont('Arial', 20)
        base_y = HEIGHT - 120
        epsilon_text = font_small.render(f"Discount: {discount_factor:.3f}", True, BLACK)
        episode_text = font_small.render(f"Episode: {current_episode}/{train_episodes}", True, BLACK)
        avg_score_text = font_small.render(f"Last 10 Avg: {last_10_avg:.1f}", True, BLACK)
        best_avg_text = font_small.render(f"Best Avg: {best_avg_score:.1f}", True, BLACK)
        screen.blit(epsilon_text, (COLS * CELL_SIZE + 20, base_y))
        screen.blit(episode_text, (COLS * CELL_SIZE + 20, base_y + 20))
        screen.blit(avg_score_text, (COLS * CELL_SIZE + 20, base_y + 40))
        screen.blit(best_avg_text, (COLS * CELL_SIZE + 20, base_y + 60))
    if training_complete_message:
        font_msg = pygame.font.SysFont('Arial', 18, bold=True)
        msg_surface = font_msg.render(training_complete_message, True, (0, 128, 0))
        msg_rect = msg_surface.get_rect(center=(COLS * CELL_SIZE + 150, HEIGHT - 30))
        screen.blit(msg_surface, msg_rect)

# Add color animation and overlay for end-game message, similar to SarsaRoom2.py
CONGRATS_COLORS = [
    (255, 215, 0),   # Gold
    (255, 255, 0),   # Yellow
    (255, 165, 0),   # Orange
    (255, 140, 0)    # Dark Orange
]
COLOR_CHANGE_DELAY = 500  # milliseconds
color_index = 0
last_color_change = pygame.time.get_ticks()
congrats_font_large = pygame.font.Font(None, 72)
congrats_font_medium = pygame.font.Font(None, 48)

def draw_end_game_message(win):
    global color_index, last_color_change
    current_time = pygame.time.get_ticks()
    if current_time - last_color_change > COLOR_CHANGE_DELAY:
        color_index = (color_index + 1) % len(CONGRATS_COLORS)
        last_color_change = current_time
    overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 128))
    screen.blit(overlay, (0, 0))
    if win:
        text = "CONGRATULATIONS!"
        text_surface = congrats_font_large.render(text, True, CONGRATS_COLORS[color_index])
        text_rect = text_surface.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 30))
        screen.blit(text_surface, text_rect)
        text = "You've completed Room 1!"
        text_surface = congrats_font_medium.render(text, True, CONGRATS_COLORS[color_index])
        text_rect = text_surface.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 15))
        screen.blit(text_surface, text_rect)
    else:
        text = "GAME OVER!"
        text_surface = congrats_font_large.render(text, True, (255, 0, 0))
        text_rect = text_surface.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 30))
        screen.blit(text_surface, text_rect)
        text = "You ran out of steps!"
        text_surface = congrats_font_medium.render(text, True, (255, 0, 0))
        text_rect = text_surface.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 15))
        screen.blit(text_surface, text_rect)

# Add a function to reset the game state

def reset_game():
    global robot_pos, current_reward, total_reward, game_over, message, message_timer, steps, is_paused, current_step, path, rewards, training_complete_message
    robot_pos = [0, 0]
    current_reward = 0
    total_reward = 0
    game_over = False
    message = ""
    message_timer = 120
    steps = 0
    is_paused = False
    current_step = 0
    global path, rewards
    path, rewards = simulate_agent()
    game_over = False
    training_complete_message = ""

# Ensure game_over is False at the start
# בפתיחה: לחשב V לפי מדיניות רנדומלית בלבד
policy_evaluation()
reset_game()


# Add a variable to control the step delay based on mode
NORMAL_STEP_DELAY = 1000  # ms for PLAY
FAST_STEP_DELAY = 1       # ms for TRAIN

def update_rewards():
    global current_reward, total_reward, steps
    if current_step < len(rewards):
        current_reward = rewards[current_step]
        total_reward = sum(rewards[:current_step+1])
        steps = current_step  # Update steps counter in real-time

def run_dynamic_programming_room():
    """Main function to run the Dynamic Programming room"""
    global running, current_step, last_step_time, menu_mode, training_active, current_episode, train_episodes, last_10_avg, best_avg_score, training_complete_message
    global game_over, is_paused, path, rewards, steps, message, message_timer, robot_pos, current_reward, total_reward
    
    # Initialize pygame if not already initialized
    if not pygame.get_init():
        pygame.init()
    
    # Reset window size to ensure consistent menu size
    pygame.display.set_mode((WIDTH + INFO_WIDTH, HEIGHT))
    pygame.display.set_caption("Escape Room - Dynamic Programming")
    
    # Reset game state
    reset_game()
    
    # Initialize menu state
    menu_mode = "menu"
    training_active = False
    current_episode = 0
    last_10_avg = 0
    best_avg_score = float('-inf')
    training_complete_message = ""
    
    # Game loop
    clock = pygame.time.Clock()
    running = True
    current_step = 0
    last_step_time = pygame.time.get_ticks()
    
    while running:
        if menu_mode == "train":
            step_delay = FAST_STEP_DELAY
        else:
            step_delay = NORMAL_STEP_DELAY
        
        current_time = pygame.time.get_ticks()
        screen.fill(WHITE)
        draw_grid()
        update_rewards()
        draw_menu()
        if current_step < len(path):
            draw_robot(path[current_step])
        if menu_mode == "play":
            if not is_paused and current_step < len(path) - 1 and current_time - last_step_time >= NORMAL_STEP_DELAY:
                current_step += 1
                last_step_time = current_time
            if path[current_step] == goal_pos:
                game_over = True
        if game_over:
            draw_end_game_message(path[current_step] == goal_pos)
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mouse_pos = event.pos
                if menu_start_x <= mouse_pos[0] <= menu_start_x + BUTTON_WIDTH and train_button_y <= mouse_pos[1] <= train_button_y + BUTTON_HEIGHT:
                    training_active = not training_active
                    if training_active:
                        menu_mode = "train"
                        run_policy_iteration_and_update()
                elif menu_start_x <= mouse_pos[0] <= menu_start_x + BUTTON_WIDTH and play_button_y <= mouse_pos[1] <= play_button_y + BUTTON_HEIGHT:
                    menu_mode = "play"
                    training_active = False
                    reset_game()  # Start a new episode with the current policy
                elif menu_start_x <= mouse_pos[0] <= menu_start_x + BUTTON_WIDTH and next_room_button_y <= mouse_pos[1] <= next_room_button_y + BUTTON_HEIGHT:
                    return "next_room"
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    # אתחול מדיניות רנדומלית חדשה ואיפוס ערכי V
                    for row in range(ROWS):
                        for col in range(COLS):
                            policy[(row, col)] = random.randint(0, 3)
                            V[(row, col)] = 0.0
                    V[tuple(goal_pos)] = 0
                    V[(goal_pos[0], goal_pos[1]-1)] = 1000
                    policy_evaluation()
                    reset_game()
                    menu_mode = "menu"
                    current_step = 0
        
        pygame.display.flip()
        clock.tick(60)
    
    return False

if __name__ == "__main__":
    run_dynamic_programming_room()
