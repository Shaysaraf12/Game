import pygame
import random
import numpy as np

# Initialize Pygame
pygame.init()

# Grid settings
ROWS, COLS = 10, 10
CELL_SIZE = 60
WIDTH, HEIGHT = COLS * CELL_SIZE + 300, ROWS * CELL_SIZE + 100
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Escape Room - Dynamic Programming")

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)
YELLOW = (255, 255, 0)

# Add these constants at the top of the file, after the color definitions
CONGRATS_COLORS = [
    (255, 215, 0),   # Gold
    (255, 255, 0),   # Yellow
    (255, 165, 0),   # Orange
    (255, 140, 0)    # Dark Orange
]
COLOR_CHANGE_DELAY = 500  # milliseconds

# Load images
def load_image(name):
    try:
        img = pygame.image.load(name)
        return pygame.transform.scale(img, (CELL_SIZE, CELL_SIZE))
    except:
        print(f"Warning: Could not load image {name}")
        return pygame.Surface((CELL_SIZE, CELL_SIZE))

# Load only the images that exist
robot_img = load_image("BennyProject/BennyProject/robot.jpg")
reward_img = load_image("BennyProject/BennyProject/Reward.png")
slippery_img = load_image("BennyProject/BennyProject/slippery.jpg")
slippery_red_img = load_image("BennyProject/BennyProject/sliperyred.png")
fire_img = load_image("BennyProject/BennyProject/fire.jpg")
saver_img = load_image("BennyProject/BennyProject/saver.jpg")
goal_img = load_image("BennyProject/BennyProject/goal.jpg")

# Create colored surfaces for missing images
terminal_img = pygame.Surface((CELL_SIZE, CELL_SIZE))
terminal_img.fill((200, 200, 200))  # Gray color

wall_img = pygame.Surface((CELL_SIZE, CELL_SIZE))
wall_img.fill((100, 100, 100))  # Dark gray color

bandit_img = pygame.Surface((CELL_SIZE, CELL_SIZE))
bandit_img.fill((150, 75, 0))  # Brown color

negative_img = pygame.Surface((CELL_SIZE, CELL_SIZE))
negative_img.fill((255, 0, 0))  # Red color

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

# Replace the random position generation with fixed positions
reward_cells = [[2, 3], [5, 7], [7, 2]]  # Fixed reward cell positions

# Fixed special cell positions
special_slippery_pos = [goal_pos[0] - 1, goal_pos[1]]  # Position above goal
special_saver_pos = [special_slippery_pos[0] - 1, special_slippery_pos[1]]  # Position above special slippery
special_fire_pos = [special_slippery_pos[0], special_slippery_pos[1] - 1]  # Position to the left of special slippery

# Fixed slippery cell positions
slippery_cells = [
    special_slippery_pos,  # Special slippery
    [3, 4],  # Regular slippery cells
    [6, 1],
    [4, 8],
    [8, 5],
    [1, 6]
]

# Fixed saver cell position
saver_cells = [special_saver_pos]  # Only one saver cell - above the special slippery

# Fixed fire cell positions
fire_cells = [
    special_fire_pos,  # Special fire
    [2, 8],  # Regular fire cells
    [7, 7]
]

def get_reward(pos):
    if pos == goal_pos:
        return 1000  # Goal reward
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
        action = policy[tuple(robot_pos)]
        
        # Check next position
        next_pos = get_next_state(robot_pos, action)
        
        # Always move the robot
        if robot_pos in slippery_cells:
            # Regular slippery cell behavior
            if random.random() < 0.6:  # 60% chance to move as intended
                if next_pos != robot_pos:
                    robot_pos = next_pos
                else:
                    robot_pos = get_random_adjacent_cell(robot_pos)
            else:  # 40% chance to move randomly
                robot_pos = get_random_adjacent_cell(robot_pos)
        elif robot_pos == special_slippery_pos:
            r = random.random()
            if r < 0.1:  # 10% chance to move up
                robot_pos = (robot_pos[0] - 1, robot_pos[1])
            elif r < 0.55:  # 45% chance to move left
                robot_pos = (robot_pos[0], robot_pos[1] - 1)
            else:  # 45% chance to move down
                robot_pos = (robot_pos[0] + 1, robot_pos[1])
        else:
            if next_pos != robot_pos:
                robot_pos = next_pos
            else:
                robot_pos = get_random_adjacent_cell(robot_pos)
        
        # Increment steps immediately after movement
        steps += 1
        
        # Update reward visit count if we're on a reward cell
        if robot_pos in reward_cells:
            reward_visit_counts[tuple(robot_pos)] = reward_visit_counts.get(tuple(robot_pos), 0) + 1
            # If this reward cell has been visited 3 times, update policy
            if reward_visit_counts[tuple(robot_pos)] >= 3:
                V[tuple(robot_pos)] = 0  # Set value to 0
                run_policy_iteration(1)  # Update policy once
        
        # Get base reward and apply discount factor
        base_reward = get_reward(robot_pos)
        
        # Handle rewards differently for saver cells and fire cells
        if robot_pos in saver_cells and tuple(robot_pos) not in visited_saver_cells:
            current_reward = base_reward  # No discount factor for saver
            visited_saver_cells.add(tuple(robot_pos))
        elif robot_pos in fire_cells:
            current_reward = base_reward  # No discount factor for fire
        else:
            current_reward = base_reward * (discount_factor ** steps)
            
        total_reward += current_reward
        rewards.append(current_reward)
        path.append(robot_pos[:])

        # Check if we're about to reach the goal
        next_pos = get_next_state(robot_pos, policy[tuple(robot_pos)])
        if next_pos == goal_pos:
            if total_reward < 50:  # Check total reward before reaching goal
                message = "Not enough points! Keep trying!"
                message_timer = 120
                # Reset position to last reward cell or start
                robot_pos = [0, 0]
                continue

        # Check win/lose conditions
        if robot_pos == goal_pos:
            message_timer = 120
            game_over = True
        elif steps >= max_steps:
            penalty = -1000
            total_reward += penalty
            rewards[-1] = penalty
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

def draw_legend():
    global message_timer, steps
    # Draw menu background
    menu_rect = pygame.Rect(COLS * CELL_SIZE, 0, 300, HEIGHT)
    pygame.draw.rect(screen, WHITE, menu_rect)
    pygame.draw.rect(screen, BLACK, menu_rect, 2)

    # Draw images and text
    font = pygame.font.Font(None, 24)
    items = [
        (robot_img, "You (robot)"),
        (reward_img, "Reward: +50"),
        (slippery_img, "Slippery (60%)"),
        (slippery_red_img, "Special Slippery (10% saver)"),
        (fire_img, "Fire: -20"),  # Updated penalty
        (saver_img, "Saver: +50 (one-time)"),
    ]
    
    y = 20
    for img, text in items:
        screen.blit(img, (COLS * CELL_SIZE + 10, y))
        txt = font.render(text, True, BLACK)
        screen.blit(txt, (COLS * CELL_SIZE + CELL_SIZE + 20, y + CELL_SIZE//2))
        y += CELL_SIZE + 20

    # Draw goal text
    goal_text = font.render("Goal: +1000 points", True, BLACK)
    screen.blit(goal_text, (COLS * CELL_SIZE + 10, y))

    # Draw discount factor
    discount_text = font.render(f"Discount Factor: {discount_factor}", True, BLACK)
    screen.blit(discount_text, (COLS * CELL_SIZE + 10, y + 40))

    # Draw current reward
    reward_text = font.render(f"Current Reward: {current_reward:.1f}", True, BLACK)
    screen.blit(reward_text, (COLS * CELL_SIZE + 10, y + 80))

    # Draw total reward
    total_text = font.render(f"Total Reward: {total_reward:.1f}", True, BLACK)
    screen.blit(total_text, (COLS * CELL_SIZE + 10, y + 120))

    # Draw steps
    steps_text = font.render(f"Steps: {steps}/{max_steps}", True, BLACK)
    screen.blit(steps_text, (COLS * CELL_SIZE + 10, y + 160))

    # Draw message if any
    if message and message_timer > 0:
        msg_text = font.render(message, True, BLACK)
        screen.blit(msg_text, (COLS * CELL_SIZE + 10, HEIGHT - 40))
        message_timer -= 1

def draw_buttons():
    # Draw START button
    pygame.draw.rect(screen, (200, 255, 200), (WIDTH//2 - 120, HEIGHT - 60, 100, 40))
    pygame.draw.rect(screen, BLACK, (WIDTH//2 - 120, HEIGHT - 60, 100, 40), 2)
    font = pygame.font.Font(None, 36)
    start_text = font.render("START", True, BLACK)
    screen.blit(start_text, (WIDTH//2 - 105, HEIGHT - 50))

    # Draw STOP button
    pygame.draw.rect(screen, (255, 200, 200), (WIDTH//2 + 20, HEIGHT - 60, 100, 40))
    pygame.draw.rect(screen, BLACK, (WIDTH//2 + 20, HEIGHT - 60, 100, 40), 2)
    stop_text = font.render("STOP", True, BLACK)
    screen.blit(stop_text, (WIDTH//2 + 35, HEIGHT - 50))

def draw_glowing_message(text):
    # Create a surface for the glowing effect
    glow_surface = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    
    # Draw multiple layers of text with different colors and sizes for glow effect
    font_sizes = [72, 68, 64, 60]  # Different sizes for the glow
    colors = [
        (255, 215, 0, 255),  # Gold
        (255, 255, 0, 200),  # Yellow
        (255, 255, 255, 150),  # White
        (255, 255, 255, 100)  # White with less opacity
    ]
    
    for size, color in zip(font_sizes, colors):
        font = pygame.font.Font(None, size)
        text_surface = font.render(text, True, color)
        text_rect = text_surface.get_rect(center=(WIDTH//2, HEIGHT//2))
        glow_surface.blit(text_surface, text_rect)
    
    # Draw the main text
    font = pygame.font.Font(None, 70)
    text_surface = font.render(text, True, (255, 215, 0))  # Gold color
    text_rect = text_surface.get_rect(center=(WIDTH//2, HEIGHT//2))
    glow_surface.blit(text_surface, text_rect)
    
    # Add the glow surface to the main screen
    screen.blit(glow_surface, (0, 0))

def draw_robot(pos):
    screen.blit(robot_img, (pos[1] * CELL_SIZE, pos[0] * CELL_SIZE))

# Run learning and simulation
run_policy_iteration()
path, rewards = simulate_agent()

# Game loop
clock = pygame.time.Clock()
running = True
current_step = 0
last_step_time = pygame.time.get_ticks()
step_delay = 1000  # 1 second delay between steps

def update_rewards():
    global current_reward, total_reward, steps
    if current_step < len(rewards):
        current_reward = rewards[current_step]
        total_reward = sum(rewards[:current_step+1])
        steps = current_step  # Update steps counter in real-time

# Add these variables in the game state section
color_index = 0
last_color_change = pygame.time.get_ticks()
congrats_font_large = pygame.font.Font(None, 72)
congrats_font_medium = pygame.font.Font(None, 48)

def draw_end_game_message():
    global color_index, last_color_change
    
    current_time = pygame.time.get_ticks()
    if current_time - last_color_change > COLOR_CHANGE_DELAY:
        color_index = (color_index + 1) % len(CONGRATS_COLORS)
        last_color_change = current_time
    
    # Create semi-transparent overlay
    overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 128))  # Semi-transparent black
    screen.blit(overlay, (0, 0))

    if game_over and robot_pos == goal_pos:
        # Victory message
        text = "CONGRATULATIONS!"
        text_surface = congrats_font_large.render(text, True, CONGRATS_COLORS[color_index])
        text_rect = text_surface.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 30))
        screen.blit(text_surface, text_rect)
        
        text = "You've completed Room 1!"
        text_surface = congrats_font_medium.render(text, True, CONGRATS_COLORS[color_index])
        text_rect = text_surface.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 15))
        screen.blit(text_surface, text_rect)
    elif game_over and steps >= max_steps:
        # Game over message
        text = "GAME OVER!"
        text_surface = congrats_font_large.render(text, True, (255, 0, 0))  # Red color
        text_rect = text_surface.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 30))
        screen.blit(text_surface, text_rect)
        
        text = "You ran out of steps!"
        text_surface = congrats_font_medium.render(text, True, (255, 0, 0))
        text_rect = text_surface.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 15))
        screen.blit(text_surface, text_rect)

def reset_game():
    global robot_pos, current_reward, total_reward, game_over, message, message_timer, steps
    global current_step, last_step_time, path, rewards, color_index, last_color_change
    
    # Reset game state
    robot_pos = [0, 0]
    current_reward = 0
    total_reward = 0
    game_over = False
    message = ""
    message_timer = 120
    steps = 0
    current_step = 0
    last_step_time = pygame.time.get_ticks()
    color_index = 0
    last_color_change = pygame.time.get_ticks()
    
    # Run new simulation
    run_policy_iteration()
    path, rewards = simulate_agent()

# Update the game loop to handle SPACE key
while running:
    current_time = pygame.time.get_ticks()
    screen.fill(WHITE)
    draw_grid()
    
    # Update rewards before drawing legend
    update_rewards()
    draw_legend()
    draw_buttons()
    
    # Draw current robot position
    if current_step < len(path):
        draw_robot(path[current_step])
    
    # Move to next position after delay if not paused
    if not is_paused and current_step < len(path) - 1 and current_time - last_step_time >= step_delay:
        current_step += 1
        last_step_time = current_time
    
    # Draw end game message only when the game is actually over
    if game_over and (current_step >= len(path) - 1 or path[current_step] == goal_pos):
        draw_end_game_message()
    
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.MOUSEBUTTONDOWN:
            # Check if START button was clicked
            if WIDTH//2 - 120 <= event.pos[0] <= WIDTH//2 - 20 and HEIGHT - 60 <= event.pos[1] <= HEIGHT - 20:
                is_paused = False
            # Check if STOP button was clicked
            elif WIDTH//2 + 20 <= event.pos[0] <= WIDTH//2 + 120 and HEIGHT - 60 <= event.pos[1] <= HEIGHT - 20:
                is_paused = True
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                reset_game()
    
    pygame.display.flip()
    clock.tick(60)

pygame.quit()
