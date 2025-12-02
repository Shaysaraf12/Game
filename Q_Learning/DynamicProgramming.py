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

# Load images
robot_img = pygame.image.load("Q_Learning/robot.jpg")
robot_img = pygame.transform.scale(robot_img, (CELL_SIZE, CELL_SIZE))

terminal_img = pygame.image.load("Q_Learning/terminal_state.png")
terminal_img = pygame.transform.scale(terminal_img, (CELL_SIZE, CELL_SIZE))

closed_img = pygame.image.load("Q_Learning/closed.jpg")
closed_img = pygame.transform.scale(closed_img, (CELL_SIZE, CELL_SIZE))

positive_img = pygame.image.load("Q_Learning/positive_reward.jpg")
positive_img = pygame.transform.scale(positive_img, (CELL_SIZE, CELL_SIZE))

negative_img = pygame.image.load("Q_Learning/negative_reward.jpg")
negative_img = pygame.transform.scale(negative_img, (CELL_SIZE, CELL_SIZE))

slippery_img = pygame.image.load("Q_Learning/slippery.jpeg")
slippery_img = pygame.transform.scale(slippery_img, (CELL_SIZE, CELL_SIZE))

wall_img = pygame.image.load("Q_Learning/wall.jpg")
wall_img = pygame.transform.scale(wall_img, (CELL_SIZE, CELL_SIZE))

bandit_img = pygame.image.load("Q_Learning/bandit.png")
bandit_img = pygame.transform.scale(bandit_img, (CELL_SIZE, CELL_SIZE))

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
                screen.blit(terminal_img, (col * CELL_SIZE, row * CELL_SIZE))
            elif pos in reward_cells:
                screen.blit(positive_img, (col * CELL_SIZE, row * CELL_SIZE))
            elif pos in fire_cells:
                screen.blit(negative_img, (col * CELL_SIZE, row * CELL_SIZE))
            elif pos in saver_cells:
                screen.blit(closed_img, (col * CELL_SIZE, row * CELL_SIZE))
            elif pos in slippery_cells:
                screen.blit(slippery_img, (col * CELL_SIZE, row * CELL_SIZE))
            elif pos == special_slippery_pos:
                screen.blit(wall_img, (col * CELL_SIZE, row * CELL_SIZE))

            font = pygame.font.Font(None, 18)
            val = font.render(f"{V[(row, col)]:.1f}", True, BLACK)
            screen.blit(val, (col * CELL_SIZE + 2, row * CELL_SIZE + 2))

# הוסף למעלה (אחרי הגדרת צבעים):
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
close_button_y = play_button_y + BUTTON_HEIGHT + BUTTON_MARGIN
next_room_button_y = close_button_y + BUTTON_HEIGHT + BUTTON_MARGIN

# ודא שהפונקציה draw_robot קיימת

def draw_robot(pos):
    screen.blit(robot_img, (pos[1] * CELL_SIZE, pos[0] * CELL_SIZE))

# הפוך את draw_modern_button ל-exact copy של draw_button מ-Q_Learning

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

# מחק את הפונקציה draw_legend לחלוטין (כולל ציור כפתורים ישנים)
# ודא שבלולאת המשחק הראשית לא קוראים ל-draw_legend, אלא רק ל-draw_menu_modern
# ודא ש-draw_modern_button משתמש ב-colors, border_radius=16, טקסט לבן עם צל, בדיוק כמו ב-Q_Learning

def draw_menu_modern():
    # Draw menu background
    menu_rect = pygame.Rect(COLS * CELL_SIZE, 0, 300, HEIGHT)
    pygame.draw.rect(screen, WHITE, menu_rect)
    pygame.draw.rect(screen, BLACK, menu_rect, 2)
    # Draw legend (רק הלג'נד)
    font24 = pygame.font.SysFont('Arial', 24)
    items = [
        (robot_img, "You (robot)"),
        (positive_img, "Reward: +50"),
        (slippery_img, "Slippery (60%)"),
        (closed_img, "Saver: +50 (one-time)"),
        (negative_img, "Fire: -20"),
    ]
    y = 20
    for img, text in items:
        screen.blit(img, (COLS * CELL_SIZE + 10, y))
        txt = font24.render(text, True, BLACK)
        screen.blit(txt, (COLS * CELL_SIZE + CELL_SIZE + 20, y + CELL_SIZE//2))
        y += CELL_SIZE + 20
    goal_text = font24.render("Goal: +1000 points", True, BLACK)
    screen.blit(goal_text, (COLS * CELL_SIZE + 10, y))
    discount_text = font24.render(f"Discount Factor: {discount_factor}", True, BLACK)
    screen.blit(discount_text, (COLS * CELL_SIZE + 10, y + 40))
    reward_text = font24.render(f"Current Reward: {current_reward:.1f}", True, BLACK)
    screen.blit(reward_text, (COLS * CELL_SIZE + 10, y + 80))
    total_text = font24.render(f"Total Reward: {total_reward:.1f}", True, BLACK)
    screen.blit(total_text, (COLS * CELL_SIZE + 10, y + 120))
    steps_text = font24.render(f"Steps: {steps}/{max_steps}", True, BLACK)
    screen.blit(steps_text, (COLS * CELL_SIZE + 10, y + 160))
    # Draw modern buttons (כמו ב-Q_Learning)
    mouse_pos = pygame.mouse.get_pos()
    train_hover = train_button_y <= mouse_pos[1] <= train_button_y + BUTTON_HEIGHT and menu_start_x <= mouse_pos[0] <= menu_start_x + BUTTON_WIDTH
    play_hover = play_button_y <= mouse_pos[1] <= play_button_y + BUTTON_HEIGHT and menu_start_x <= mouse_pos[0] <= menu_start_x + BUTTON_WIDTH
    close_hover = close_button_y <= mouse_pos[1] <= close_button_y + BUTTON_HEIGHT and menu_start_x <= mouse_pos[0] <= menu_start_x + BUTTON_WIDTH
    next_hover = next_room_button_y <= mouse_pos[1] <= next_room_button_y + BUTTON_HEIGHT and menu_start_x <= mouse_pos[0] <= menu_start_x + BUTTON_WIDTH
    draw_modern_button(screen, menu_start_x, train_button_y, BUTTON_WIDTH, BUTTON_HEIGHT, "Train", *BUTTON_COLORS['train'], train_hover)
    draw_modern_button(screen, menu_start_x, play_button_y, BUTTON_WIDTH, BUTTON_HEIGHT, "Play", *BUTTON_COLORS['play'], play_hover)
    draw_modern_button(screen, menu_start_x, close_button_y, BUTTON_WIDTH, BUTTON_HEIGHT, "Close", *BUTTON_COLORS['close'], close_hover)
    draw_modern_button(screen, menu_start_x, next_room_button_y, BUTTON_WIDTH, BUTTON_HEIGHT, "Next Room", *BUTTON_COLORS['next'], next_hover)
    # Draw episode/avg info always below buttons
    base_y = next_room_button_y + BUTTON_HEIGHT + 30
    episode_text = small_font.render(f"Episode: {current_step+1}", True, BLACK)
    avg_score_text = small_font.render(f"Last 10 Avg: {np.mean(rewards[max(0,current_step-9):current_step+1]):.1f}", True, BLACK)
    best_avg_text = small_font.render(f"Best Avg: {np.max([np.mean(rewards[max(0,i-9):i+1]) for i in range(len(rewards))]) if rewards else 0:.1f}", True, BLACK)
    screen.blit(episode_text, (menu_start_x, base_y))
    screen.blit(avg_score_text, (menu_start_x, base_y+20))
    screen.blit(best_avg_text, (menu_start_x, base_y+40))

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

while running:
    current_time = pygame.time.get_ticks()
    screen.fill(WHITE)
    draw_grid()
    
    # Update rewards before drawing legend
    update_rewards()
    draw_menu_modern()
    
    # Draw current robot position
    if current_step < len(path):
        draw_robot(path[current_step])
    
    # Move to next position after delay if not paused
    if not is_paused and current_step < len(path) - 1 and current_time - last_step_time >= step_delay:
        current_step += 1
        last_step_time = current_time
    
    # Draw glowing victory message if reached goal with enough points
    if current_step < len(path) and path[current_step] == goal_pos and total_reward >= 50:
        draw_glowing_message("Congratulations! Level Complete!")
    # Draw glowing game over message if reached max steps
    elif current_step < len(path) and current_step >= max_steps:
        draw_glowing_message("GAME OVER – You took too many steps!")
    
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
    
    pygame.display.flip()
    clock.tick(60)

pygame.quit()
