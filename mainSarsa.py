import pygame
import numpy as np
from SarsaRoom2 import SarsaRoom

def fast_train(room, episodes=1000):
    """Train the agent for a specified number of episodes"""
    print("Training in progress... Please wait...")
    for episode in range(episodes):
        room.reset_game()
        total_reward = 0
        steps = 0
        
        # Get initial state and action
        state = room.get_state()
        action = room.choose_action(state)
        
        while not room.episode_ended:
            # Move robot automatically
            room.move_robot(action)
            
            # Get next state and reward
            next_state = room.get_state()
            reward = room.get_reward()
            total_reward += reward
            
            # Choose next action using epsilon-greedy policy
            next_action = room.choose_action(next_state)
            
            # Update Q-value using SARSA
            room.update_q_value(state, action, reward, next_state, next_action)
            
            # Move to next state and action
            state = next_state
            action = next_action
            
            steps += 1
            
            # Check if episode should end
            if room.episode_ended:
                break
        
        # Show progress every 100 episodes
        if (episode + 1) % 100 == 0:
            print(f"Training progress: {episode + 1}/{episodes} episodes completed")
    
    print("Training completed! Starting optimal policy demonstration...")
    prepare_for_display(room)

def prepare_for_display(room):
    """Prepare the game for display after training"""
    room.reset_game()
    room.episode_ended = False
    room.steps_in_episode = 0
    room.total_reward = 0
    room.negative_rewards = 0
    room.rewards = 0
    room.slippery_count = 0
    room.episode_count = 1000  # Set to final episode number
    room.epsilon = 0.  # No exploration during display
    room.learning_rate = 0.1  # No learning during display
    room.discount_factor = 0.99 # Keep discount factor for optimal policy

def main():
    # Initialize Pygame
    pygame.init()
    
    # Create room instance
    room = SarsaRoom()
    
    # Train the agent (this will run quickly in the background)
    fast_train(room)
    
    # Main game loop (this will show only the final, optimal policy)
    running = True
    clock = pygame.time.Clock()
    last_move_time = 0
    MOVE_DELAY = 500  # 500 milliseconds between moves
    
    while running:
        current_time = pygame.time.get_ticks()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r or event.key == pygame.K_SPACE:
                    prepare_for_display(room)
                elif event.key == pygame.K_q:
                    running = False
        
        # Move robot automatically using optimal policy
        if not room.episode_ended:
            if current_time - last_move_time >= MOVE_DELAY:
                state = room.get_state()
                action = room.choose_action(state)  # Use optimal policy (no exploration)
                room.move_robot(action)
                last_move_time = current_time
        
        # Update display
        room.draw(room.screen)
        pygame.display.flip()
        clock.tick(30)  # Reduced FPS to 30 for smoother visualization
    
    pygame.quit()

if __name__ == "__main__":
    main() 