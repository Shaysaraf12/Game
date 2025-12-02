import pygame
import sys
import os
import random

# Add current directory to path to import the room modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the room modules
import DynamicProgram
import SarsaRoom2
import Q_Learning.Q_Learning as QLearning
import Dqn as DqnRoom

class RoomNavigator:
    def __init__(self):
        pygame.init()
        self.WINDOW_WIDTH = 1000  # Reduced from 1200
        self.WINDOW_HEIGHT = 590  # Reduced from 800
        self.screen = pygame.display.set_mode((self.WINDOW_WIDTH, self.WINDOW_HEIGHT))
        pygame.display.set_caption("Reinforcement Learning Rooms - Navigation")

        # Colors - Enhanced dark blue theme
        self.WHITE = (255, 255, 255)
        self.BLACK = (0, 0, 0)
        self.DARK_BLUE_BG = (8, 12, 25)  # Very dark blue background
        self.MEDIUM_BLUE = (15, 25, 45)  # Medium dark blue
        self.LIGHT_BLUE = (25, 40, 70)   # Light blue accents
        self.BRIGHT_BLUE = (0, 120, 255) # Bright blue for highlights
        self.CYAN = (0, 200, 255)        # Cyan for glowing effects
        self.GREEN = (0, 200, 100)       # Bright green
        self.DARK_GREEN = (0, 120, 60)   # Dark green
        self.RED = (255, 80, 80)         # Bright red
        self.DARK_RED = (180, 40, 40)    # Dark red
        self.ORANGE = (255, 160, 0)      # Bright orange
        self.DARK_ORANGE = (200, 120, 0) # Dark orange
        self.GOLD = (255, 215, 0)        # Gold for special effects
        
        # Enhanced fonts - more game-like
        try:
            # Try to use a more game-appropriate font
            self.title_font = pygame.font.Font(None, 72)  # Large, bold title
            self.subtitle_font = pygame.font.Font(None, 36)  # Medium subtitle
            self.button_font = pygame.font.Font(None, 24)  # Smaller button text to fit better
        except:
            # Fallback to system fonts
            self.title_font = pygame.font.SysFont('Arial Black', 72, bold=True)
            self.subtitle_font = pygame.font.SysFont('Arial', 36, bold=True)
            self.button_font = pygame.font.SysFont('Arial', 24, bold=True)
        
        # Current room
        self.current_room = 1  # 1=Dynamic, 2=SARSA, 3=Q-Learning
        
        # Button dimensions - Increased width to fit text better
        self.BUTTON_WIDTH = 370
        self.BUTTON_HEIGHT = 48
        self.BUTTON_MARGIN = 16
        
    def reset_window_size(self):
        """Reset window size to ensure consistent menu display"""
        self.screen = pygame.display.set_mode((self.WINDOW_WIDTH, self.WINDOW_HEIGHT))
        pygame.display.set_caption("Reinforcement Learning Rooms - Navigation")

    def draw_button(self, text, x, y, is_hovered=False):
        """Draw a button with hover effect"""
        button_color = self.DARK_BLUE_BG if is_hovered else self.MEDIUM_BLUE
        pygame.draw.rect(self.screen, button_color, (x, y, self.BUTTON_WIDTH, self.BUTTON_HEIGHT))
        pygame.draw.rect(self.screen, self.BLACK, (x, y, self.BUTTON_WIDTH, self.BUTTON_HEIGHT), 2)
    
        text_surface = self.button_font.render(text, True, self.WHITE)
        text_rect = text_surface.get_rect(center=(x + self.BUTTON_WIDTH//2, y + self.BUTTON_HEIGHT//2))
        self.screen.blit(text_surface, text_rect)

    def is_button_clicked(self, mouse_pos, x, y):
        """Check if a button was clicked"""
        return (x <= mouse_pos[0] <= x + self.BUTTON_WIDTH and 
                y <= mouse_pos[1] <= y + self.BUTTON_HEIGHT)
    
    def draw_room_selection_screen(self):
        # Beautiful dark blue gradient background with stars effect
        for y in range(self.WINDOW_HEIGHT):
            # Create a deep blue gradient from top to bottom
            progress = y / self.WINDOW_HEIGHT
            r = int(8 + progress * 12)
            g = int(12 + progress * 18)
            b = int(25 + progress * 35)
            pygame.draw.line(self.screen, (r, g, b), (0, y), (self.WINDOW_WIDTH, y))
        
        # Add subtle star-like dots for atmosphere
        random.seed(42)  # Consistent stars
        for _ in range(50):
            x = random.randint(0, self.WINDOW_WIDTH)
            y = random.randint(0, self.WINDOW_HEIGHT)
            brightness = random.randint(30, 80)
            pygame.draw.circle(self.screen, (brightness, brightness, brightness + 20), (x, y), 1)
        
        # Main title with enhanced glow effect
        title_text = "REINFORCEMENT LEARNING"
        title_surface = self.title_font.render(title_text, True, self.CYAN)
        title_rect = title_surface.get_rect(center=(self.WINDOW_WIDTH//2, 120))
        
        # Multiple glow layers for dramatic effect
        for offset in range(8, 0, -1):
            glow_intensity = 50 - offset * 5
            glow_color = (glow_intensity, glow_intensity, 100 + glow_intensity)
            glow_surface = self.title_font.render(title_text, True, glow_color)
            glow_rect = glow_surface.get_rect(center=(self.WINDOW_WIDTH//2 + offset, 120 + offset))
            self.screen.blit(glow_surface, glow_rect)
        
        self.screen.blit(title_surface, title_rect)
        
        # Subtitle with gold color
        subtitle_text = "Choose Your Learning Adventure"
        subtitle_surface = self.subtitle_font.render(subtitle_text, True, self.GOLD)
        subtitle_rect = subtitle_surface.get_rect(center=(self.WINDOW_WIDTH//2, 200))
        
        # Subtitle glow
        for offset in range(3, 0, -1):
            glow_color = (100, 80, 20)
            glow_surface = self.subtitle_font.render(subtitle_text, True, glow_color)
            glow_rect = glow_surface.get_rect(center=(self.WINDOW_WIDTH//2 + offset, 200 + offset))
            self.screen.blit(glow_surface, glow_rect)
        
        self.screen.blit(subtitle_surface, subtitle_rect)
        
        # Room buttons with enhanced colors and effects
        button_y = 230  # Move buttons further down to show title/subtitle
        room_configs = [
            ("ROOM 1: DYNAMIC PROGRAMMING", self.BRIGHT_BLUE, self.LIGHT_BLUE, self.CYAN),
            ("ROOM 2: SARSA LEARNING", self.GREEN, self.DARK_GREEN, (0, 255, 150)),
            ("ROOM 3: Q-LEARNING", self.RED, self.DARK_RED, (255, 100, 100)),
            ("ROOM 4: DQN (Deep Q-Network)", self.ORANGE, self.DARK_ORANGE, (255, 200, 100)),
        ]
        
        mouse_pos = pygame.mouse.get_pos()
        
        for i, (room_name, color, dark_color, glow_color) in enumerate(room_configs, 1):
            button_x = (self.WINDOW_WIDTH - self.BUTTON_WIDTH) // 2
            is_hovered = self.is_button_clicked(mouse_pos, button_x, button_y)
            
            # Draw button with enhanced shadow and glow
            button_rect = pygame.Rect(button_x, button_y, self.BUTTON_WIDTH, self.BUTTON_HEIGHT)
            
            # Enhanced shadow
            shadow_rect = button_rect.move(8, 8)
            pygame.draw.rect(self.screen, (0, 0, 0, 150), shadow_rect, border_radius=20)
            
            # Button background with gradient effect
            button_color = dark_color if is_hovered else color
            pygame.draw.rect(self.screen, button_color, button_rect, border_radius=20)
            
            # Add inner highlight for 3D effect
            highlight_rect = button_rect.inflate(-10, -10)
            highlight_color = (min(255, button_color[0] + 30), 
                             min(255, button_color[1] + 30), 
                             min(255, button_color[2] + 30))
            pygame.draw.rect(self.screen, highlight_color, highlight_rect, border_radius=15)
            
            # Glowing border when hovered
            if is_hovered:
                for border_width in range(3, 0, -1):
                    border_rect = button_rect.inflate(border_width * 2, border_width * 2)
                    border_color = (glow_color[0]//2, glow_color[1]//2, glow_color[2]//2)
                    pygame.draw.rect(self.screen, border_color, border_rect, border_width, border_radius=20)
            
            # Border
            border_color = glow_color if is_hovered else (200, 200, 200)
            pygame.draw.rect(self.screen, border_color, button_rect, 3, border_radius=20)
            
            # Text with shadow
            text_shadow = self.button_font.render(room_name, True, (0, 0, 0))
            text_shadow_rect = text_shadow.get_rect(center=(button_rect.centerx + 2, button_rect.centery + 2))
            self.screen.blit(text_shadow, text_shadow_rect)
            
            text_surface = self.button_font.render(room_name, True, self.WHITE)
            text_rect = text_surface.get_rect(center=button_rect.center)
            self.screen.blit(text_surface, text_rect)
            
            button_y += self.BUTTON_HEIGHT + self.BUTTON_MARGIN
        
        # Exit button (Purple)
        exit_y = button_y + 20
        exit_x = (self.WINDOW_WIDTH - self.BUTTON_WIDTH) // 2
        exit_hovered = self.is_button_clicked(mouse_pos, exit_x, exit_y)
        
        exit_rect = pygame.Rect(exit_x, exit_y, self.BUTTON_WIDTH, self.BUTTON_HEIGHT)
        
        # Enhanced shadow
        shadow_rect = exit_rect.move(8, 8)
        pygame.draw.rect(self.screen, (0, 0, 0, 150), shadow_rect, border_radius=20)
        
        # Button background
        exit_color = (170, 80, 220) if exit_hovered else (120, 0, 180)  # Purple
        pygame.draw.rect(self.screen, exit_color, exit_rect, border_radius=20)
        
        # Inner highlight
        highlight_rect = exit_rect.inflate(-10, -10)
        highlight_color = (min(255, exit_color[0] + 30), 
                          min(255, exit_color[1] + 30), 
                          min(255, exit_color[2] + 30))
        pygame.draw.rect(self.screen, highlight_color, highlight_rect, border_radius=15)
        
        # Glowing border when hovered
        if exit_hovered:
            for border_width in range(3, 0, -1):
                border_rect = exit_rect.inflate(border_width * 2, border_width * 2)
                border_color = (180, 120, 255)
                pygame.draw.rect(self.screen, border_color, border_rect, border_width, border_radius=20)
        
        # Border
        border_color = (180, 120, 255) if exit_hovered else (200, 200, 200)
        pygame.draw.rect(self.screen, border_color, exit_rect, 3, border_radius=20)
        
        # Text with shadow
        text_shadow = self.button_font.render("EXIT", True, (0, 0, 0))
        text_shadow_rect = text_shadow.get_rect(center=(exit_rect.centerx + 2, exit_rect.centery + 2))
        self.screen.blit(text_shadow, text_shadow_rect)
        
        text_surface = self.button_font.render("EXIT", True, self.WHITE)
        text_rect = text_surface.get_rect(center=exit_rect.center)
        self.screen.blit(text_surface, text_rect)
    
    def run_room_selection(self):
        """Run the room selection screen"""
        # Reset window size to ensure consistent display
        self.reset_window_size()
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return False
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    mouse_pos = event.pos
                    button_y = 230  # Match the drawing logic
                    # Check room buttons
                    for i in range(1, 5):
                        button_x = (self.WINDOW_WIDTH - self.BUTTON_WIDTH) // 2
                        if self.is_button_clicked(mouse_pos, button_x, button_y):
                            self.current_room = i
                            return True
                        button_y += self.BUTTON_HEIGHT + self.BUTTON_MARGIN
                    # Check exit button
                    exit_y = button_y + 20  # Match the drawing logic
                    exit_x = (self.WINDOW_WIDTH - self.BUTTON_WIDTH) // 2
                    if self.is_button_clicked(mouse_pos, exit_x, exit_y):
                        return False
            self.draw_room_selection_screen()
            pygame.display.flip()
        return False
    
    def run_room(self, room_number):
        """Run a specific room"""
        if room_number == 1:
            return DynamicProgram.run_dynamic_programming_room()
        elif room_number == 2:
            return SarsaRoom2.run_sarsa_room()
        elif room_number == 3:
            return QLearning.run_q_learning_room()
        elif room_number == 4:
            return DqnRoom.main()
        return False
    
    def run(self):
        """Main run loop"""
        while True:
            # Show room selection screen
            if not self.run_room_selection():
                break
            
            # Run the selected room
            result = self.run_room(self.current_room)
            
            # Handle room result
            if result == "next_room":
                # Move to next room
                self.current_room = (self.current_room % 3) + 1
                # Continue to next room without showing selection screen
                continue
            elif result == False:
                # Room closed, return to selection screen
                continue

def main():
    navigator = RoomNavigator()
    navigator.run()
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
