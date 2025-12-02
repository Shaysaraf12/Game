import pygame
from DynamicProgram import DynamicProgramRoom
from SarsaRoom2 import SarsaRoom
from Enemy import Enemy
from GridWorld import GridWorld
from q_learning_agent import QLearningAgent
import time

class UnifiedRooms:
    def __init__(self):
        pygame.init()
        self.CELL_SIZE = 60
        self.ROWS = 10
        self.COLS = 10
        self.GRID_WIDTH = self.COLS * self.CELL_SIZE
        self.GRID_HEIGHT = self.ROWS * self.CELL_SIZE
        self.MENU_WIDTH = 300
        self.WINDOW_WIDTH = self.GRID_WIDTH + self.MENU_WIDTH
        self.WINDOW_HEIGHT = self.GRID_HEIGHT
        
        # צבעים
        self.WHITE = (255, 255, 255)
        self.BLACK = (0, 0, 0)
        self.GRAY = (200, 200, 200)
        self.MENU_BG = (50, 50, 50)
        self.MENU_TEXT = (200, 200, 200)
        self.BUTTON_COLOR = (100, 150, 255)
        self.BUTTON_HOVER = (150, 200, 255)
        self.NEXT_BUTTON_COLOR = (100, 200, 100)
        self.NEXT_BUTTON_HOVER = (150, 255, 150)
        
        self.screen = pygame.display.set_mode((self.WINDOW_WIDTH, self.WINDOW_HEIGHT))
        pygame.display.set_caption("Escape Room - All Rooms")
        
        # מצב משחק
        self.current_room = 1
        self.room1 = DynamicProgramRoom()
        self.room2 = SarsaRoom()
        self.room3 = None  # יאותחל רק כשנצטרך אותו
        
        # תפריט
        self.menu_title = "Dynamic Programming Room"
        self.episode = 0
        self.score = 0
        self.steps = 0
        
        # כפתורים
        self.button_hover = False
        self.next_button_hover = False
        
        # הודעות סיום
        self.completion_messages = {
            1: "🎉 CONGRATULATIONS! 🎉\nYou've successfully completed Room 1!\nMoving to Room 2...",
            2: "🎉 CONGRATULATIONS! 🎉\nYou've successfully completed Room 2!\nMoving to Room 3...",
            3: "🎉 CONGRATULATIONS! 🎉\nYou've successfully completed all rooms!"
        }
        
    def draw_menu(self):
        # רקע התפריט
        menu_rect = pygame.Rect(self.GRID_WIDTH, 0, self.MENU_WIDTH, self.WINDOW_HEIGHT)
        pygame.draw.rect(self.screen, self.MENU_BG, menu_rect)
        
        # כותרת
        title_font = pygame.font.SysFont(None, 36)
        title_text = title_font.render(self.menu_title, True, self.MENU_TEXT)
        self.screen.blit(title_text, (self.GRID_WIDTH + 20, 20))
        
        # מידע
        info_font = pygame.font.SysFont(None, 24)
        episode_text = info_font.render(f"Episode: {self.episode}", True, self.MENU_TEXT)
        score_text = info_font.render(f"Score: {self.score}", True, self.MENU_TEXT)
        steps_text = info_font.render(f"Steps: {self.steps}", True, self.MENU_TEXT)
        
        self.screen.blit(episode_text, (self.GRID_WIDTH + 20, 80))
        self.screen.blit(score_text, (self.GRID_WIDTH + 20, 110))
        self.screen.blit(steps_text, (self.GRID_WIDTH + 20, 140))
        
        # הוראות
        instructions = [
            "Instructions:",
            "SPACE - Reset Game",
            "Arrow Keys - Move",
            "ESC - Quit"
        ]
        
        for i, text in enumerate(instructions):
            instruction_text = info_font.render(text, True, self.MENU_TEXT)
            self.screen.blit(instruction_text, (self.GRID_WIDTH + 20, 200 + i * 30))
        
        # כפתור מעבר לחדר הבא (אם היעד הושג)
        if self.check_goal_reached() and self.current_room < 3:
            next_room_text = f"Next Room ({self.current_room + 1})"
            button_color = self.NEXT_BUTTON_HOVER if self.next_button_hover else self.NEXT_BUTTON_COLOR
            pygame.draw.rect(self.screen, button_color, 
                           (self.GRID_WIDTH + 20, self.WINDOW_HEIGHT - 60, 260, 40))
            next_text = info_font.render(next_room_text, True, self.WHITE)
            text_rect = next_text.get_rect(center=(self.GRID_WIDTH + 150, self.WINDOW_HEIGHT - 40))
            self.screen.blit(next_text, text_rect)
    
    def check_goal_reached(self):
        if self.current_room == 1:
            return self.room1.goal_reached
        elif self.current_room == 2:
            return self.room2.goal_reached
        elif self.current_room == 3:
            return self.room3 and self.room3["agent"].goal_reached
        return False
    
    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                elif event.key == pygame.K_SPACE:
                    self.reset_current_room()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if self.check_goal_reached() and self.current_room < 3:
                    mouse_pos = pygame.mouse.get_pos()
                    button_rect = pygame.Rect(self.GRID_WIDTH + 20, self.WINDOW_HEIGHT - 60, 260, 40)
                    if button_rect.collidepoint(mouse_pos):
                        self.move_to_next_room()
            elif event.type == pygame.MOUSEMOTION:
                mouse_pos = pygame.mouse.get_pos()
                button_rect = pygame.Rect(self.GRID_WIDTH + 20, self.WINDOW_HEIGHT - 60, 260, 40)
                self.next_button_hover = button_rect.collidepoint(mouse_pos)
        return True
    
    def reset_current_room(self):
        if self.current_room == 1:
            self.room1.reset_game()
        elif self.current_room == 2:
            self.room2.reset_game()
        elif self.current_room == 3:
            if self.room3:
                self.room3["env"].reset()
    
    def move_to_next_room(self):
        if self.current_room == 1:
            print(self.completion_messages[1])
            self.current_room = 2
            self.menu_title = "SARSA Room"
            self.room2.reset_game()
        elif self.current_room == 2:
            print(self.completion_messages[2])
            self.current_room = 3
            self.menu_title = "Q-Learning Room"
            if not self.room3:
                enemy = Enemy(pos=(5, 5), movement_type="random")
                env = GridWorld(size=10, enemy=enemy)
                actions = ["up", "down", "left", "right"]
                agent = QLearningAgent(actions)
                self.room3 = {"env": env, "agent": agent}
                print("Training started...")
                agent.train(env, episodes=1000)
                print("Training finished!")
        elif self.current_room == 3:
            print(self.completion_messages[3])
    
    def update_stats(self):
        if self.current_room == 1:
            self.episode = self.room1.episode
            self.score = self.room1.total_reward
            self.steps = self.room1.steps
        elif self.current_room == 2:
            self.episode = self.room2.episode
            self.score = self.room2.total_reward
            self.steps = self.room2.steps
        elif self.current_room == 3:
            if self.room3:
                self.episode = self.room3["agent"].episode
                self.score = self.room3["agent"].total_reward
                self.steps = self.room3["agent"].steps
    
    def run(self):
        running = True
        while running:
            running = self.handle_events()
            
            # עדכון מצב המשחק
            if self.current_room == 1:
                self.room1.draw()
            elif self.current_room == 2:
                self.room2.draw()
            elif self.current_room == 3:
                if self.room3:
                    self.room3["env"].draw(self.screen)
            
            # עדכון סטטיסטיקות
            self.update_stats()
            
            # ציור תפריט
            self.draw_menu()
            
            pygame.display.flip()
        
        pygame.quit()

if __name__ == "__main__":
    game = UnifiedRooms()
    game.run() 