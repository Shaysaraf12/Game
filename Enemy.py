import random

class Enemy:
    def __init__(self, pos=(5, 5), movement_type="random"):
        self.pos = pos
        self.movement_type = movement_type
        self.direction = 0  # 0: up, 1: right, 2: down, 3: left
        self.min_row = 5
        self.max_row = 7
        self.min_col = 1
        self.max_col = 3

    def move(self, grid_size):
        if self.movement_type == "random":
            self.pos = self._random_move(grid_size)
        elif self.movement_type == "fixed":
            self.pos = self._fixed_move()

    def _fixed_move(self):
        """Move in a fixed pattern"""
        x, y = self.pos
        if self.direction == 0:  # Up
            x = max(self.min_row, x - 1)
            if x == self.min_row:
                self.direction = 1
        elif self.direction == 1:  # Right
            y = min(self.max_col, y + 1)
            if y == self.max_col:
                self.direction = 2
        elif self.direction == 2:  # Down
            x = min(self.max_row, x + 1)
            if x == self.max_row:
                self.direction = 3
        elif self.direction == 3:  # Left
            y = max(self.min_col, y - 1)
            if y == self.min_col:
                self.direction = 0
        return (x, y)

    def _random_move(self, grid_size):
        """Move randomly within the defined area"""
        x, y = self.pos
        possible_moves = []
        
        # Check all possible moves
        if x > self.min_row:
            possible_moves.append((x - 1, y))  # Up
        if x < self.max_row:
            possible_moves.append((x + 1, y))  # Down
        if y > self.min_col:
            possible_moves.append((x, y - 1))  # Left
        if y < self.max_col:
            possible_moves.append((x, y + 1))  # Right
        
        # Choose a random move
        if possible_moves:
            return random.choice(possible_moves)
        return self.pos
