# Escape Room RL Game 🕹️

A Python/Pygame **Escape Room** game that simulates **reinforcement learning**: an agent learns to escape each room by trial and error, guided by rewards and penalties.

The game has four rooms, and each one is solved by a different algorithm, so you can see how each approach learns and behaves.

---

## Features
- Rooms implementing different RL algorithms:
  - **Dynamic Programming**
  - **SARSA**
  - **Q-Learning**
  - **DQN (Deep Q-Network)** with a replay buffer
- Navigate a 10x10 grid with traps, goals, and special cells.
- Visualizes learned policies with arrows.

---

## Screenshots

### Main Menu
![Main Menu](https://github.com/user-attachments/assets/cca5e0bc-c175-478a-b2ad-3a77ae9aeb2d)

### Gameplay Example
![Gameplay](https://github.com/user-attachments/assets/ede77f9a-783a-486a-85fe-e23c22a7fe01)

---

## How to Run
1. Install Python 3.
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the game from the project folder:
   ```bash
   python Main.py
   ```
