import gymnasium as gym
import flappy_bird_gymnasium
import pygame
env = gym.make("FlappyBird-v0", render_mode="human")

state, info = env.reset()
done = False

# Initialize pygame
pygame.init()

while not done:
    action = 0  # 0 = do nothing, 1 = flap

    # Keyboard events
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            done = True

        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                action = 1

    # Take action
    next_state, reward, terminated, truncated, info = env.step(action)

    done = terminated or truncated
    state = next_state

env.close()
pygame.quit()