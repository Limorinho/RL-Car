import gymnasium as gym
import numpy as np
import time
import os

# Ensure display is set
if 'DISPLAY' not in os.environ:
    os.environ['DISPLAY'] = ':0'

print("Starting MountainCar visualization...")
print("=" * 60)
print("A window should open showing the car driving on the hill!")
print("=" * 60)

# Create environment with human rendering
env = gym.make("MountainCar-v0", render_mode="human")

print("\nEnvironment created successfully.")
print("Rendering window should now be visible...")
print("\nStarting simulation in 2 seconds...")
time.sleep(2)

# Run one episode with the car visible
state, _ = env.reset()
step = 0

print("\nCar is now driving! Watch the window...")

while True:
    position, velocity = state
    
    # Simple momentum-based policy
    if velocity > 0:
        action = 2  # Push right
    elif velocity < 0:
        action = 0  # Push left
    else:
        action = 2  # Default: push right
    
    # Perform action
    state, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    
    step += 1
    
    # Slow down for better visualization
    time.sleep(0.03)
    
    # Print progress
    if step % 20 == 0:
        print(f"Step {step}: Position = {position:.3f}, Velocity = {velocity:.3f}")
    
    if done or step >= 500:
        break

position, velocity = state
success = position >= 0.5

print("\n" + "=" * 60)
print(f"Simulation complete!")
print(f"Steps: {step}")
print(f"Final position: {position:.3f}")
print(f"Success: {'🎉 Car reached the flag!' if success else '❌ Did not reach flag'}")
print("=" * 60)

print("\nClosing in 3 seconds...")
time.sleep(3)
env.close()
