import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle, FancyBboxPatch
import os

print("Creating MountainCar animation...")
print("This will save as an MP4 video you can watch!")

# Create environment with rgb_array rendering (for cloud environments)
env = gym.make("MountainCar-v0", render_mode="rgb_array")

# Setup for recording frames
frames = []
positions = []
velocities = []

# Run one episode
state, _ = env.reset()
step = 0

print("Running simulation and capturing frames...")

while True:
    position, velocity = state
    
    # Capture frame
    frame = env.render()
    frames.append(frame)
    positions.append(position)
    velocities.append(velocity)
    
    # Simple momentum-based policy
    if velocity > 0:
        action = 2  # Push right
    elif velocity < 0:
        action = 0  # Push left
    else:
        action = 2
    
    # Perform action
    state, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    
    step += 1
    
    if step % 20 == 0:
        print(f"  Step {step}...")
    
    if done or step >= 300:
        break

env.close()

print(f"\nSimulation complete! Captured {len(frames)} frames.")
print(f"Car reached position: {positions[-1]:.3f}")
print(f"Success: {'Yes! 🎉' if positions[-1] >= 0.5 else 'No'}")

# Create animation
print("\nCreating video file...")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

# First subplot: the actual rendered frames
img = ax1.imshow(frames[0])
ax1.axis('off')
ax1.set_title('MountainCar Animation', fontsize=14, fontweight='bold')

# Second subplot: position and velocity plot
line_pos, = ax2.plot([], [], 'b-', label='Position', linewidth=2)
line_vel, = ax2.plot([], [], 'r-', label='Velocity', linewidth=2)
ax2.axhline(y=0.5, color='g', linestyle='--', label='Goal', linewidth=2)
ax2.set_xlim(0, len(frames))
ax2.set_ylim(-1.5, 1.0)
ax2.set_xlabel('Step', fontsize=12)
ax2.set_ylabel('Value', fontsize=12)
ax2.legend(loc='upper right', fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.set_title('Position and Velocity Over Time', fontsize=12)

def animate(i):
    img.set_array(frames[i])
    line_pos.set_data(range(i+1), positions[:i+1])
    line_vel.set_data(range(i+1), velocities[:i+1])
    return [img, line_pos, line_vel]

print("Rendering animation... (this may take a moment)")
anim = animation.FuncAnimation(fig, animate, frames=len(frames), 
                              interval=30, blit=True, repeat=True)

# Save as MP4
output_file = 'mountaincar_animation.mp4'
try:
    anim.save(output_file, writer='ffmpeg', fps=30, dpi=100)
    print(f"\n✅ Animation saved as: {output_file}")
    print(f"   File size: {os.path.getsize(output_file) / 1024:.1f} KB")
    print("\nYou can now download and watch this video file!")
except Exception as e:
    print(f"\n⚠️  Could not save as MP4 (ffmpeg not available): {e}")
    print("Trying GIF format instead...")
    
    # Try saving as GIF instead
    output_file = 'mountaincar_animation.gif'
    try:
        anim.save(output_file, writer='pillow', fps=30)
        print(f"\n✅ Animation saved as: {output_file}")
        print(f"   File size: {os.path.getsize(output_file) / 1024:.1f} KB")
        print("\nYou can view this GIF in your browser!")
    except Exception as e2:
        print(f"\n❌ Could not save animation: {e2}")
        print("Saving individual frames instead...")
        
        # Save first and last frames as images
        plt.figure(figsize=(10, 6))
        plt.imshow(frames[0])
        plt.axis('off')
        plt.title('MountainCar - Start')
        plt.tight_layout()
        plt.savefig('mountaincar_start.png', dpi=150, bbox_inches='tight')
        
        plt.figure(figsize=(10, 6))
        plt.imshow(frames[-1])
        plt.axis('off')
        plt.title('MountainCar - End')
        plt.tight_layout()
        plt.savefig('mountaincar_end.png', dpi=150, bbox_inches='tight')
        
        print("✅ Saved mountaincar_start.png and mountaincar_end.png")

plt.close('all')
print("\nDone! 🎉")
