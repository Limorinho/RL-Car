import gymnasium as gym
import numpy as np
import time


def demo_mountaincar(episodes=5, use_simple_policy=True):
    """
    Demo the MountainCar environment with visualization
    
    Args:
        episodes: Number of episodes to run
        use_simple_policy: If True, uses a momentum-based policy. If False, uses random actions.
    """
    
    # Create environment with human rendering
    env = gym.make("MountainCar-v0", render_mode="human")
    
    print("MountainCar Demo")
    print("=" * 50)
    print("Watch the car learn to reach the flag on top of the hill!")
    print("=" * 50)
    
    for episode in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        step = 0
        
        print(f"\nEpisode {episode + 1}/{episodes}")
        
        while True:
            position, velocity = state
            
            if use_simple_policy:
                # Simple momentum-based policy: accelerate in the direction of velocity
                if velocity > 0:
                    action = 2  # Push right
                elif velocity < 0:
                    action = 0  # Push left
                else:
                    action = 2  # Default: push right
            else:
                # Random policy
                action = env.action_space.sample()
            
            # Perform action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            step += 1
            state = next_state
            
            # Slow down for better visualization
            time.sleep(0.02)
            
            # Break after max steps or if done
            if done or step >= 500:
                break
        
        position, velocity = state
        success = position >= 0.5
        
        print(f"  Steps: {step}")
        print(f"  Reward: {episode_reward:.1f}")
        print(f"  Final position: {position:.3f}")
        print(f"  Success: {'🎉 YES!' if success else '❌ No'}")
    
    env.close()
    print("\n" + "=" * 50)
    print("Demo complete!")
    print("=" * 50)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Demo MountainCar environment')
    parser.add_argument('--episodes', type=int, default=3,
                        help='Number of episodes to run (default: 3)')
    parser.add_argument('--random', action='store_true',
                        help='Use random actions instead of simple policy')
    
    args = parser.parse_args()
    
    demo_mountaincar(episodes=args.episodes, use_simple_policy=not args.random)
