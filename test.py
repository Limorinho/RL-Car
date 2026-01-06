import gymnasium as gym
import numpy as np
import torch
from agent import DQNAgent
import time


def test_agent(model_path='mountaincar_dqn_final.pth', episodes=5, render=True):
    """Test trained agent on MountainCar environment"""
    
    # Create environment with rendering
    render_mode = "human" if render else None
    env = gym.make("MountainCar-v0", render_mode=render_mode)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # Create and load agent
    agent = DQNAgent(state_dim, action_dim)
    try:
        agent.load(model_path)
        print(f"Loaded model from {model_path}")
    except FileNotFoundError:
        print(f"Model file {model_path} not found. Please train the model first.")
        return
    
    # Set to evaluation mode (no exploration)
    agent.epsilon = 0.0
    
    # Test episodes
    total_rewards = []
    total_steps = []
    
    for episode in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        step = 0
        
        print(f"\nEpisode {episode + 1}/{episodes}")
        
        while True:
            # Select action (greedy)
            action = agent.select_action(state, training=False)
            
            # Perform action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            step += 1
            state = next_state
            
            if render:
                time.sleep(0.01)  # Slow down rendering for visibility
            
            if done:
                break
        
        total_rewards.append(episode_reward)
        total_steps.append(step)
        
        position, velocity = state
        success = position >= 0.5
        
        print(f"  Reward: {episode_reward:.1f}")
        print(f"  Steps: {step}")
        print(f"  Final position: {position:.3f}")
        print(f"  Success: {'Yes' if success else 'No'}")
    
    env.close()
    
    # Summary statistics
    print("\n" + "="*50)
    print("Test Summary:")
    print(f"Average Reward: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
    print(f"Average Steps: {np.mean(total_steps):.2f} ± {np.std(total_steps):.2f}")
    print(f"Success Rate: {sum(r > -200 for r in total_rewards) / len(total_rewards) * 100:.1f}%")
    print("="*50)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test trained MountainCar agent')
    parser.add_argument('--model', type=str, default='mountaincar_dqn_final.pth',
                      help='Path to model file')
    parser.add_argument('--episodes', type=int, default=5,
                      help='Number of test episodes')
    parser.add_argument('--no-render', action='store_true',
                      help='Disable rendering')
    
    args = parser.parse_args()
    
    test_agent(args.model, args.episodes, not args.no_render)
