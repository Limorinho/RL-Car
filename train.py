import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from agent import DQNAgent


def train_mountaincar(episodes=500, max_steps=200, batch_size=64, 
                      target_update_freq=10, save_freq=50):
    """Train DQN agent on MountainCar environment"""
    
    # Create environment
    env = gym.make("MountainCar-v0")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"State dimension: {state_dim}")
    print(f"Action dimension: {action_dim}")
    print(f"Training on device: {'cuda' if __import__('torch').cuda.is_available() else 'cpu'}")
    
    # Create agent
    agent = DQNAgent(state_dim, action_dim)
    
    # Training metrics
    episode_rewards = []
    episode_lengths = []
    losses = []
    
    # Training loop
    pbar = tqdm(range(episodes), desc="Training")
    for episode in pbar:
        state, _ = env.reset()
        episode_reward = 0
        episode_loss = []
        
        for step in range(max_steps):
            # Select and perform action
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Reward shaping for faster learning
            # Reward based on position and velocity
            position, velocity = next_state
            reward_shaped = abs(velocity) * 10  # Encourage gaining momentum
            if position >= 0.5:  # Reached the goal
                reward_shaped += 100
            
            # Store transition
            agent.replay_buffer.push(state, action, reward_shaped, next_state, done)
            
            # Train agent
            loss = agent.train_step(batch_size)
            if loss is not None:
                episode_loss.append(loss)
            
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        # Update metrics
        episode_rewards.append(episode_reward)
        episode_lengths.append(step + 1)
        if episode_loss:
            losses.append(np.mean(episode_loss))
        
        # Update target network
        if episode % target_update_freq == 0:
            agent.update_target_network()
        
        # Decay epsilon
        agent.decay_epsilon()
        
        # Update progress bar
        avg_reward = np.mean(episode_rewards[-100:])
        avg_length = np.mean(episode_lengths[-100:])
        pbar.set_postfix({
            'reward': f'{episode_reward:.1f}',
            'avg_reward': f'{avg_reward:.1f}',
            'avg_length': f'{avg_length:.1f}',
            'epsilon': f'{agent.epsilon:.3f}'
        })
        
        # Save model periodically
        if (episode + 1) % save_freq == 0:
            agent.save(f'mountaincar_dqn_ep{episode+1}.pth')
            print(f"\nModel saved at episode {episode + 1}")
    
    # Save final model
    agent.save('mountaincar_dqn_final.pth')
    print("\nTraining complete! Final model saved.")
    
    # Close environment
    env.close()
    
    # Plot training metrics
    plot_training_metrics(episode_rewards, episode_lengths, losses)
    
    return agent


def plot_training_metrics(rewards, lengths, losses):
    """Plot training metrics"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Plot rewards
    axes[0].plot(rewards, alpha=0.3, color='blue')
    axes[0].plot(np.convolve(rewards, np.ones(100)/100, mode='valid'), color='red')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Reward')
    axes[0].set_title('Episode Rewards')
    axes[0].grid(True)
    
    # Plot episode lengths
    axes[1].plot(lengths, alpha=0.3, color='green')
    axes[1].plot(np.convolve(lengths, np.ones(100)/100, mode='valid'), color='red')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Steps')
    axes[1].set_title('Episode Lengths')
    axes[1].grid(True)
    
    # Plot losses
    if losses:
        axes[2].plot(losses, alpha=0.6, color='orange')
        axes[2].set_xlabel('Episode')
        axes[2].set_ylabel('Loss')
        axes[2].set_title('Training Loss')
        axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_metrics.png', dpi=150)
    print("Training metrics saved to training_metrics.png")
    plt.show()


if __name__ == "__main__":
    # Train the agent
    trained_agent = train_mountaincar(
        episodes=500,
        max_steps=200,
        batch_size=64,
        target_update_freq=10,
        save_freq=50
    )
