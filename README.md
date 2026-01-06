# MountainCar Reinforcement Learning

This project trains a Deep Q-Network (DQN) agent to solve the MountainCar-v0 environment from Gymnasium.

## Goal
The car starts in a valley and needs to build momentum by driving back and forth to reach the flag at the top of the hill.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Training
Train the agent:
```bash
python train.py
```

The training will:
- Run for 500 episodes by default
- Save checkpoints every 50 episodes
- Save the final model as `mountaincar_dqn_final.pth`
- Generate training metrics plot

### Testing
Test the trained agent:
```bash
python test.py
```

Options:
- `--model`: Specify model path (default: `mountaincar_dqn_final.pth`)
- `--episodes`: Number of test episodes (default: 5)
- `--no-render`: Disable visualization

Example:
```bash
python test.py --model mountaincar_dqn_ep250.pth --episodes 10
```

## Project Structure

- `agent.py`: DQN agent implementation with experience replay
- `train.py`: Training script
- `test.py`: Testing/evaluation script
- `requirements.txt`: Python dependencies

## Algorithm

This implementation uses Deep Q-Network (DQN) with:
- Experience replay buffer
- Target network
- Epsilon-greedy exploration
- Reward shaping for faster learning

## Hyperparameters

- Learning rate: 0.001
- Discount factor (gamma): 0.99
- Epsilon decay: 0.995
- Batch size: 64
- Replay buffer size: 10,000
