import flappy_bird_gymnasium
import gymnasium as gym
import torch
import dqn as DQN
import itertools
import random
import os
import yaml
import torch.nn as nn
import torch.optim as optim
from experience_relay import Replaymemory
import argparse

# Uses the experience memory during training

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)

class Agent:
    def __init__(self, params_set):
        self.params_set = params_set

        with open("parameter.yaml", "r") as f:
            all_params_set = yaml.safe_load(f)
            params = all_params_set[params_set]

        self.alpha = params["alpha"]
        self.gamma = params["gamma"]

        self.mini_batch_size = params["mini_batch_size"]
        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]

        self.network_sync_rate = params["network_sync_rate"]
        self.reward_threshold = params["reward_threshold"]
        self.relay_memory_size = params["relay_memory_size"]
        self.loss_fn=nn.MSELoss()

        self.optimizer = None  # Placeholder for optimizer, will be initialized later
        
        self.LOG_FILE = os.path.join(RUNS_DIR,f"{self.params_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR,f"{self.params_set}.pt")
    
    
    def run(self, is_training=True, render=False):
        # Show rendering only during testing
        env = gym.make(
            "FlappyBird-v0",
            render_mode="human" if render else None
        )

        num_states = env.observation_space.shape[0]  # Input dimensions
        num_actions = env.action_space.n  # Output dimensions

        policy_dqn = DQN.DQN(
            state_dim=num_states,
            actions_dim=num_actions
        ).to(device)

        state, _ = env.reset()

        if is_training:
            replay_memory = Replaymemory(self.relay_memory_size )
            epsilon = self.epsilon_init

            target_dqn = DQN.DQN(state_dim=num_states, actions_dim=num_actions).to(device)
            # copy the weiht and the bias values from policy => target
            target_dqn.load_state_dict(policy_dqn.state_dict())

            steps = 0
            
            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)
            best_reward = float('-inf')
        else:
            #best policy load
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE))
            policy_dqn.eval()  # Set the model to evaluation mode   
            
        for episode in itertools.count():
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float32).to(device)

            episode_reward = 0
            terminated = False

            while (not terminated and episode_reward < self.reward_threshold):
                if is_training and random.random() < epsilon:
                    # Exploration: choose a random action
                    action = env.action_space.sample()
                    # action = torch.tensor(action, dtype=torch.long).to(device)
                else:
                    with torch.no_grad():
                        action = policy_dqn(state.unsqueeze(dim=0)).squeeze(0).argmax().item()  # Exploitation: choose the best action
                action = torch.tensor(action, dtype=torch.long).to(device) 
                # (Feed the observation to your agent here)
                # action = env.action_space.sample()

                # Processing:
                next_state, reward, terminated, truncated, info = env.step(action.item())

                #creete the tensor
                reward = torch.tensor(reward, dtype=torch.float32).to(device)
                next_state = torch.tensor(next_state, dtype=torch.float32).to(device)
                # state = torch.tensor(state, dtype=torch.float32).to(device)
                # Store experience in replay memory
                if is_training:
                    replay_memory.append(
                        (state, action, next_state, reward, terminated)
                    )
                    steps += 1

                state = next_state
                episode_reward += reward

            print(
                f"Episode: {episode + 1}, "
                f"total reward: {episode_reward}",
                f"epsilon: {epsilon}"
            )
            if is_training:
                #epsilon decay
                epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)

                if episode_reward > best_reward:
                    log_mess= f"best reward={episode_reward} at episode={episode + 1}"


                    with open(self.LOG_FILE, "a") as f:
                        f.write(log_mess + "\n")

                        torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                        best_reward = episode_reward



                
            if is_training and len(replay_memory) >= self.mini_batch_size:
                #getting sample sizes
                mini_batch = replay_memory.sample(self.mini_batch_size)

                self.optimize(mini_batch, policy_dqn, target_dqn)

                #sync the network
                if steps > self.network_sync_rate:
                    target_dqn.load_state_dict(policy_dqn.state_dict())
                    steps = 0

        # env.close() stops manually

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # get batch of experiences
        states, actions, next_states, rewards, terminations = zip(*mini_batch)

        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device)

        # calculate target Q-values - if terminations=true => zero
        with torch.no_grad():
            target_q = rewards + (1 - terminations) * self.gamma * target_dqn(next_states).max(dim=1)[0]

        # calculate y_pred i.e. Q-value from current policy
        current_q = policy_dqn(states).gather(
            dim=1,
            index=actions.unsqueeze(dim=1)
        ).squeeze()

        # compute loss
        loss = self.loss_fn(current_q, target_q)

        # optimize model
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


if __name__ == "__main__":
    #parse command line inputs
    parser = argparse.ArgumentParser(description="DQN Agent for Flappy Bird")
    parser.add_argument('hyperparameters',help='')
    parser.add_argument('--train', action='store_true', help='Training mode')
    args = parser.parse_args()


    dql=Agent(params_set=args.hyperparameters)

    if args.train:
        dql.run(is_training=True)
    else:
        dql.run(is_training=False, render=True) 