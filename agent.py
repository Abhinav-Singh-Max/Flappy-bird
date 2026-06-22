import flappy_bird_gymnasium
import gymnasium as gym
from dqn import DQN
from experience_replay import ReplayMemory

import itertools
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import random
import argparse
import os

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)


class Agent:

    def __init__(self, param_set):

        self.param_set = param_set

        with open("parameter.yaml", "r") as f:
            all_param_sets = yaml.safe_load(f)
            params = all_param_sets[param_set]

        self.alpha = params["alpha"]
        self.gamma = params["gamma"]

        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]

        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]

        self.network_sync_rate = params["network_sync_rate"]
        self.reward_threshold = params["reward_threshold"]

        self.loss_fn = nn.MSELoss()
        self.optimizer = None

        self.LOG_FILE = os.path.join(
            RUNS_DIR,
            f"{self.param_set}.log"
        )

        self.MODEL_FILE = os.path.join(
            RUNS_DIR,
            f"{self.param_set}.pt"
        )

    def run(self, is_training=True, render=False):

        env = gym.make(
            "FlappyBird-v0",
            render_mode="human" if render else None
        )

        num_states = env.observation_space.shape[0]
        num_actions = env.action_space.n

        policy_dqn = DQN(
            num_states,
            num_actions
        ).to(device)

        if is_training:

            memory = ReplayMemory(
                self.replay_memory_size
            )

            epsilon = self.epsilon_init

            target_dqn = DQN(
                num_states,
                num_actions
            ).to(device)

            target_dqn.load_state_dict(
                policy_dqn.state_dict()
            )

            steps = 0

            self.optimizer = optim.Adam(
                policy_dqn.parameters(),
                lr=self.alpha
            )

            best_reward = float("-inf")

        else:

            policy_dqn.load_state_dict(
                torch.load(
                    self.MODEL_FILE,
                    map_location=device
                )
            )

            policy_dqn.eval()

        for episode in range(100000):

            state, _ = env.reset()

            state = torch.tensor(
                state,
                dtype=torch.float32,
                device=device
            )

            episode_reward = 0
            terminated = False

            while (
                not terminated
                and episode_reward < self.reward_threshold
            ):

                if is_training and random.random() < epsilon:

                    action = env.action_space.sample()

                else:

                    with torch.no_grad():

                        action = (
                            policy_dqn(
                                state.unsqueeze(0)
                            )
                            .squeeze()
                            .argmax()
                        )

                next_state, reward, terminated, truncated, _ = env.step(
                    action.item()
                    if torch.is_tensor(action)
                    else action
                )

                terminated = terminated or truncated

                episode_reward += reward

                reward_tensor = torch.tensor(
                    reward,
                    dtype=torch.float32,
                    device=device
                )

                next_state_tensor = torch.tensor(
                    next_state,
                    dtype=torch.float32,
                    device=device
                )

                if is_training:

                    action_tensor = torch.tensor(
                        action,
                        dtype=torch.long,
                        device=device
                    )

                    memory.append(
                        (
                            state,
                            action_tensor,
                            next_state_tensor,
                            reward_tensor,
                            terminated
                        )
                    )

                    steps += 1

                state = next_state_tensor

            print(
                f"Episode {episode + 1} |"
                f"Reward={episode_reward:.2f} |"
                f"epsilon={epsilon}"
            )

            if is_training:

                epsilon = max(
                    epsilon * self.epsilon_decay,
                    self.epsilon_min
                )

                if episode_reward > best_reward:

                    with open(
                        self.LOG_FILE,
                        "a"
                    ) as f:

                        f.write(
                            f"Best reward = {episode_reward} "
                            f"Episode = {episode + 1}\n"
                        )

                    torch.save(
                        policy_dqn.state_dict(),
                        self.MODEL_FILE
                    )

                    best_reward = episode_reward

                if len(memory) > self.mini_batch_size:

                    mini_batch = memory.sample(
                        self.mini_batch_size
                    )

                    self.optimize(
                        mini_batch,
                        policy_dqn,
                        target_dqn
                    )

                    if steps > self.network_sync_rate:

                        target_dqn.load_state_dict(
                            policy_dqn.state_dict()
                        )

                        steps = 0

        env.close()

    def optimize(
        self,
        mini_batch,
        policy_dqn,
        target_dqn
    ):

        states, actions, next_states, rewards, terminations = zip(
            *mini_batch
        )

        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)

        terminations = torch.tensor(
            terminations,
            dtype=torch.float32,
            device=device
        )

        with torch.no_grad():

            target_q = (
                rewards
                + (
                    1 - terminations
                )
                * self.gamma
                * target_dqn(next_states)
                .max(dim=1)[0]
            )

        current_q = (
            policy_dqn(states)
            .gather(
                dim=1,
                index=actions.unsqueeze(1)
            )
            .squeeze()
        )

        loss = self.loss_fn(
            current_q,
            target_q
        )

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train or test model"
    )

    parser.add_argument(
        "hyperparameters"
    )

    parser.add_argument(
        "--train",
        action="store_true"
    )

    args = parser.parse_args()

    dql = Agent(
        param_set=args.hyperparameters
    )

    if args.train:
        dql.run(is_training=True)
    else:
        dql.run(
            is_training=False,
            render=True
        )