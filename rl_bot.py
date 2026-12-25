import asyncio
import os

import numpy as np
import torch
from gymnasium.spaces import Box
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import SubprocVecEnv

from poke_env.battle import AbstractBattle
from poke_env.data import GenData
from poke_env.environment import SingleAgentWrapper, SinglesEnv
from poke_env.player import DefaultBattleOrder, Player, RandomPlayer, SimpleHeuristicsPlayer

from max_damage_bot import MaxDamagePlayer
from heuristic_bot import HeuristicPlayer

BATTLE_FORMAT = "gen9randombattle"
N_FEATURES = 12
TRAIN_STEPS = 300_000


# ---------- 1. What the bot SEES: 12 numbers describing the battle ----------
def embed_battle(battle: AbstractBattle):
    moves_base_power = -np.ones(4)      # -1 = no move in that slot
    moves_dmg_multiplier = np.ones(4)
    for i, move in enumerate(battle.available_moves):
        moves_base_power[i] = move.base_power / 100
        if battle.opponent_active_pokemon is not None:
            moves_dmg_multiplier[i] = move.type.damage_multiplier(
                battle.opponent_active_pokemon.type_1,
                battle.opponent_active_pokemon.type_2,
                type_chart=GenData.from_gen(battle.gen).type_chart,
            )
    fainted_mine = len([m for m in battle.team.values() if m.fainted]) / 6
    fainted_theirs = len([m for m in battle.opponent_team.values() if m.fainted]) / 6
    my_hp = battle.active_pokemon.current_hp_fraction if battle.active_pokemon else 0.0
    their_hp = battle.opponent_active_pokemon.current_hp_fraction if battle.opponent_active_pokemon else 0.0
    return np.concatenate(
        [moves_base_power, moves_dmg_multiplier, [fainted_mine, fainted_theirs], [my_hp, their_hp]],
        dtype=np.float32,
    )


# ---------- 2. The neural network, with illegal actions masked out ----------
class FeaturesExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=N_FEATURES)

    def forward(self, obs):
        return obs["observation"]


class MaskedActorCriticPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, net_arch=[64, 64], features_extractor_class=FeaturesExtractor)

    def forward(self, obs, deterministic=False):
        self._mask = obs["action_mask"]
        return super().forward(obs, deterministic)

    def evaluate_actions(self, obs, actions):
        self._mask = obs["action_mask"]
        return super().evaluate_actions(obs, actions)

    def _get_action_dist_from_latent(self, latent_pi):
        logits = self.action_net(latent_pi)
        mask = torch.where(self._mask == 1, 0, float("-inf"))   # illegal actions -> impossible
        return self.action_dist.proba_distribution(logits + mask)


# ---------- 3. The training environment: rewards + opponent ----------
class TrainingEnv(SinglesEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.observation_spaces = {
            agent: Box(-1, 4, shape=(N_FEATURES,), dtype=np.float32) for agent in self.possible_agents
        }

    @classmethod
    def create_env(cls):
        env = cls(battle_format=BATTLE_FORMAT, log_level=40, open_timeout=None)
        opponent = SimpleHeuristicsPlayer(start_listening=False)   # who it practises against
        return Monitor(SingleAgentWrapper(env, opponent))

    def calc_reward(self, battle) -> float:
        return self.reward_computing_helper(
            battle, fainted_value=2.0, hp_value=1.0, status_value=0.5, victory_value=30.0
        )

    def embed_battle(self, battle):
        return embed_battle(battle)


# ---------- 4. A player that uses the trained network to battle ----------
class RLPlayer(Player):
    def __init__(self, policy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.policy = policy

    def choose_move(self, battle):
        if battle.wait:
            return DefaultBattleOrder()
        obs = embed_battle(battle)
        mask = np.array(SinglesEnv.get_action_mask(battle))
        with torch.no_grad():
            obs_dict = {
                "observation": torch.as_tensor(obs).unsqueeze(0),
                "action_mask": torch.as_tensor(mask).unsqueeze(0),
            }
            action, _, _ = self.policy.forward(obs_dict, deterministic=True)
        return SinglesEnv.action_to_order(action.cpu().numpy()[0], battle)


def train():
    env = SubprocVecEnv([TrainingEnv.create_env for _ in range(2)])   # 2 battles in parallel
    model = PPO(
        MaskedActorCriticPolicy, env,
        learning_rate=3e-4, n_steps=1536, batch_size=128, gamma=0.99, ent_coef=0.01,
        device="cpu", verbose=1,
    )
    model.learn(TRAIN_STEPS)
    env.close()

    os.makedirs("models", exist_ok=True)
    model.save("models/ppo_v2")
    print("Saved model to models/ppo_v2.zip")
    return model


def evaluate(model, n=100):
    agent = RLPlayer(policy=model.policy, battle_format=BATTLE_FORMAT, max_concurrent_battles=10)
    opponents = [
        RandomPlayer(battle_format=BATTLE_FORMAT, max_concurrent_battles=10),
        MaxDamagePlayer(battle_format=BATTLE_FORMAT, max_concurrent_battles=10),
        HeuristicPlayer(battle_format=BATTLE_FORMAT, max_concurrent_battles=10),
        SimpleHeuristicsPlayer(battle_format=BATTLE_FORMAT, max_concurrent_battles=10),
    ]
    asyncio.run(agent.battle_against(*opponents, n_battles=n))
    print("--- RL bot win rates ---")
    for opp in opponents:
        print(f"vs {opp.username}: {round(100 * opp.n_lost_battles / opp.n_finished_battles)}%")


if __name__ == "__main__":
    trained = train()
    evaluate(trained)
