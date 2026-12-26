import asyncio
import os

import numpy as np
import torch
from gymnasium.spaces import Box
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import SubprocVecEnv

from poke_env.data import GenData
from poke_env.environment import SingleAgentWrapper, SinglesEnv
from poke_env.player import DefaultBattleOrder, Player, RandomPlayer, SimpleHeuristicsPlayer

from max_damage_bot import MaxDamagePlayer
from heuristic_bot import HeuristicPlayer, matchup_score

BATTLE_FORMAT = "gen9randombattle"
N_FEATURES = 44
TRAIN_STEPS = 1_000_000
MODEL_NAME = "ppo_v5"
SPARRING_PARTNERS = [SimpleHeuristicsPlayer, HeuristicPlayer, MaxDamagePlayer]


def type_multiplier(move, target, battle):
    return move.type.damage_multiplier(
        target.type_1, target.type_2, type_chart=GenData.from_gen(battle.gen).type_chart
    )


def expected_damage(move, attacker, target, battle):
    """Same signal the heuristic bot uses: power x effectiveness x STAB x accuracy (scaled)."""
    if target is None:
        return 0.0
    stab = 1.5 if move.type in attacker.types else 1.0
    value = (move.base_power / 100) * type_multiplier(move, target, battle) * stab * move.accuracy
    return float(np.clip(value / 4, 0, 4))


# ---------- What the bot SEES: 44 numbers ----------
def embed_battle(battle):
    me = battle.active_pokemon
    opp = battle.opponent_active_pokemon

    # 1) Moves (same order as move actions 6-9): power, effectiveness, STAB, accuracy, expected damage
    move_feats = []
    known_moves = list(me.moves.values())[:4] if me else []
    available_ids = {m.id for m in battle.available_moves}
    for i in range(4):
        if i < len(known_moves) and known_moves[i].id in available_ids:
            move = known_moves[i]
            eff = type_multiplier(move, opp, battle) if opp is not None else 1.0
            stab = 1.0 if move.type in me.types else 0.0
            move_feats += [move.base_power / 100, eff, stab, move.accuracy,
                           expected_damage(move, me, opp, battle)]
        else:
            move_feats += [-1.0, 0.0, 0.0, 0.0, 0.0]

    # 2) Team slots (same order as switch actions 0-5): HP, matchup, best expected damage
    team_feats = []
    team = list(battle.team.values())
    for i in range(6):
        if i < len(team) and not team[i].fainted:
            mon = team[i]
            if opp is not None:
                best = max((expected_damage(m, mon, opp, battle) for m in mon.moves.values()), default=0.0)
                team_feats += [mon.current_hp_fraction, matchup_score(mon, opp) / 4, best]
            else:
                team_feats += [mon.current_hp_fraction, 0.0, 0.0]
        else:
            team_feats += [0.0, 0.0, 0.0]

    # 3) Overall battle state
    my_hp = me.current_hp_fraction if me else 0.0
    opp_hp = opp.current_hp_fraction if opp else 0.0
    fainted_mine = sum(m.fainted for m in battle.team.values()) / 6
    fainted_theirs = sum(m.fainted for m in battle.opponent_team.values()) / 6
    if me is not None and opp is not None:
        speed = float(np.clip((me.base_stats["spe"] - opp.base_stats["spe"]) / 100, -1, 1))
        current = matchup_score(me, opp) / 4
    else:
        speed, current = 0.0, 0.0

    return np.array(
        move_feats + team_feats + [my_hp, opp_hp, fainted_mine, fainted_theirs, speed, current],
        dtype=np.float32,
    )


# ---------- Bigger neural network (128 x 128), illegal actions masked ----------
class FeaturesExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=N_FEATURES)

    def forward(self, obs):
        return obs["observation"]


class MaskedActorCriticPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, net_arch=[128, 128], features_extractor_class=FeaturesExtractor)

    def forward(self, obs, deterministic=False):
        self._mask = obs["action_mask"]
        return super().forward(obs, deterministic)

    def evaluate_actions(self, obs, actions):
        self._mask = obs["action_mask"]
        return super().evaluate_actions(obs, actions)

    def _get_action_dist_from_latent(self, latent_pi):
        logits = self.action_net(latent_pi)
        mask = torch.where(self._mask == 1, 0, float("-inf"))
        return self.action_dist.proba_distribution(logits + mask)


class TrainingEnv(SinglesEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.observation_spaces = {
            agent: Box(-1, 4, shape=(N_FEATURES,), dtype=np.float32) for agent in self.possible_agents
        }

    def calc_reward(self, battle) -> float:
        return self.reward_computing_helper(
            battle, fainted_value=2.0, hp_value=1.0, status_value=0.5, victory_value=30.0
        )

    def embed_battle(self, battle):
        return embed_battle(battle)


def make_env(opponent_class):
    def _init():
        env = TrainingEnv(battle_format=BATTLE_FORMAT, log_level=40, open_timeout=None)
        opponent = opponent_class(battle_format=BATTLE_FORMAT, start_listening=False)
        return Monitor(SingleAgentWrapper(env, opponent))
    return _init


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
    env = SubprocVecEnv([make_env(cls) for cls in SPARRING_PARTNERS])
    model = PPO(
        MaskedActorCriticPolicy, env,
        learning_rate=3e-4, n_steps=1024, batch_size=128, gamma=0.99, ent_coef=0.01,
        device="cpu", verbose=1,
    )
    checkpoints = CheckpointCallback(
        save_freq=200_000 // len(SPARRING_PARTNERS), save_path="models/checkpoints", name_prefix=MODEL_NAME
    )
    model.learn(TRAIN_STEPS, callback=checkpoints)
    env.close()
    os.makedirs("models", exist_ok=True)
    model.save(f"models/{MODEL_NAME}")
    print(f"Saved model to models/{MODEL_NAME}.zip")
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
    print(f"--- {MODEL_NAME} win rates ---")
    for opp in opponents:
        print(f"vs {opp.username}: {round(100 * opp.n_lost_battles / opp.n_finished_battles)}%")


if __name__ == "__main__":
    trained = train()
    evaluate(trained)
