import asyncio
import os

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from poke_env.environment import SingleAgentWrapper
from poke_env.player import RandomPlayer, SimpleHeuristicsPlayer

from max_damage_bot import MaxDamagePlayer
from heuristic_bot import HeuristicPlayer
from rl_bot_v3 import BATTLE_FORMAT, MaskedActorCriticPolicy, RLPlayer, TrainingEnv

TRAIN_STEPS = 300_000
MODEL_NAME = "ppo_v4"

# One training battle runs against each of these at the same time
SPARRING_PARTNERS = [SimpleHeuristicsPlayer, HeuristicPlayer, MaxDamagePlayer]


def make_env(opponent_class):
    def _init():
        env = TrainingEnv(battle_format=BATTLE_FORMAT, log_level=40, open_timeout=None)
        opponent = opponent_class(battle_format=BATTLE_FORMAT, start_listening=False)
        return Monitor(SingleAgentWrapper(env, opponent))
    return _init


def train():
    env = SubprocVecEnv([make_env(cls) for cls in SPARRING_PARTNERS])
    model = PPO(
        MaskedActorCriticPolicy, env,
        learning_rate=3e-4, n_steps=1024, batch_size=128, gamma=0.99, ent_coef=0.01,
        device="cpu", verbose=1,
    )
    model.learn(TRAIN_STEPS)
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
