import asyncio
import csv
import itertools
import os
import time

from stable_baselines3 import PPO
from tabulate import tabulate
from poke_env import AccountConfiguration
from poke_env.player import RandomPlayer

import rl_bot
import rl_bot_v3
import rl_bot_v5
from max_damage_bot import MaxDamagePlayer
from heuristic_bot import HeuristicPlayer

N_BATTLES = 500
FORMAT = "gen9randombattle"


def settings(name):
    return dict(
        account_configuration=AccountConfiguration(name, None),
        battle_format=FORMAT,
        max_concurrent_battles=10,
    )


def make_players():
    players = {
        "Random": RandomPlayer(**settings("Random-bot")),
        "MaxDamage": MaxDamagePlayer(**settings("MaxDamage-bot")),
        "Heuristic": HeuristicPlayer(**settings("Heuristic-bot")),
    }
    # Each RL model must use the same "vision" (embed_battle) it was trained with
    for version, module in [("v1", rl_bot), ("v2", rl_bot), ("v3", rl_bot_v3), ("v4", rl_bot_v3), ("v5", rl_bot_v5)]:
        model = PPO.load(
            f"models/ppo_{version}",
            device="cpu",
            custom_objects={"policy_class": module.MaskedActorCriticPolicy},
        )
        players[f"RL-{version}"] = module.RLPlayer(policy=model.policy, **settings(f"RL-{version}-bot"))
    return players


async def run_tournament():
    players = make_players()
    names = list(players)
    win_rate = {a: {} for a in names}

    for a, b in itertools.combinations(names, 2):
        pa, pb = players[a], players[b]
        pa.reset_battles()
        pb.reset_battles()
        start = time.time()
        await pa.battle_against(pb, n_battles=N_BATTLES)
        win_rate[a][b] = pa.n_won_battles / N_BATTLES
        win_rate[b][a] = pb.n_won_battles / N_BATTLES
        print(f"{a:>10} vs {b:<10} {pa.n_won_battles:>4} - {pb.n_won_battles:<4} ({time.time() - start:.0f}s)")

    return names, win_rate


def main():
    names, win_rate = asyncio.run(run_tournament())

    rows = []
    for a in names:
        others = [win_rate[a][b] for b in names if b != a]
        average = 100 * sum(others) / len(others)
        cells = ["-" if a == b else f"{100 * win_rate[a][b]:.0f}%" for b in names]
        rows.append([a] + cells + [average])
    rows.sort(key=lambda r: r[-1], reverse=True)

    print("\nWin rate of ROW bot vs COLUMN bot (" + str(N_BATTLES) + " battles each)\n")
    table = [r[:-1] + [f"{r[-1]:.1f}%"] for r in rows]
    print(tabulate(table, headers=["Bot"] + names + ["Average"], tablefmt="github"))

    os.makedirs("results", exist_ok=True)
    with open("results/benchmark.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bot"] + names + ["average"])
        for a in names:
            writer.writerow([a] + ["" if a == b else round(win_rate[a][b], 4) for b in names]
                            + [round(sum(win_rate[a][b] for b in names if b != a) / (len(names) - 1), 4)])
    print("\nSaved results/benchmark.csv")


if __name__ == "__main__":
    main()
