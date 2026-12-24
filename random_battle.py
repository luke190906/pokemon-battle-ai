import asyncio
from poke_env.player import RandomPlayer


async def main():
    # Two bots that pick a random legal move every turn
    player_1 = RandomPlayer(battle_format="gen9randombattle", max_concurrent_battles=10)
    player_2 = RandomPlayer(battle_format="gen9randombattle", max_concurrent_battles=10)

    # Make them play 100 battles against each other
    await player_1.battle_against(player_2, n_battles=100)

    print(f"Player 1 won {player_1.n_won_battles} out of 100 battles")


asyncio.run(main())