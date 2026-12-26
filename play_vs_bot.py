import asyncio
from poke_env import AccountConfiguration
from heuristic_bot import HeuristicPlayer


async def main():
    bot = HeuristicPlayer(
        account_configuration=AccountConfiguration("LukeBot", None),
        battle_format="gen9randombattle",
    )
    print("LukeBot is online. Challenge it at http://localhost:8000 (Random Battle).")
    await bot.accept_challenges(None, 5)   # accept 1 challenge from anyone
    print("Battle finished. Bot won:", bot.n_won_battles == 1)


if __name__ == "__main__":
    asyncio.run(main())
