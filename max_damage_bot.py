import asyncio
from poke_env.player import Player, RandomPlayer


class MaxDamagePlayer(Player):
    def choose_move(self, battle):
        # If we have attacking moves available, pick the strongest one
        if battle.available_moves:
            best_move = max(
                battle.available_moves,
                key=lambda move: self.score_move(move, battle),
            )
            return self.create_order(best_move)

        # Otherwise (e.g. we must switch), pick a random legal action
        return self.choose_random_move(battle)

    def score_move(self, move, battle):
        me = battle.active_pokemon
        opponent = battle.opponent_active_pokemon

        power = move.base_power
        effectiveness = opponent.damage_multiplier(move)   # 0, 0.25, 0.5, 1, 2 or 4
        stab = 1.5 if move.type in me.types else 1.0

        return power * effectiveness * stab


async def main():
    smart_bot = MaxDamagePlayer(battle_format="gen9randombattle", max_concurrent_battles=10)
    random_bot = RandomPlayer(battle_format="gen9randombattle", max_concurrent_battles=10)

    await smart_bot.battle_against(random_bot, n_battles=100)

    print(f"Max-damage bot won {smart_bot.n_won_battles} out of 100 vs random")


if __name__ == "__main__":
    asyncio.run(main())
