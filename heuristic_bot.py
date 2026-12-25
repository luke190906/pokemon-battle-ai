import asyncio
from poke_env.player import Player, RandomPlayer
from max_damage_bot import MaxDamagePlayer


def known_types(pokemon):
    # A Pokemon has one or two types; ignore the empty second slot
    return [t for t in pokemon.types if t is not None]


def matchup_score(me, opponent):
    """Positive = good for me, negative = bad for me."""
    # How hard can MY types hit the opponent? (best of my types)
    offense = max(opponent.damage_multiplier(t) for t in known_types(me))
    # How hard can the OPPONENT's types hit me? (best of their types)
    defense = max(me.damage_multiplier(t) for t in known_types(opponent))
    return offense - defense


class HeuristicPlayer(Player):
    def choose_move(self, battle):
        me = battle.active_pokemon
        opponent = battle.opponent_active_pokemon

        if opponent is None:
            return self.choose_random_move(battle)

        # 1. Forced to switch (our Pokemon fainted): send in the best matchup
        if not battle.available_moves:
            if battle.available_switches:
                best = max(battle.available_switches, key=lambda p: matchup_score(p, opponent))
                return self.create_order(best)
            return self.choose_random_move(battle)

        # 2. Losing the matchup badly? Switch to a clearly better teammate
        current = matchup_score(me, opponent)
        if battle.available_switches and current <= -1 and me.current_hp_fraction > 0.3:
            best_switch = max(battle.available_switches, key=lambda p: matchup_score(p, opponent))
            if matchup_score(best_switch, opponent) > current + 1:
                return self.create_order(best_switch)

        # 3. Otherwise attack with the move that has the best EXPECTED damage
        best_move = max(battle.available_moves, key=lambda m: self.expected_damage(m, me, opponent))
        return self.create_order(best_move)

    def expected_damage(self, move, me, opponent):
        power = move.base_power
        effectiveness = opponent.damage_multiplier(move)
        stab = 1.5 if move.type in me.types else 1.0
        accuracy = move.accuracy  # 1.0 = never misses, 0.7 = hits 70% of the time
        return power * effectiveness * stab * accuracy


async def main():
    n = 500
    heuristic = HeuristicPlayer(battle_format="gen9randombattle", max_concurrent_battles=10)
    max_damage = MaxDamagePlayer(battle_format="gen9randombattle", max_concurrent_battles=10)
    random_bot = RandomPlayer(battle_format="gen9randombattle", max_concurrent_battles=10)

    await heuristic.battle_against(random_bot, n_battles=n)
    print(f"Heuristic vs Random:     {heuristic.n_won_battles}/{n}")

    heuristic.reset_battles()
    await heuristic.battle_against(max_damage, n_battles=n)
    print(f"Heuristic vs Max-damage: {heuristic.n_won_battles}/{n}")


if __name__ == "__main__":
    asyncio.run(main())
