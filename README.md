# Pokémon Battle AI 🎮🤖

AI agents that battle on **Pokémon Showdown**, from hand-written rules to **reinforcement learning (PPO)**, compared in a **10,500-battle round-robin tournament**.

![Me battling my heuristic bot on a local Showdown server (it won)](results/demo.gif)

---

## 🏆 Results

Every bot played every other bot **500 times** (`gen9randombattle`, random teams).


![Round-robin tournament results](results/benchmark_chart.png)

| Rank | Bot | Type | Avg. win rate |
|---|---|---|---|
| 🥇 | **Heuristic** | Hand-written rules | **74.0%** |
| 🥈 | **RL-v3** | PPO, 34-feature observation | **63.1%** |
| 🥉 | RL-v4 | PPO, mixed sparring partners | 62.4% |
| 4 | Max-damage | Greedy rule | 55.2% |
| 5 | RL-v2 | PPO, 300k steps | 51.5% |
| 6 | RL-v1 | PPO baseline, 98k steps | 41.5% |
| 7 | Random | Baseline | 2.3% |
| – | RL-v5 | PPO, 44 features, 1M steps | *training* |

<details>
<summary>Full head-to-head table (row bot's win rate vs column bot)</summary>

| Bot | Random | MaxDamage | Heuristic | RL-v1 | RL-v2 | RL-v3 | RL-v4 |
|---|---|---|---|---|---|---|---|
| Heuristic | 98% | 68% | – | 81% | 74% | 61% | 62% |
| RL-v3 | 99% | 58% | 39% | 72% | 61% | – | 49% |
| RL-v4 | 98% | 57% | 38% | 70% | 60% | 51% | – |
| MaxDamage | 98% | – | 32% | 63% | 52% | 42% | 43% |
| RL-v2 | 98% | 48% | 26% | 60% | – | 39% | 40% |
| RL-v1 | 95% | 37% | 19% | – | 40% | 28% | 30% |
| Random | – | 2% | 2% | 5% | 2% | 1% | 2% |

</details>

---

## 🔍 Key findings

1. **Better observations beat more training.** Tripling training steps (v1 → v2) added **+10 points**. Expanding the observation from 12 to 34 features at the *same* number of steps (v2 → v3) added **+11.6**, the largest single gain.
2. **Mixed sparring partners didn't help.** Training against three opponents instead of one (v3 → v4) produced no measurable change: the two split **49–51** head to head.
3. **Domain knowledge is hard to beat.** A ~50-line heuristic (type matchups, accuracy-weighted damage, smart switching) beats every RL agent (61–81%).
4. **Small samples mislead.** With 100 battles, switching seemed to *hurt* the heuristic bot (63% vs 70%). Re-running with 500 battles showed it actually **helps** (68.0% vs 64.6%). All final results use 500+ battles.
5. **Fixed an observation/action mismatch.** poke-env's move actions (6–9) follow a Pokémon's *known-move* order, but the reference example builds move features from `available_moves`. When a move is disabled or out of PP, the two lists misalign. v3+ builds features in action order.

---

## 🤖 The bots

| Bot | How it decides |
|---|---|
| **Random** | Picks any legal action |
| **Max-damage** | Picks the move with the highest `power × type effectiveness × STAB` |
| **Heuristic** | Switches out of bad type matchups, sends in the best counter after a faint, and weighs damage by accuracy |
| **RL-v1** | PPO agent, 12-number observation, 98k training steps |
| **RL-v2** | Same as v1, 300k steps |
| **RL-v3** | 34-number observation: moves (power, effectiveness, STAB, accuracy), all 6 team slots (HP, type matchup), speed, current matchup |
| **RL-v4** | v3 trained against three opponents in parallel |
| **RL-v5** | 44-number observation (adds expected damage per move and per teammate), 128×128 network, 1M steps |

---

## 🧠 How the RL agent works

```
        ┌────────── observation (34 numbers) ──────────┐
        ▼                                               │
  Neural network (PPO) ──── action (move or switch) ──► Battle
        ▲                                               │
        └────────── reward (+30 win, KOs, HP) ──────────┘
```

- **Algorithm:** Proximal Policy Optimization (Stable-Baselines3)
- **Action masking:** illegal actions get a logit of −∞, so the agent never picks them
- **Reward:** +30 for a win, plus shaped rewards for knock-outs (2.0), HP (1.0) and status (0.5)
- **Training:** self-hosted Showdown server with rate limits disabled, 2–3 battles in parallel

---

## 📁 Project structure

```
random_battle.py     # setup check: random vs random
max_damage_bot.py    # greedy max-damage bot
heuristic_bot.py     # rule-based bot with matchup-aware switching
rl_bot.py            # PPO v1/v2 (12-feature observation)
rl_bot_v3.py         # PPO v3 (34-feature observation)
rl_bot_v4.py         # PPO v4 (mixed sparring partners)
rl_bot_v5.py         # PPO v5 (44 features, 1M steps)
benchmark.py         # round-robin tournament
models/              # trained PPO models
results/             # benchmark results (CSV)
```

---

## ▶️ Run it yourself

**Requirements:** Python 3.10+, Node.js

```bash
# 1. Start a local Pokémon Showdown server
git clone https://github.com/smogon/pokemon-showdown.git
cd pokemon-showdown
npm install
cp config/config-example.js config/config.js
node pokemon-showdown start --no-security

# 2. In another terminal, set up this project
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install poke-env stable-baselines3

# 3. Run a bot or the tournament
python heuristic_bot.py
python benchmark.py
```

---

## 🛠️ Tech stack

Python · PyTorch · Stable-Baselines3 (PPO) · poke-env · Gymnasium · Node.js · Pokémon Showdown

## 📚 What I learned

- Designing observations and rewards matters more than raw training time in RL
- Running ablations to measure what each change is actually worth
- Why sample size matters when comparing agents
- Reading library source code to find subtle bugs

## 🔜 Next steps

- Self-play training (agent vs past versions of itself)
- Predicting the opponent's hidden moves and items
- Testing against human players on the public Showdown ladder

---

*Built with [poke-env](https://github.com/hsahovic/poke-env) and [Pokémon Showdown](https://github.com/smogon/pokemon-showdown). Pokémon is a trademark of Nintendo / Game Freak. This is a non-commercial learning project.*