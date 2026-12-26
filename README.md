# Pokémon Battle AI 🎮🤖

AI agents that battle on **Pokémon Showdown**, from hand-written rules to **reinforcement learning (PPO)**, compared in a **14,000-battle round-robin tournament**.

![Me battling my heuristic bot on a local Showdown server (it won)](results/demo.gif)

---

## 🏆 Results

Every bot played every other bot **500 times** (`gen9randombattle`, random teams).

![Round-robin tournament results](results/benchmark_chart.png)

| Rank | Bot | Type | Avg. win rate |
|---|---|---|---|
| 🥇 | **Heuristic** | Hand-written rules | **69.7%** |
| 🥈 | **RL-v5** | PPO, 44 features, 128×128 network, 1M steps | **69.3%** |
| 🥉 | RL-v3 | PPO, 34-feature observation | 58.5% |
| 4 | RL-v4 | PPO, mixed sparring partners | 58.3% |
| 5 | Max-damage | Greedy rule | 52.4% |
| 6 | RL-v2 | PPO, 300k steps | 49.1% |
| 7 | RL-v1 | PPO baseline, 98k steps | 40.4% |
| 8 | Random | Baseline | 2.4% |

**Head to head, RL-v5 beat the heuristic bot 259–241 (52%).** With 500 battles the margin of error is about ±4.4 points, so this is a **statistical tie**: the learned agent has caught up with the hand-written expert.

<details>
<summary>Full head-to-head table (row bot's win rate vs column bot)</summary>

| Bot | Random | MaxDamage | Heuristic | RL-v1 | RL-v2 | RL-v3 | RL-v4 | RL-v5 |
|---|---|---|---|---|---|---|---|---|
| Heuristic | 99% | 72% | – | 77% | 70% | 61% | 61% | 48% |
| RL-v5 | 97% | 69% | 52% | 73% | 66% | 63% | 65% | – |
| RL-v3 | 98% | 55% | 39% | 72% | 58% | – | 51% | 37% |
| RL-v4 | 97% | 57% | 39% | 71% | 59% | 49% | – | 35% |
| MaxDamage | 98% | – | 28% | 65% | 56% | 45% | 43% | 31% |
| RL-v2 | 97% | 44% | 30% | 57% | – | 42% | 41% | 34% |
| RL-v1 | 98% | 35% | 23% | – | 43% | 28% | 29% | 27% |
| Random | – | 2% | 1% | 2% | 3% | 2% | 3% | 3% |

</details>

---

## 🔍 Key findings

1. **Each upgrade was measured on its own.** Average win rate rose from **40.4% (v1) → 49.1% (v2, 3× training) → 58.5% (v3, richer observation) → 69.3% (v5)**.
2. **Better observations beat more training.** Expanding the observation from 12 to 34 features at the *same* number of steps (v2 → v3) added **+9.4 points**, more than tripling the training (+8.7).
3. **Mixed sparring partners didn't help.** Training against three opponents instead of one (v3 → v4) produced no measurable change: the two split **253–247** head to head.
4. **Domain knowledge is hard to beat, until you give it to the agent.** The ~50-line heuristic beat every RL agent up to v4 (61–77%). Giving v5 the heuristic's key signal (accuracy-weighted expected damage for every move and every teammate), plus a bigger network and 1M training steps, brought it level with the heuristic (**259–241**).
5. **Small samples mislead.** With 100 battles, switching seemed to *hurt* the heuristic bot (63% vs 70%). Re-running with 500 battles showed it actually **helps** (68.0% vs 64.6%). All final results use 500 battles per matchup.
6. **Fixed an observation/action mismatch.** poke-env's move actions (6–9) follow a Pokémon's *known-move* order, but the reference example builds move features from `available_moves`. When a move is disabled or out of PP, the two lists misalign. v3+ builds features in action order.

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
        ┌──────── observation (12–44 numbers) ─────────┐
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
make_chart.py        # results chart from the benchmark CSV
play_vs_bot.py       # challenge the heuristic bot yourself in the browser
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
pip install -r requirements.txt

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