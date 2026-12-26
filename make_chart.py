import csv

import matplotlib.pyplot as plt

RULE_COLOR = "#f47230"   # orange = hand-written / rule-based bots
RL_COLOR = "#257de0"     # blue   = reinforcement learning bots
TEXT = "#1a1a1a"
TEXT_SECONDARY = "#6b6b6b"
GRID = "#e7e7e7"

# Read each bot's average win rate from the benchmark results
with open("results/benchmark.csv") as f:
    rows = [(r["bot"], float(r["average"]) * 100) for r in csv.DictReader(f)]
rows.sort(key=lambda r: r[1])            # lowest first, so the best ends up on top

names = [r[0] for r in rows]
values = [r[1] for r in rows]
colors = [RL_COLOR if n.startswith("RL") else RULE_COLOR for n in names]

fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
bars = ax.barh(names, values, color=colors, height=0.6)

# Value label at the end of each bar
for bar, value in zip(bars, values):
    ax.text(value + 1, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%",
            va="center", fontsize=9, color=TEXT,
            bbox=dict(facecolor="white", edgecolor="none", pad=1))   # keeps labels readable over the 50% line

# 50% reference line = wins as often as it loses
ax.axvline(50, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
ax.text(50.5, len(names) - 0.45, "50%", fontsize=8, color=TEXT_SECONDARY)

ax.set_xlim(0, 100)
ax.set_xlabel("Average win rate vs all other bots (500 battles per matchup)", color=TEXT_SECONDARY, fontsize=9)
ax.set_title("Pokémon Battle AI: round-robin tournament", color=TEXT, fontsize=12, loc="left", pad=12)
ax.tick_params(colors=TEXT, labelsize=9, length=0)
ax.xaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)

# Legend (identity is not shown by color alone: names are on the axis too)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=RULE_COLOR, label="Rule-based"), Patch(color=RL_COLOR, label="Reinforcement learning")],
          loc="lower right", frameon=False, fontsize=9)

plt.tight_layout()
plt.savefig("results/benchmark_chart.png", facecolor="white")
print("Saved results/benchmark_chart.png")
