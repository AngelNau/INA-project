from itertools import combinations
from collections import defaultdict
import json
import csv

# Load records
with open("gold_200_outcomes_nodupes.json") as f:
    records = json.load(f)

# Add match_id if missing
for i, rec in enumerate(records):
    if "match_id" not in rec:
        rec["match_id"] = f"game_{i}"

# Group by match_id
games = defaultdict(list)
for rec in records:
    games[rec["match_id"]].append(rec)

# Standard role order
ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]

pair_stats = defaultdict(lambda: {"total": 0, "wins": 0, "losses": 0})

for match_id, recs in games.items():
    # Only one record per game is needed to get the full team
    rec = recs[0]
    champion = rec["champion"]
    position = rec["position"]  # e.g. "UTILITY"
    ally_team = rec["ally_team"]  # list of 4 champion names
    win = rec["win"]

    # Build a dict {role: champion_name} for the whole team
    team_roles = {}

    # The focal player takes their role
    team_roles[position] = champion

    # The ally_team fills the remaining roles, in standard order
    remaining_roles = [role for role in ROLES if role != position]
    if len(ally_team) != len(remaining_roles):
        raise ValueError(f"Ally team size mismatch for match {match_id}")
    for role, ally_champ in zip(remaining_roles, ally_team):
        team_roles[role] = ally_champ

    # Convert to node names: "Champion_ROLE"
    team_nodes = [f"{champ}_{role}" for role, champ in team_roles.items()]

    # All pairs of these 5 nodes share the same outcome
    for node_a, node_b in combinations(sorted(team_nodes), 2):
        pair_stats[(node_a, node_b)]["total"] += 1
        if win:
            pair_stats[(node_a, node_b)]["wins"] += 1
        else:
            pair_stats[(node_a, node_b)]["losses"] += 1


with open("champion_synergy_gold_200.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["node1", "node2", "total_games", "wins", "losses", "winrate"])
    for (n1, n2), stats in pair_stats.items():
        total = stats["total"]
        wins = stats["wins"]
        losses = stats["losses"]
        winrate = wins / total if total > 0 else 0.0
        writer.writerow([n1, n2, total, wins, losses, round(winrate, 4)])
