"""
Step 1: Generate Bronze tier synergy network
This creates the missing champion_synergy_bronze_200.csv file
"""
from itertools import combinations
from collections import defaultdict
import json
import csv

# Load records - using the full dataset for more robust analysis
with open("bronze_outcomes_nodupes_all.json") as f:
    records = json.load(f)

# match_id is already present in this file, no need to add it
print(f"Loaded {len(records)} records from bronze_outcomes_nodupes_all.json")

# Group by match_id
games = defaultdict(list)
for rec in records:
    games[rec["match_id"]].append(rec)

ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
pair_stats = defaultdict(lambda: {"total": 0, "wins": 0, "losses": 0})

for match_id, recs in games.items():
    rec = recs[0]
    champion = rec["champion"]
    position = rec["position"]
    ally_team = rec["ally_team"]
    win = rec["win"]
    
    team_roles = {}
    team_roles[position] = champion
    remaining_roles = [role for role in ROLES if role != position]
    for role, ally_champ in zip(remaining_roles, ally_team):
        team_roles[role] = ally_champ
    
    team_nodes = [f"{champ}_{role}" for role, champ in team_roles.items()]
    
    for node_a, node_b in combinations(sorted(team_nodes), 2):
        pair_stats[(node_a, node_b)]["total"] += 1
        if win:
            pair_stats[(node_a, node_b)]["wins"] += 1
        else:
            pair_stats[(node_a, node_b)]["losses"] += 1

output_file = "champion_synergy_bronze_all.csv"
with open(output_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["node1", "node2", "total_games", "wins", "losses", "winrate"])
    for (n1, n2), stats in pair_stats.items():
        total = stats["total"]
        wins = stats["wins"]
        losses = stats["losses"]
        winrate = wins / total if total > 0 else 0.0
        writer.writerow([n1, n2, total, wins, losses, round(winrate, 4)])

print(f"Created {output_file} with {len(pair_stats)} edges from {len(games)} matches")
