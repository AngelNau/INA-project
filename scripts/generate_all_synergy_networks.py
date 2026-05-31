"""
Generate synergy networks for ALL tiers using the full datasets
This creates champion_synergy_*_all.csv files for Bronze, Gold, and Diamond
"""
from itertools import combinations
from collections import defaultdict
import json
import csv
import random
import os

# CONFIGURATION: Subsample Bronze to match Gold/Diamond size for fair comparison
SUBSAMPLE_BRONZE_NETWORK = True
BRONZE_NETWORK_SAMPLE_SIZE = 24000  # Match approximately Gold/Diamond size

def generate_synergy_network(input_json, output_csv, subsample_size=None):
    """
    Generate a champion synergy network from match outcomes.
    
    Args:
        input_json: Path to the outcomes JSON file
        output_csv: Path to save the synergy CSV
        subsample_size: If set, randomly sample this many matches
    """
    print(f"\nProcessing {input_json}...")
    
    # Load records
    with open(input_json) as f:
        records = json.load(f)
    
    print(f"  Loaded {len(records)} records")
    
    # Group by match_id (already present in full datasets)
    games = defaultdict(list)
    for rec in records:
        games[rec["match_id"]].append(rec)
    
    # Subsample if requested
    if subsample_size and len(games) > subsample_size:
        random.seed(42)  # For reproducibility
        match_ids = list(games.keys())
        sampled_ids = random.sample(match_ids, subsample_size)
        games = {mid: games[mid] for mid in sampled_ids}
        print(f"  Subsampled to {len(games)} matches")
    
    ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
    pair_stats = defaultdict(lambda: {"total": 0, "wins": 0, "losses": 0})
    
    for match_id, recs in games.items():
        # Only one record per game is needed to get the full team
        rec = recs[0]
        champion = rec["champion"]
        position = rec["position"]
        ally_team = rec["ally_team"]
        win = rec["win"]
        
        # Build a dict {role: champion_name} for the whole team
        team_roles = {}
        team_roles[position] = champion
        
        # The ally_team fills the remaining roles
        remaining_roles = [role for role in ROLES if role != position]
        if len(ally_team) != len(remaining_roles):
            continue  # Skip malformed data
            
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
    
    # Write to CSV
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node1", "node2", "total_games", "wins", "losses", "winrate"])
        for (n1, n2), stats in pair_stats.items():
            total = stats["total"]
            wins = stats["wins"]
            losses = stats["losses"]
            winrate = wins / total if total > 0 else 0.0
            writer.writerow([n1, n2, total, wins, losses, round(winrate, 4)])
    
    print(f"  Created {output_csv}")
    print(f"    Matches: {len(games)}")
    print(f"    Unique champion pairs: {len(pair_stats)}")
    
    return len(games), len(pair_stats)

# Generate all three synergy networks
print("=" * 60)
print("GENERATING SYNERGY NETWORKS FROM FULL DATASETS")
print("=" * 60)

import os

# Get the project root (parent of scripts folder)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

tiers = [
    (os.path.join(PROJECT_ROOT, "data", "bronze", "bronze_outcomes_nodupes_all.json"),
     os.path.join(PROJECT_ROOT, "data", "bronze", "champion_synergy_bronze_all.csv")),
    (os.path.join(PROJECT_ROOT, "data", "gold", "gold_outcomes_nodupes_all.json"),
     os.path.join(PROJECT_ROOT, "data", "gold", "champion_synergy_gold_all.csv")),
    (os.path.join(PROJECT_ROOT, "data", "diamond", "diamond_outcomes_nodupes_all.json"),
     os.path.join(PROJECT_ROOT, "data", "diamond", "champion_synergy_diamond_all.csv"))
]

results = {}
for input_file, output_file in tiers:
    try:
        # Check if this is Bronze and if we should subsample
        subsample = None
        if SUBSAMPLE_BRONZE_NETWORK and "bronze" in input_file.lower():
            subsample = BRONZE_NETWORK_SAMPLE_SIZE
            print(f"  Note: Will subsample Bronze to {subsample} matches for fair comparison")
        
        n_matches, n_pairs = generate_synergy_network(input_file, output_file, subsample_size=subsample)
        results[output_file] = {"matches": n_matches, "pairs": n_pairs}
    except FileNotFoundError:
        print(f"  ERROR: {input_file} not found, skipping...")

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
for filename, stats in results.items():
    print(f"{filename}:")
    print(f"  {stats['matches']} matches -> {stats['pairs']} unique edges")

print("\nAll synergy networks generated successfully!")
print("Now you can run: python network_analysis.py")
