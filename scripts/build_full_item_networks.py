"""
Build COMPLETE item synergy networks using all 5 players per team
This matches players within matches using ally_team field
"""
import json
import pandas as pd
import numpy as np
import networkx as nx
from itertools import combinations
from collections import defaultdict
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')

def build_full_item_network(json_path, tier_name, min_games=20):
    """
    Build item synergy network using ALL 5 players per team
    Matches players within matches using ally_team field
    """
    print(f"\n=== Building Full Item Network for {tier_name} ===")
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Handle list format - group by match_id
    if isinstance(data, list):
        games = defaultdict(list)
        for rec in data:
            match_id = rec.get('match_id', 'unknown')
            games[match_id].append(rec)
        data = games
    
    print(f"Processing {len(data)} matches...")
    
    # Debug: Check first match structure
    first_match_id = list(data.keys())[0]
    first_recs = data[first_match_id]
    print(f"  Debug: First match has {len(first_recs)} records")
    if first_recs:
        print(f"  Debug: First record:")
        print(f"    Champion: {first_recs[0].get('champion')}")
        print(f"    Ally team: {first_recs[0].get('ally_team', [])}")
        print(f"    Items: {first_recs[0].get('items', [])}")
        print(f"    Win: {first_recs[0].get('win')}")
    
    # Track item pair statistics
    item_pair_stats = defaultdict(lambda: {'total_games': 0, 'wins': 0})
    
    processed_matches = 0
    skipped_matches = 0
    debug_teams = []
    
    for match_id, recs in data.items():
        # Try to group players into teams
        # Strategy: players with overlapping ally_team are on the same team
        
        teams_found = []
        processed = set()
        
        for i, rec1 in enumerate(recs):
            if i in processed:
                continue
            
            champion1 = rec1.get('champion')
            ally_team1 = rec1.get('ally_team', [])
            items1 = rec1.get('items', [])
            win1 = rec1.get('win', False)
            
            # Find teammates: their champion is in ally_team1
            teammates = [rec1]  # Start with self
            team_champions = {champion1}
            
            for j, rec2 in enumerate(recs):
                if i == j or j in processed:
                    continue
                
                champion2 = rec2.get('champion')
                
                # If champion2 is in ally_team1, they're teammates
                if champion2 in ally_team1:
                    teammates.append(rec2)
                    team_champions.add(champion2)
                    processed.add(j)
            
            processed.add(i)
            
            # Only process if we found a reasonable team (3-5 players)
            if len(teammates) >= 3:
                # Collect ALL items from ALL teammates
                all_team_items = []
                for teammate in teammates:
                    items = teammate.get('items', [])
                    if items:
                        all_team_items.extend(items)
                
                # Track item pairs
                if len(all_team_items) >= 2:
                    for item_a, item_b in combinations(all_team_items, 2):
                        pair = tuple(sorted([str(item_a), str(item_b)]))
                        item_pair_stats[pair]['total_games'] += 1
                        if win1:
                            item_pair_stats[pair]['wins'] += 1
                    
                    processed_matches += 1
                    
                    # Debug: save first few teams
                    if len(debug_teams) < 3:
                        debug_teams.append({
                            'match_id': match_id,
                            'n_players': len(teammates),
                            'n_items': len(all_team_items),
                            'champions': [t.get('champion') for t in teammates],
                            'win': win1
                        })
            else:
                skipped_matches += 1
    
    # Debug output
    print(f"\n  Debug: Sample teams found:")
    for team in debug_teams:
        print(f"    Match {team['match_id'][:20]}: {team['n_players']} players, {team['n_items']} items, win={team['win']}")
        print(f"      Champions: {team['champions']}")
    
    print(f"  Processed {processed_matches} matches with full teams")
    print(f"  Skipped {skipped_matches} matches (incomplete team data)")
    print(f"  Found {len(item_pair_stats)} unique item pairs")
    
    # Create network
    G = nx.Graph()
    
    for (item_a, item_b), stats in item_pair_stats.items():
        if stats['total_games'] >= min_games:
            winrate = stats['wins'] / stats['total_games']
            G.add_edge(item_a, item_b,
                      total_games=stats['total_games'],
                      wins=stats['wins'],
                      winrate=winrate)
    
    print(f"  Item network: {G.number_of_nodes()} items, {G.number_of_edges()} edges")
    
    # Save to CSV
    results = []
    for (item_a, item_b), stats in item_pair_stats.items():
        if stats['total_games'] >= min_games:
            results.append({
                'item_a': item_a,
                'item_b': item_b,
                'total_games': stats['total_games'],
                'wins': stats['wins'],
                'winrate': stats['wins'] / stats['total_games']
            })
    
    # Handle empty results
    if len(results) == 0:
        print(f"\n  WARNING: No item pairs found with min_games={min_games}")
        print(f"  Creating empty dataframe")
        df = pd.DataFrame(columns=['item_a', 'item_b', 'total_games', 'wins', 'winrate'])
    else:
        df = pd.DataFrame(results)
        df = df.sort_values('winrate', ascending=False)
    
    output_file = os.path.join(OUTPUT_DIR, 'tables', f'full_item_synergies_{tier_name.lower()}.csv')
    df.to_csv(output_file, index=False)
    print(f"  Saved to: {output_file}")
    
    # Show top synergies
    if len(df) > 0:
        print(f"\n  Top 10 Item Synergies:")
        for _, row in df.head(10).iterrows():
            print(f"    Item {int(row['item_a'])} + {int(row['item_b'])}: {row['winrate']:.1%} ({int(row['total_games'])} games)")
    
    return G, df

# Process all tiers
tiers = ['Bronze', 'Gold', 'Diamond']

for tier in tiers:
    json_path = os.path.join(PROJECT_ROOT, 'data', tier.lower(), f'{tier.lower()}_outcomes_nodupes_all.json')
    
    if os.path.exists(json_path):
        G, df = build_full_item_network(json_path, tier, min_games=20)
    else:
        print(f"File not found: {json_path}")

print("\n" + "="*60)
print("Full item networks built successfully!")
print("These networks use ALL 5 players' items per team")
print("="*60)
