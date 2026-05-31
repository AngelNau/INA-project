"""
Counter-pick network analysis: Which champions beat which enemies?
"""
import json
import pandas as pd
import networkx as nx
import os
from collections import defaultdict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def build_counter_network(json_path, output_csv, min_games=20):
    """
    Build a counter-pick network: Champion_X beats Champion_Y
    Based on matches where X was on winning team and Y on losing team
    """
    print(f"Loading match data from {json_path}...")
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Track counter relationships
    counter_stats = defaultdict(lambda: {'wins': 0, 'total': 0})
    
    # Handle both dict and list formats
    if isinstance(data, list):
        # Data is a list of records, group by match_id
        from collections import defaultdict as dd
        games = dd(list)
        for rec in data:
            match_id = rec.get('match_id', 'unknown')
            games[match_id].append(rec)
        data = games
        print(f"Grouped {len(data)} matches from list format")
    
    print(f"Processing {len(data)} matches...")
    
    for match_id, recs in data.items():
        if len(recs) < 2:
            continue
        
        # Separate winners and losers
        winners = [r for r in recs if r.get('win', False)]
        losers = [r for r in recs if not r.get('win', False)]
        
        if not winners or not losers:
            continue
        
        # For each winner, track which enemies they beat
        for winner in winners:
            winner_champ = f"{winner['champion']}_{winner['position']}"
            
            for loser in losers:
                loser_champ = f"{loser['champion']}_{loser['position']}"
                
                # Track: winner_champ beat loser_champ
                pair_key = tuple(sorted([winner_champ, loser_champ]))
                counter_stats[pair_key]['total'] += 1
                
                # If winner's team won, this pair counts as a "win" for the counter relationship
                if winner['win']:
                    counter_stats[pair_key]['wins'] += 1
    
    print(f"Found {len(counter_stats)} unique champion pairs in counter situations")
    
    # Create dataframe
    results = []
    for (champ1, champ2), stats in counter_stats.items():
        if stats['total'] >= min_games:
            results.append({
                'champion1': champ1,
                'champion2': champ2,
                'total_encounters': stats['total'],
                'wins': stats['wins'],
                'counter_winrate': stats['wins'] / stats['total']
            })
    
    df = pd.DataFrame(results)
    df = df.sort_values('counter_winrate', ascending=False)
    
    # Save
    df.to_csv(output_csv, index=False)
    print(f"Saved {len(df)} counter-pick relationships to {output_csv}")
    
    return df

# Build counter networks for all tiers
tiers = [
    ('Bronze', os.path.join(PROJECT_ROOT, 'data', 'bronze', 'bronze_outcomes_nodupes_all.json')),
    ('Gold', os.path.join(PROJECT_ROOT, 'data', 'gold', 'gold_outcomes_nodupes_all.json')),
    ('Diamond', os.path.join(PROJECT_ROOT, 'data', 'diamond', 'diamond_outcomes_nodupes_all.json'))
]

print("\n" + "="*70)
print("COUNTER-PICK NETWORK ANALYSIS")
print("="*70)

for tier_name, json_path in tiers:
    output_csv = os.path.join(PROJECT_ROOT, 'data', tier_name.lower(), f'counter_picks_{tier_name.lower()}.csv')
    print(f"\n--- Processing {tier_name} ---")
    df = build_counter_network(json_path, output_csv, min_games=30)
    
    if len(df) > 0:
        print(f"\nTop 10 counter-picks for {tier_name}:")
        print(f"{'Champion A':<25} {'Champion B':<25} {'Winrate':>10}")
        print("-" * 62)
        for _, row in df.head(10).iterrows():
            print(f"{row['champion1']:<25} {row['champion2']:<25} {row['counter_winrate']:>10.1%}")

print("\n" + "="*70)
print("INTERPRETATION:")
print("- Counter-pick winrate: How often Champion A beats Champion B")
print("- Higher = better counter-pick advantage")
print("- Can be used as ADDITIONAL predictive features!")
print("="*70)
