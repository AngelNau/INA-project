"""
Quick item analysis - just shows top item synergies
Does NOT integrate into main analysis (too complex for deadline)
"""
import json
import pandas as pd
from collections import defaultdict
from itertools import combinations
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def quick_item_analysis(json_path, tier_name, sample_size=5000):
    """Quick analysis of item synergies (sample for speed)"""
    print(f"\n=== Quick Item Analysis for {tier_name} ===")
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Handle list format
    if isinstance(data, list):
        games = defaultdict(list)
        for rec in data:
            match_id = rec.get('match_id', 'unknown')
            games[match_id].append(rec)
        data = games
    
    # Sample for speed
    import random
    random.seed(42)
    match_ids = random.sample(list(data.keys()), min(sample_size, len(data)))
    
    print(f"Sampling {len(match_ids)} matches...")
    
    # Track item pairs
    item_pair_stats = defaultdict(lambda: {'wins': 0, 'total': 0})
    
    for match_id in match_ids:
        recs = data[match_id]
        
        for rec in recs:
            items = rec.get('items', [])
            win = rec.get('win', False)
            
            # Only analyze if they have 2+ items
            if len(items) >= 2:
                # Track item pairs
                for item_a, item_b in combinations(items, 2):
                    pair = tuple(sorted([str(item_a), str(item_b)]))
                    item_pair_stats[pair]['total'] += 1
                    if win:
                        item_pair_stats[pair]['wins'] += 1
    
    # Convert to dataframe
    results = []
    for (item_a, item_b), stats in item_pair_stats.items():
        if stats['total'] >= 20:  # Min 20 games
            results.append({
                'item_a': item_a,
                'item_b': item_b,
                'total_games': stats['total'],
                'wins': stats['wins'],
                'winrate': stats['wins'] / stats['total']
            })
    
    df = pd.DataFrame(results)
    df = df.sort_values('winrate', ascending=False)
    
    print(f"Found {len(df)} item pairs with 20+ games")
    
    if len(df) > 0:
        print(f"\nTop 10 Item Synergies:")
        for _, row in df.head(10).iterrows():
            print(f"  {row['item_a']} + {row['item_b']}: {row['winrate']:.1%} ({int(row['total_games'])} games)")
    
    return df

# Quick analysis for one tier (Gold as example)
tier = 'Gold'
json_path = os.path.join(PROJECT_ROOT, 'data', tier.lower(), f'{tier.lower()}_outcomes_nodupes_all.json')

if os.path.exists(json_path):
    df = quick_item_analysis(json_path, tier, sample_size=5000)
    
    # Save results
    output_file = os.path.join(PROJECT_ROOT, 'output', 'tables', f'item_synergies_{tier.lower()}_sample.csv')
    df.to_csv(output_file, index=False)
    print(f"\n✓ Saved to: {output_file}")
else:
    print(f"File not found: {json_path}")

print("\n" + "="*60)
print("NOTE: This is just a SAMPLE analysis (5000 matches)")
print("Full item integration would require:")
print("  - Processing all 90K matches")
print("  - Building item synergy networks")
print("  - Extracting item features for ML")
print("  - Retraining models with item features")
print("="*60)
