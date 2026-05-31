"""
Show top champion synergies (pairs that win together most often)
"""
import pandas as pd
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def show_top_synergies(tier, n_top=10):
    """Display top N champion pairs with highest winrates (min 50 games)"""
    
    # Load synergy data
    csv_path = os.path.join(PROJECT_ROOT, 'data', tier.lower(), f'champion_synergy_{tier.lower()}_all.csv')
    df = pd.read_csv(csv_path)
    
    # Filter for pairs with at least 50 games (statistically meaningful)
    df_filtered = df[df['total_games'] >= 50].copy()
    
    # Sort by winrate descending
    df_filtered = df_filtered.sort_values('winrate', ascending=False)
    
    print(f"\n{'='*70}")
    print(f"TOP {n_top} CHAMPION SYNERGIES - {tier.upper()} TIER")
    print(f"{'='*70}")
    print(f"{'Rank':<6} {'Champion 1':<25} {'Champion 2':<25} {'Winrate':>10} {'Games':>8}")
    print(f"{'-'*70}")
    
    for idx, (_, row) in enumerate(df_filtered.head(n_top).iterrows(), 1):
        print(f"{idx:<6} {row['node1']:<25} {row['node2']:<25} {row['winrate']:>10.1%} {int(row['total_games']):>8}")
    
    return df_filtered.head(n_top)

# Show for all tiers
for tier in ['Bronze', 'Gold', 'Diamond']:
    show_top_synergies(tier, n_top=15)

print("\n" + "="*70)
print("INTERPRETATION:")
print("- These pairs have the HIGHEST winrates when played together")
print("- Minimum 50 games played together (statistically significant)")
print("- 'Synergy Winrate' is the main predictive feature in your ML model!")
print("="*70)
