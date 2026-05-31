"""
Champion-only network analysis (no positions)
Simpler approach that might reveal clearer patterns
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

# Ensure output directories exist
os.makedirs(os.path.join(OUTPUT_DIR, 'tables'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'text'), exist_ok=True)

def build_champion_only_network(json_path, min_games=20):
    """
    Build champion-only synergy network (ignoring positions)
    Node = champion name (e.g., 'Yasuo', not 'Yasuo_MIDDLE')
    """
    print(f"Building champion-only network from {json_path}...")
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Handle list format
    if isinstance(data, list):
        games = defaultdict(list)
        for rec in data:
            match_id = rec.get('match_id', 'unknown')
            games[match_id].append(rec)
        data = games
    
    # Track champion pair statistics
    pair_stats = defaultdict(lambda: {'total_games': 0, 'wins': 0})
    
    print(f"Processing {len(data)} matches...")
    
    # Debug: check first few matches
    match_ids = list(data.keys())[:3]
    for mid in match_ids:
        recs = data[mid]
        print(f"  Debug: Match {mid[:20]}... has {len(recs)} records")
        if recs:
            champs = [r.get('champion', 'N/A') for r in recs]
            wins = [r.get('win', 'N/A') for r in recs]
            print(f"    Champions: {champs}")
            print(f"    Wins: {wins}")
    
    total_pairs = 0
    
    for match_id, recs in data.items():
        # Each record represents one player - get their team from ally_team
        for rec in recs:
            player_champ = rec.get('champion')
            ally_team = rec.get('ally_team', [])
            win = rec.get('win', False)
            
            # Full team = player + allies
            full_team = [player_champ] + ally_team
            
            if len(full_team) < 2:
                continue
            
            # Track pairs
            if win:
                # Winning pairs
                for champ_a, champ_b in combinations(full_team, 2):
                    pair = tuple(sorted([champ_a, champ_b]))
                    pair_stats[pair]['total_games'] += 1
                    pair_stats[pair]['wins'] += 1
            else:
                # Losing pairs (just count, no win)
                for champ_a, champ_b in combinations(full_team, 2):
                    pair = tuple(sorted([champ_a, champ_b]))
                    pair_stats[pair]['total_games'] += 1
    
    print(f"Found {len(pair_stats)} unique champion pairs")
    
    # Create network
    G = nx.Graph()
    
    for (champ_a, champ_b), stats in pair_stats.items():
        if stats['total_games'] >= min_games:
            winrate = stats['wins'] / stats['total_games']
            G.add_edge(champ_a, champ_b, 
                      total_games=stats['total_games'],
                      wins=stats['wins'],
                      winrate=winrate)
    
    print(f"Network: {G.number_of_nodes()} champions, {G.number_of_edges()} edges")
    
    return G, pair_stats

def analyze_champion_only_network(G, tier_name):
    """Analyze the champion-only network and save results"""
    print(f"\n=== Champion-Only Analysis for {tier_name} ===")
    print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    
    if G.number_of_nodes() == 0:
        print("No data!")
        return None, [], [], []
    
    # Basic metrics
    density = nx.density(G)
    print(f"Density: {density:.3f}")
    
    # Try community detection (champion-only might have better modularity!)
    communities_data = []
    try:
        import community as community_louvain
        partition = community_louvain.best_partition(G, weight='total_games')
        modularity = community_louvain.modularity(partition, G, weight='total_games')
        n_communities = len(set(partition.values()))
        print(f"Modularity: {modularity:.3f} ({n_communities} communities)")
        
        # Show communities
        communities = defaultdict(list)
        for node, comm_id in partition.items():
            communities[comm_id].append(node)
        
        print(f"\nCommunities (largest 5):")
        for comm_id, members in sorted(communities.items(), key=lambda x: len(x[1]), reverse=True):
            print(f"  Community {comm_id}: {len(members)} champions")
            print(f"    {', '.join(members[:10])}{'...' if len(members) > 10 else ''}")
            
            # Save for export
            communities_data.append({
                'tier': tier_name,
                'community_id': comm_id,
                'n_members': len(members),
                'members': ', '.join(members)
            })
    except:
        print("Community detection failed")
        modularity = 0
        n_communities = 0
    
    # Top synergies (highest winrate pairs)
    edges_with_data = [(u, v, d) for u, v, d in G.edges(data=True)]
    edges_sorted = sorted(edges_with_data, key=lambda x: x[2]['winrate'], reverse=True)
    
    synergies_data = []
    print(f"\nTop 10 Champion Synergies (by winrate, min 50 games):")
    for u, v, d in edges_sorted[:10]:
        if d['total_games'] >= 50:
            print(f"  {u} + {v}: {d['winrate']:.1%} winrate ({d['total_games']} games)")
            synergies_data.append({
                'tier': tier_name,
                'champion1': u,
                'champion2': v,
                'winrate': d['winrate'],
                'total_games': d['total_games'],
                'wins': d['wins']
            })
    
    # Most "central" champions (degree centrality)
    centrality_data = []
    try:
        centrality = nx.degree_centrality(G)
        top_central = sorted(centrality.items(), key=lambda x: x[1], reverse=True)
        
        print(f"\nMost Central Champions (appear in many pairs):")
        for champ, cent in top_central[:10]:
            print(f"  {champ}: {cent:.3f}")
        
        # Save all centrality values
        for champ, cent in top_central:
            centrality_data.append({
                'tier': tier_name,
                'champion': champ,
                'degree_centrality': cent
            })
    except:
        pass
    
    metrics = {
        'tier': tier_name,
        'nodes': G.number_of_nodes(),
        'edges': G.number_of_edges(),
        'density': density,
        'modularity': modularity,
        'n_communities': n_communities
    }
    
    return metrics, communities_data, synergies_data, centrality_data

# Process all tiers
tiers = ['Bronze', 'Gold', 'Diamond']
results = []
all_communities = []
all_synergies = []
all_centralities = []

for tier in tiers:
    json_path = os.path.join(PROJECT_ROOT, 'data', tier.lower(), f'{tier.lower()}_outcomes_nodupes_all.json')
    
    if os.path.exists(json_path):
        G, pair_stats = build_champion_only_network(json_path, min_games=30)
        metrics, communities_data, synergies_data, centrality_data = analyze_champion_only_network(G, tier)
        
        if metrics:
            results.append(metrics)
            all_communities.extend(communities_data)
            all_synergies.extend(synergies_data)
            all_centralities.extend(centrality_data)
    else:
        print(f"File not found: {json_path}")

# Save all results to files
print("\n" + "="*60)
print("SAVING RESULTS TO FILES...")
print("="*60)

if results:
    # Save network metrics comparison
    metrics_df = pd.DataFrame(results)
    metrics_file = os.path.join(OUTPUT_DIR, 'tables', 'champion_only_metrics_comparison.csv')
    metrics_df.to_csv(metrics_file, index=False)
    print(f"✓ Saved metrics to: {metrics_file}")

if all_communities:
    # Save communities
    communities_df = pd.DataFrame(all_communities)
    communities_file = os.path.join(OUTPUT_DIR, 'tables', 'champion_only_communities.csv')
    communities_df.to_csv(communities_file, index=False)
    print(f"✓ Saved communities to: {communities_file}")

if all_synergies:
    # Save top synergies
    synergies_df = pd.DataFrame(all_synergies)
    synergies_file = os.path.join(OUTPUT_DIR, 'tables', 'champion_only_top_synergies.csv')
    synergies_df.to_csv(synergies_file, index=False)
    print(f"✓ Saved top synergies to: {synergies_file}")

if all_centralities:
    # Save centrality data
    centrality_df = pd.DataFrame(all_centralities)
    centrality_file = os.path.join(OUTPUT_DIR, 'tables', 'champion_only_centrality.csv')
    centrality_df.to_csv(centrality_file, index=False)
    print(f"✓ Saved centrality data to: {centrality_file}")

print("="*60)

# Compare across tiers
if results:
    print("\n" + "="*60)
    print("CHAMPION-ONLY NETWORK COMPARISON")
    print("="*60)
    
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    
    print("\n" + "="*60)
    print("KEY FINDINGS:")
    print("="*60)
    
    # Check if modularity is better without positions
    avg_mod = df['modularity'].mean()
    print(f"- Average modularity: {avg_mod:.3f}")
    print(f"  (vs ~0.03 with champion_role nodes)")
    
    if avg_mod > 0.05:
        print("- ✅ Better modularity without positions!")
        print("- Champions form clearer communities when roles are ignored")
    else:
        print("- Modularity still low even without positions")
        print("- The meta is genuinely fluid, not an artifact of role splitting")
    
    print(f"\n- Networks have {df['nodes'].mean():.0f} champions on average")
    print(f"- Each champion connects to {df['edges'].mean()/df['nodes'].mean():.0f} others on average")

print("\n" + "="*60)
print("CONCLUSION:")
print("="*60)
print("Champion-only analysis reveals whether the low modularity we saw")
print("was due to 'champion_role' splitting OR genuinely fluid meta.")
print("="*60)
