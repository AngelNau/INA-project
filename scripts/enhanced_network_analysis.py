"""
Enhanced network analysis with counter-pick features
This adds enemy team analysis for better prediction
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

def build_counter_network(json_path, min_games=20):
    """Build counter-pick network: who beats whom"""
    print(f"Building counter-pick network from {json_path}...")
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Handle list format
    if isinstance(data, list):
        games = defaultdict(list)
        for rec in data:
            match_id = rec.get('match_id', 'unknown')
            games[match_id].append(rec)
        data = games
    
    counter_stats = defaultdict(lambda: {'wins': 0, 'total': 0})
    
    for match_id, recs in data.items():
        if len(recs) < 2:
            continue
        
        winners = [r for r in recs if r.get('win', False)]
        losers = [r for r in recs if not r.get('win', False)]
        
        if not winners or not losers:
            continue
        
        # For each winner-loser pair, track counter relationship
        for winner in winners:
            winner_champ = f"{winner['champion']}_{winner['position']}"
            
            for loser in losers:
                loser_champ = f"{loser['champion']}_{loser['position']}"
                
                # Track: winner_champ beats loser_champ
                counter_stats[(winner_champ, loser_champ)]['total'] += 1
                counter_stats[(winner_champ, loser_champ)]['wins'] += 1
    
    # Create counter-pick lookup
    counter_winrates = {}
    for (champ_a, champ_b), stats in counter_stats.items():
        if stats['total'] >= min_games:
            counter_winrates[(champ_a, champ_b)] = stats['wins'] / stats['total']
    
    print(f"Built counter-pick network with {len(counter_winrates)} relationships")
    return counter_winrates

def extract_enhanced_features(team1, team2, G, cents, counter_network):
    """Extract features including counter-pick advantage"""
    
    # Original synergy features
    features = {}
    
    # 1. Synergy features (original)
    for cent_name, cent_dict in cents.items():
        t1_values = [cent_dict.get(node, 0) for node in team1]
        t2_values = [cent_dict.get(node, 0) for node in team2]
        features[f't1_avg_{cent_name}'] = np.mean(t1_values)
        features[f't2_avg_{cent_name}'] = np.mean(t2_values)
    
    # 2. Team synergy (internal)
    t1_edges = 0
    t1_winrates = []
    for node_a, node_b in combinations(team1, 2):
        if G.has_edge(node_a, node_b):
            t1_edges += 1
            t1_winrates.append(G[node_a][node_b]['winrate'])
    features['t1_synergy_winrate'] = np.mean(t1_winrates) if t1_winrates else 0.5
    features['t1_synergy_edges'] = t1_edges
    
    t2_edges = 0
    t2_winrates = []
    for node_a, node_b in combinations(team2, 2):
        if G.has_edge(node_a, node_b):
            t2_edges += 1
            t2_winrates.append(G[node_a][node_b]['winrate'])
    features['t2_synergy_winrate'] = np.mean(t2_winrates) if t2_winrates else 0.5
    features['t2_synergy_edges'] = t2_edges
    
    # 3. COUNTER-PICK features (NEW!)
    counter_advantages = []
    for my_champ in team1:
        for their_champ in team2:
            if (my_champ, their_champ) in counter_network:
                counter_advantages.append(counter_network[(my_champ, their_champ)])
    
    features['t1_counter_advantage'] = np.mean(counter_advantages) if counter_advantages else 0.5
    features['t1_counter_edges'] = len(counter_advantages)
    features['t1_counter_strength'] = np.sum([c - 0.5 for c in counter_advantages]) if counter_advantages else 0
    
    return features

# Process one tier with enhanced features
tier = 'Gold'  # Start with one tier as test
print(f"\nProcessing {tier} with enhanced features...")

# Load synergy network
G = nx.Graph()
synergy_path = os.path.join(PROJECT_ROOT, 'data', tier.lower(), f'champion_synergy_{tier.lower()}_all.csv')
synergy_df = pd.read_csv(synergy_path)
for _, row in synergy_df.iterrows():
    G.add_edge(row['node1'], row['node2'], 
               total_games=row['total_games'], 
               winrate=row['winrate'])

# Build counter network
json_path = os.path.join(PROJECT_ROOT, 'data', tier.lower(), f'{tier.lower()}_outcomes_nodupes_all.json')
counter_network = build_counter_network(json_path, min_games=10)

# Compute centralities
cents = {
    'degree': nx.degree_centrality(G),
    'betweenness': nx.betweenness_centrality(G, weight='total_games'),
    'eigenvector': nx.eigenvector_centrality(G, weight='winrate', max_iter=100, tol=1e-02)
}

# Load match data (sample for testing)
with open(json_path, 'r') as f:
    data = json.load(f)

if isinstance(data, list):
    games = defaultdict(list)
    for rec in data:
        match_id = rec.get('match_id', 'unknown')
        games[match_id].append(rec)
    data = games

# Sample 1000 matches for quick testing
import random
random.seed(42)
match_ids = random.sample(list(data.keys()), min(1000, len(data)))

print(f"Extracting enhanced features for {len(match_ids)} matches...")
all_features = []

for i, match_id in enumerate(match_ids):
    if i % 100 == 0:
        print(f"  Match {i+1}/{len(match_ids)}")
    
    recs = data[match_id]
    if len(recs) < 2:
        continue
    
    # Get teams
    team1_rec = recs[0]
    team1 = [f"{team1_rec['champion']}_{team1_rec['position']}"] + [f"{c}_{p}" for c, p in zip(team1_rec['ally_team'], ['TOP', 'JUNGLE', 'MIDDLE', 'BOTTOM', 'UTILITY'][:len(team1_rec['ally_team'])])]
    
    # Find opponent
    opponent_recs = [r for r in recs if r['champion'] in team1_rec.get('enemy_team', [])]
    if opponent_recs:
        team2_rec = opponent_recs[0]
        team2 = [f"{team2_rec['champion']}_{team2_rec['position']}"] + [f"{c}_{p}" for c, p in zip(team2_rec['ally_team'], ['TOP', 'JUNGLE', 'MIDDLE', 'BOTTOM', 'UTILITY'][:len(team2_rec['ally_team'])])]
    else:
        continue
    
    winner = 1 if team1_rec['win'] else 0
    
    try:
        features = extract_enhanced_features(team1, team2, G, cents, counter_network)
        features['winner'] = winner
        features['match_id'] = match_id
        all_features.append(features)
    except:
        continue

# Create DataFrame and test model
features_df = pd.DataFrame(all_features)
print(f"\nExtracted features for {len(features_df)} matches")
print(f"Features: {list(features_df.columns)}")

# Quick model test
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

if len(features_df) > 100:
    feature_cols = [c for c in features_df.columns if c not in ['winner', 'match_id']]
    X = features_df[feature_cols].fillna(0)
    y = features_df['winner']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_proba = rf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    acc = (rf.predict(X_test) == y_test).mean()
    
    print(f"\nEnhanced Model Performance:")
    print(f"  Accuracy: {acc:.3f}")
    print(f"  AUC: {auc:.3f}")
    print(f"  (Original Gold AUC: 0.761)")
    
    # Feature importance
    importances = pd.DataFrame({
        'feature': feature_cols,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\nTop 10 Features:")
    for _, row in importances.head(10).iterrows():
        print(f"  {row['feature']}: {row['importance']:.3f}")
