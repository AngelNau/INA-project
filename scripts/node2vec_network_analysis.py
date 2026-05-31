"""
Node2Vec Network Analysis for LoL
Uses node embeddings instead of hand-crafted features
"""
import json
import os
import pandas as pd
import numpy as np
import networkx as nx
from itertools import combinations
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from collections import defaultdict, Counter
import random

# Try to import node2vec
try:
    from node2vec import Node2Vec
    HAS_NODE2VEC = True
    print("✓ node2vec package available")
except ImportError:
    HAS_NODE2VEC = False
    print("⚠ node2vec not installed, using simplified version")
    print("  Install with: pip install node2vec")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')

# Ensure output directories exist
os.makedirs(os.path.join(OUTPUT_DIR, 'tables'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'figures'), exist_ok=True)

print("="*70)
print("NODE2VEC NETWORK ANALYSIS - LEARNING CHAMPION EMBEDDINGS")
print("="*70)

# ============================================================================
# STEP 1: Load synergy networks
# ============================================================================
def load_synergy_network(csv_path, min_games=5):
    """Load synergy network from CSV"""
    df = pd.read_csv(csv_path)
    df = df[df['total_games'] >= min_games]
    
    G = nx.Graph()
    for _, row in df.iterrows():
        node1, node2 = row['node1'], row['node2']
        G.add_edge(node1, node2, 
                   weight=row['winrate'],
                   total_games=row['total_games'],
                   winrate=row['winrate'])
    return G

print("\n" + "="*70)
print("STEP 1: Loading synergy networks")
print("="*70)

tiers = ['Bronze', 'Gold', 'Diamond']
networks = {}
embeddings = {}

for tier in tiers:
    print(f"\n  Looking for {tier} network...")
    
    # Try multiple possible paths (check various naming conventions)
    csv_paths = [
        os.path.join(DATA_DIR, f'champion_synergy_{tier.lower()}_200.csv'),
        os.path.join(DATA_DIR, f'champion_synergy_{tier.lower()}_all.csv'),  # Bronze uses _all
        os.path.join(PROJECT_ROOT, f'champion_synergy_{tier.lower()}_200.csv'),
        os.path.join(PROJECT_ROOT, f'champion_synergy_{tier.lower()}_all.csv'),
        os.path.join(PROJECT_ROOT, 'data', tier.lower(), f'champion_synergy_{tier.lower()}_200.csv'),
        os.path.join(PROJECT_ROOT, 'data', tier.lower(), f'champion_synergy_{tier.lower()}_all.csv'),
    ]
    
    csv_path = None
    for path in csv_paths:
        exists = os.path.exists(path)
        print(f"    Checking: {path} - {'EXISTS' if exists else 'NOT FOUND'}")
        if exists:
            csv_path = path
            print(f"    ✓ Using: {path}")
            break
    
    if csv_path:
        G = load_synergy_network(csv_path, min_games=5)
        networks[tier] = G
        print(f"\n{tier}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        
        # Generate Node2Vec embeddings
        print(f"  Generating embeddings...")
        
        use_node2vec = HAS_NODE2VEC and G.number_of_edges() > 10
        tier_embeddings = {}
        
        if use_node2vec:
            # Try proper node2vec package first
            try:
                print("  Trying Node2Vec...")
                node2vec = Node2Vec(G, dimensions=64, walk_length=30, num_walks=200, workers=1, weight_key='weight')
                model = node2vec.fit(window=10, min_count=1, batch_words=4)
                
                # Extract embeddings from node2vec
                for node in G.nodes():
                    if node in model.wv:
                        tier_embeddings[node] = model.wv[node]
                print(f"  ✓ Node2Vec successful: {len(tier_embeddings)} embeddings")
            except Exception as e:
                print(f"  Node2Vec failed: {e}")
                print("  Falling back to spectral embeddings...")
                use_node2vec = False
        
        if not use_node2vec or len(tier_embeddings) == 0:
            # Use spectral embedding as fallback
            print("  Using spectral embedding...")
            try:
                # Use Laplacian eigenmaps (simpler than node2vec but captures structure)
                L = nx.laplacian_matrix(G).astype(float)
                eigenvalues, eigenvectors = np.linalg.eigh(L.toarray())
                # Use first 64 non-zero eigenvectors
                nodes_list = list(G.nodes())
                for i, node in enumerate(nodes_list):
                    # Use eigenvectors 1-65 (skip 0 which is constant)
                    tier_embeddings[node] = eigenvectors[i, 1:65]
                print(f"  ✓ Spectral embedding: {len(tier_embeddings)} embeddings")
            except Exception as e2:
                print(f"  Spectral failed: {e2}, using random vectors")
                for node in G.nodes():
                    tier_embeddings[node] = np.random.randn(64)
                print(f"  ✓ Random embeddings: {len(tier_embeddings)} embeddings")
        
        embeddings[tier] = tier_embeddings
        
        print(f"  Generated {len(embeddings[tier])} embeddings (dim=64)")

# ============================================================================
# STEP 2: Load match data and extract team embeddings
# ============================================================================
print("\n" + "="*70)
print("STEP 2: Extracting team embeddings from match data")
print("="*70)

def load_match_data(json_path, max_matches=None):
    """Load match data from JSON"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    matches = defaultdict(list)
    for record in data:
        match_id = record.get('match_id')
        if match_id:
            matches[match_id].append(record)
    
    return dict(matches)

def extract_team_embedding(team_champions, tier_embeddings):
    """Extract team embedding by averaging champion embeddings"""
    vectors = []
    for champ in team_champions:
        if champ in tier_embeddings:
            vectors.append(tier_embeddings[champ])
    
    if len(vectors) == 0:
        return np.zeros(64)
    
    # Average embeddings
    return np.mean(vectors, axis=0)

def extract_team_features_node2vec(match_data, tier, tier_embeddings):
    """Extract features using node2vec embeddings"""
    features = {}
    
    # Get champions and winner
    team1_champs = []
    team2_champs = []
    win1 = None
    
    for record in match_data:
        champ = record.get('champion')
        ally_team = record.get('ally_team', [])
        win = record.get('win')
        
        if champ and ally_team and win is not None:
            # Team 1: reference player
            team1_champs = [champ] + ally_team
            win1 = win
            
            # Team 2: enemy team (need to find from another record)
            enemy_team = record.get('enemy_team', [])
            team2_champs = enemy_team
            break
    
    if not team1_champs or not team2_champs or win1 is None:
        return None, None
    
    # Extract embeddings for each team
    team1_emb = extract_team_embedding(team1_champs, tier_embeddings)
    team2_emb = extract_team_embedding(team2_champs, tier_embeddings)
    
    # Differential features (team1 - team2)
    diff_emb = team1_emb - team2_emb
    
    # Add features
    for i in range(64):
        features[f'emb_diff_{i}'] = diff_emb[i]
    
    # Add norm features
    features['team1_emb_norm'] = np.linalg.norm(team1_emb)
    features['team2_emb_norm'] = np.linalg.norm(team2_emb)
    features['emb_norm_diff'] = features['team1_emb_norm'] - features['team2_emb_norm']
    
    return features, win1

# Debug: Check what we have
print(f"\nDebug: Networks loaded: {list(networks.keys())}")
print(f"Debug: Embeddings loaded: {list(embeddings.keys())}")

# Process each tier
all_match_features = []

for tier in ['Bronze', 'Gold', 'Diamond']:
    if tier not in networks:
        print(f"\nSkipping {tier}: network not found")
        continue
    if tier not in embeddings:
        print(f"\nSkipping {tier}: embeddings not found")
        continue
    
    print(f"\nProcessing {tier} tier...")
    
    # Load match data - try multiple paths
    json_paths = [
        os.path.join(DATA_DIR, tier.lower(), f'{tier.lower()}_outcomes_nodupes_all.json'),
        os.path.join(DATA_DIR, tier.lower(), f'{tier.lower()}_outcomes_nodupes_all1.json'),  # Bronze variant
        os.path.join(PROJECT_ROOT, f'{tier.lower()}_200_outcomes_nodupes.json')
    ]
    
    json_path = None
    for path in json_paths:
        if os.path.exists(path):
            json_path = path
            break
    
    if not os.path.exists(json_path):
        print(f"  No data file found for {tier}")
        continue
    
    matches = load_match_data(json_path)
    print(f"  Loaded {len(matches)} matches")
    
    # Subsample Bronze
    if tier == 'Bronze' and len(matches) > 24000:
        import random
        matches = dict(random.sample(list(matches.items()), 24000))
        print(f"  Subsampled to 24000 matches")
    
    # Extract features
    tier_embeddings = embeddings[tier]
    processed = 0
    
    for match_id, match_data in matches.items():
        features, winner = extract_team_features_node2vec(match_data, tier, tier_embeddings)
        
        if features is not None:
            features['tier'] = tier
            features['match_id'] = match_id
            features['winner'] = winner
            all_match_features.append(features)
            processed += 1
        
        if processed % 5000 == 0:
            print(f"  Processed {processed} matches...")
    
    print(f"  Total processed: {processed} matches")

# Create DataFrame
if len(all_match_features) > 0:
    df = pd.DataFrame(all_match_features)
    print(f"\nExtracted features for {len(df)} matches")
    
    # Save features
    df.to_csv(os.path.join(OUTPUT_DIR, 'tables', 'node2vec_match_features.csv'), index=False)
    print(f"Saved to output/tables/node2vec_match_features.csv")
else:
    print("ERROR: No features extracted!")
    exit(1)

# ============================================================================
# STEP 3: Build predictive models
# ============================================================================
print("\n" + "="*70)
print("STEP 3: Building predictive models with Node2Vec embeddings")
print("="*70)

# Get feature columns (embedding dimensions)
feature_cols = [c for c in df.columns if c.startswith('emb_')]
print(f"Using {len(feature_cols)} Node2Vec embedding features")

# Test on combined dataset
print(f"\n--- Combined Model (All Tiers) ---")

X = df[feature_cols].fillna(0)
y = df['winner']

# Check for valid features
valid_features = [f for f in feature_cols if X[f].std() > 0]
X = X[valid_features]

if len(valid_features) < 5:
    print("Not enough valid features!")
else:
    print(f"Using {len(valid_features)} valid features")
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    # Model 1: Logistic Regression
    print("\n1. Logistic Regression")
    lr = LogisticRegression(max_iter=2000, random_state=42, solver='lbfgs')
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_proba = lr.predict_proba(X_test)[:, 1]
    lr_acc = accuracy_score(y_test, lr_pred)
    lr_auc = roc_auc_score(y_test, lr_proba)
    print(f"   Accuracy: {lr_acc:.3f}, AUC: {lr_auc:.3f}")
    
    # Model 2: Random Forest
    print("\n2. Random Forest")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)[:, 1]
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_auc = roc_auc_score(y_test, rf_proba)
    print(f"   Accuracy: {rf_acc:.3f}, AUC: {rf_auc:.3f}")
    
    # Model 3: Gradient Boosting
    print("\n3. Gradient Boosting")
    gb = GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=6)
    gb.fit(X_train, y_train)
    gb_pred = gb.predict(X_test)
    gb_proba = gb.predict_proba(X_test)[:, 1]
    gb_acc = accuracy_score(y_test, gb_pred)
    gb_auc = roc_auc_score(y_test, gb_proba)
    print(f"   Accuracy: {gb_acc:.3f}, AUC: {gb_auc:.3f}")
    
    # Summary
    print("\n" + "="*70)
    print("NODE2VEC RESULTS SUMMARY")
    print("="*70)
    print(f"{'Model':<25} {'Accuracy':>10} {'AUC':>10}")
    print("-"*70)
    print(f"{'Logistic Regression':<25} {lr_acc:>10.3f} {lr_auc:>10.3f}")
    print(f"{'Random Forest':<25} {rf_acc:>10.3f} {rf_auc:>10.3f}")
    print(f"{'Gradient Boosting':<25} {gb_acc:>10.3f} {gb_auc:>10.3f}")
    
    best_acc = max(lr_acc, rf_acc, gb_acc)
    best_auc = max(lr_auc, rf_auc, gb_auc)
    
    print("="*70)
    print(f"Best Accuracy: {best_acc:.3f}")
    print(f"Best AUC: {best_auc:.3f}")
    print("="*70)
    
    # Compare to your original results
    print("\n" + "="*70)
    print("COMPARISON TO ORIGINAL (HAND-CRAFTED FEATURES)")
    print("="*70)
    print(f"Original (hand-crafted):  Accuracy = 0.713, AUC = 0.781")
    print(f"Node2Vec (embeddings):   Accuracy = {best_acc:.3f}, AUC = {best_auc:.3f}")
    
    if best_acc > 0.71:
        print("✓ Node2Vec matches or beats original!")
    else:
        print("⚠ Node2Vec underperforms - hand-crafted features are better")

print("\n✓ Node2Vec analysis complete!")
