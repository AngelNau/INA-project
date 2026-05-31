"""
Analyze where the model fails - false positives and false negatives
This reveals patterns in prediction errors
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')

print("="*70)
print("PREDICTION ERROR ANALYSIS")
print("="*70)

# Load features
features_path = os.path.join(OUTPUT_DIR, 'tables', 'match_network_features.csv')
df = pd.read_csv(features_path)

print(f"Loaded {len(df)} total matches")

# Analyze each tier separately
for tier in ['Bronze', 'Gold', 'Diamond']:
    print(f"\n{'='*70}")
    print(f"ANALYZING {tier.upper()} TIER")
    print(f"{'='*70}")
    
    tier_df = df[df['tier'] == tier].copy()
    if len(tier_df) == 0:
        print(f"No data for {tier}")
        continue
    
    # Get features
    feature_cols = [c for c in tier_df.columns if c.startswith('diff_')]
    X = tier_df[feature_cols].fillna(0)
    y = tier_df['winner']
    
    # Remove constant features
    valid_features = [f for f in feature_cols if X[f].std() > 0]
    X = X[valid_features]
    
    if len(valid_features) < 5:
        print(f"Not enough features for {tier}")
        continue
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    # Train best model (Gradient Boosting)
    model = GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=6)
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Overall metrics
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    
    print(f"\nOverall Performance:")
    print(f"  Accuracy: {accuracy:.3f}")
    print(f"  AUC: {auc:.3f}")
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives (correctly predicted losses): {tn}")
    print(f"  False Positives (predicted win, actually loss): {fp}")
    print(f"  False Negatives (predicted loss, actually win): {fn}")
    print(f"  True Positives (correctly predicted wins): {tp}")
    
    # Error rates
    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0
    
    print(f"\nError Analysis:")
    print(f"  False Positive Rate: {false_positive_rate:.3f} ({fp} matches)")
    print(f"  False Negative Rate: {false_negative_rate:.3f} ({fn} matches)")
    
    # Analyze wrong predictions
    wrong_mask = y_test != y_pred
    wrong_predictions = X_test[wrong_mask].copy()
    wrong_actual = y_test[wrong_mask]
    wrong_proba = y_proba[wrong_mask]
    
    if len(wrong_predictions) > 0:
        print(f"\nAnalyzing {len(wrong_predictions)} wrong predictions...")
        
        # Key features for wrong predictions
        key_features = ['diff_team_avg_synergy_winrate', 'diff_synergy_x_centrality', 
                       'diff_synergy_x_clustering', 'diff_team_avg_degree']
        
        print(f"\nFeature values for WRONG predictions:")
        for feat in key_features:
            if feat in wrong_predictions.columns:
                avg_val = wrong_predictions[feat].mean()
                std_val = wrong_predictions[feat].std()
                print(f"  {feat}: {avg_val:.4f} ± {std_val:.4f}")
        
        # Compare to correct predictions
        correct_mask = y_test == y_pred
        correct_predictions = X_test[correct_mask]
        
        print(f"\nFeature values for CORRECT predictions (for comparison):")
        for feat in key_features:
            if feat in correct_predictions.columns:
                avg_val = correct_predictions[feat].mean()
                std_val = correct_predictions[feat].std()
                print(f"  {feat}: {avg_val:.4f} ± {std_val:.4f}")
        
        # Analyze prediction confidence
        print(f"\nPrediction Confidence for WRONG predictions:")
        print(f"  Mean probability: {wrong_proba.mean():.3f}")
        print(f"  Std probability: {wrong_proba.std():.3f}")
        print(f"  Close calls (0.4-0.6 probability): {((wrong_proba > 0.4) & (wrong_proba < 0.6)).sum()} / {len(wrong_proba)}")
        
        # Find most confident errors
        if len(wrong_proba) > 0:
            if wrong_actual.iloc[0] == 0:  # False positive
                confident_fp = wrong_proba[wrong_actual == 0].max() if len(wrong_proba[wrong_actual == 0]) > 0 else 0
                print(f"  Most confident false positive: {confident_fp:.3f} (predicted win with {confident_fp:.1%} confidence, but lost)")
            
            if wrong_actual.iloc[0] == 1:  # False negative  
                confident_fn = 1 - wrong_proba[wrong_actual == 1].min() if len(wrong_proba[wrong_actual == 1]) > 0 else 0
                print(f"  Most confident false negative: {confident_fn:.3f} (predicted loss with {1-wrong_proba[wrong_actual == 1].min():.1%} confidence, but won)")

print("\n" + "="*70)
print("KEY INSIGHTS FOR YOUR REPORT:")
print("="*70)
print("1. Which tier has highest error rate?")
print("2. Are errors mostly 'close calls' (50-50) or 'confident mistakes'?")
print("3. Do wrong predictions have different feature patterns?")
print("4. This reveals model limitations and areas for improvement!")
print("="*70)
