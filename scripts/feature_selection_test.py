"""
Feature selection test - keep only top 20 features
Compare performance vs full 80-feature model
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')

print("="*70)
print("FEATURE SELECTION TEST - TOP 20 vs ALL 80 FEATURES")
print("="*70)

# Load features
df = pd.read_csv(os.path.join(OUTPUT_DIR, 'tables', 'match_network_features.csv'))

# Get differential feature columns (exclude tier, match_id, winner, etc.)
feature_cols = [c for c in df.columns if c.startswith('diff_')]

print(f"Total features available: {len(feature_cols)}")

# Use combined dataset (all tiers) for main comparison
print(f"\nTesting on combined dataset (all tiers)")
print(f"Total matches: {len(df)}")

X = df[feature_cols].fillna(0)
y = df['winner']

# Remove constant features
valid_features = [f for f in feature_cols if X[f].std() > 0]
X = X[valid_features]
print(f"After removing constant features: {len(valid_features)}")

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Train on ALL features first
print(f"\n{'='*70}")
print(f"MODEL 1: ALL {len(valid_features)} FEATURES")
print(f"{'='*70}")
model_all = GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=6)
model_all.fit(X_train, y_train)
y_pred_all = model_all.predict(X_test)
y_proba_all = model_all.predict_proba(X_test)[:, 1]
acc_all = accuracy_score(y_test, y_pred_all)
auc_all = roc_auc_score(y_test, y_proba_all)
print(f"Accuracy: {acc_all:.3f}")
print(f"AUC: {auc_all:.3f}")

# Get feature importances and select top 20
importances = pd.DataFrame({
    'feature': valid_features,
    'importance': model_all.feature_importances_
}).sort_values('importance', ascending=False)

top_20_features = importances.head(20)['feature'].tolist()

print(f"\nTop 20 features selected:")
for i, (_, row) in enumerate(importances.head(20).iterrows(), 1):
    print(f"  {i:2d}. {row['feature']}: {row['importance']:.3f}")

# Train on TOP 20 features only
print(f"\n{'='*70}")
print(f"MODEL 2: TOP 20 FEATURES ONLY")
print(f"{'='*70}")

X_train_top20 = X_train[top_20_features]
X_test_top20 = X_test[top_20_features]

model_top20 = GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=6)
model_top20.fit(X_train_top20, y_train)
y_pred_top20 = model_top20.predict(X_test_top20)
y_proba_top20 = model_top20.predict_proba(X_test_top20)[:, 1]
acc_top20 = accuracy_score(y_test, y_pred_top20)
auc_top20 = roc_auc_score(y_test, y_proba_top20)
print(f"Accuracy: {acc_top20:.3f}")
print(f"AUC: {auc_top20:.3f}")

# Also test top 10
print(f"\n{'='*70}")
print(f"MODEL 3: TOP 10 FEATURES ONLY")
print(f"{'='*70}")

top_10_features = importances.head(10)['feature'].tolist()
X_train_top10 = X_train[top_10_features]
X_test_top10 = X_test[top_10_features]

model_top10 = GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=6)
model_top10.fit(X_train_top10, y_train)
y_pred_top10 = model_top10.predict(X_test_top10)
y_proba_top10 = model_top10.predict_proba(X_test_top10)[:, 1]
acc_top10 = accuracy_score(y_test, y_pred_top10)
auc_top10 = roc_auc_score(y_test, y_proba_top10)
print(f"Accuracy: {acc_top10:.3f}")
print(f"AUC: {auc_top10:.3f}")

# Summary
print(f"\n{'='*70}")
print("SUMMARY - FEATURE SELECTION RESULTS")
print(f"{'='*70}")
print(f"{'Model':<25} {'Accuracy':>10} {'AUC':>10} {'# Features':>12}")
print("-"*70)
print(f"{'All features':<25} {acc_all:>10.3f} {auc_all:>10.3f} {len(valid_features):>12}")
print(f"{'Top 20 features':<25} {acc_top20:>10.3f} {auc_top20:>10.3f} {20:>12}")
print(f"{'Top 10 features':<25} {acc_top10:>10.3f} {auc_top10:>10.3f} {10:>12}")
print(f"{'='*70}")

# Determine best
best_acc = max(acc_all, acc_top20, acc_top10)
best_auc = max(auc_all, auc_top20, auc_top10)

if best_acc == acc_all:
    print(f"🏆 Best Accuracy: ALL FEATURES ({acc_all:.3f})")
elif best_acc == acc_top20:
    print(f"🏆 Best Accuracy: TOP 20 FEATURES ({acc_top20:.3f})")
else:
    print(f"🏆 Best Accuracy: TOP 10 FEATURES ({acc_top10:.3f})")

if best_auc == auc_all:
    print(f"🏆 Best AUC: ALL FEATURES ({auc_all:.3f})")
elif best_auc == auc_top20:
    print(f"🏆 Best AUC: TOP 20 FEATURES ({auc_top20:.3f})")
else:
    print(f"🏆 Best AUC: TOP 10 FEATURES ({auc_top10:.3f})")

print(f"\n{'='*70}")
print("RECOMMENDATION:")
if acc_top20 >= acc_all - 0.005 and auc_top20 >= auc_all - 0.005:  # Within 0.5%
    print("✅ Use TOP 20 features - simpler model, similar performance!")
    print("   Benefits: Faster training, less overfitting, more interpretable")
else:
    print("⚠️  Stick with ALL features - they add value")
print(f"{'='*70}")
