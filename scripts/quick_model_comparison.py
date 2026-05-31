"""
Quick model comparison: Add KNN to the comparison
Run on Gold tier only for speed
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')

print("="*60)
print("QUICK MODEL COMPARISON - ADDING KNN")
print("="*60)

# Load features
df = pd.read_csv(os.path.join(OUTPUT_DIR, 'tables', 'match_network_features.csv'))

# Use Gold tier
gold_df = df[df['tier'] == 'Gold'].copy()
print(f"Testing on {len(gold_df)} Gold matches")

# Get features
feature_cols = [c for c in gold_df.columns if c.startswith('diff_')]
X = gold_df[feature_cols].fillna(0)
y = gold_df['winner']

# Remove constant features
valid_features = [f for f in feature_cols if X[f].std() > 0]
X = X[valid_features]
print(f"Using {len(valid_features)} features")

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

results = []

# 1. Logistic Regression
print("\n1. Logistic Regression")
lr = LogisticRegression(max_iter=2000, random_state=42)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_proba = lr.predict_proba(X_test)[:, 1]
acc = accuracy_score(y_test, lr_pred)
auc = roc_auc_score(y_test, lr_proba)
print(f"   Accuracy: {acc:.3f}, AUC: {auc:.3f}")
results.append(('Logistic Regression', acc, auc))

# 2. Random Forest
print("\n2. Random Forest")
rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:, 1]
acc = accuracy_score(y_test, rf_pred)
auc = roc_auc_score(y_test, rf_proba)
print(f"   Accuracy: {acc:.3f}, AUC: {auc:.3f}")
results.append(('Random Forest', acc, auc))

# 3. Gradient Boosting
print("\n3. Gradient Boosting")
gb = GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=6)
gb.fit(X_train, y_train)
gb_pred = gb.predict(X_test)
gb_proba = gb.predict_proba(X_test)[:, 1]
acc = accuracy_score(y_test, gb_pred)
auc = roc_auc_score(y_test, gb_proba)
print(f"   Accuracy: {acc:.3f}, AUC: {auc:.3f}")
results.append(('Gradient Boosting', acc, auc))

# 4. KNN - NEW!
print("\n4. KNN (K=5) - NEW MODEL")
print("   Scaling features for KNN...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
knn_pred = knn.predict(X_test_scaled)
knn_proba = knn.predict_proba(X_test_scaled)[:, 1]
acc = accuracy_score(y_test, knn_pred)
auc = roc_auc_score(y_test, knn_proba)
print(f"   Accuracy: {acc:.3f}, AUC: {auc:.3f}")
results.append(('KNN (K=5)', acc, auc))

# Also try K=10
print("\n5. KNN (K=10) - NEW MODEL")
knn10 = KNeighborsClassifier(n_neighbors=10)
knn10.fit(X_train_scaled, y_train)
knn10_pred = knn10.predict(X_test_scaled)
knn10_proba = knn10.predict_proba(X_test_scaled)[:, 1]
acc = accuracy_score(y_test, knn10_pred)
auc = roc_auc_score(y_test, knn10_proba)
print(f"   Accuracy: {acc:.3f}, AUC: {auc:.3f}")
results.append(('KNN (K=10)', acc, auc))

# Summary
print("\n" + "="*60)
print("SUMMARY - MODEL COMPARISON (Gold Tier)")
print("="*60)
print(f"{'Model':<25} {'Accuracy':>10} {'AUC':>10}")
print("-"*60)
for model, acc, auc in sorted(results, key=lambda x: x[2], reverse=True):
    print(f"{model:<25} {acc:>10.3f} {auc:>10.3f}")

best = max(results, key=lambda x: x[2])
print("="*60)
print(f"🏆 BEST MODEL: {best[0]} - Accuracy: {best[1]:.3f}, AUC: {best[2]:.3f}")
print("="*60)

print("\nKNN Notes:")
print("- KNN requires feature scaling (distance-based)")
print("- K=5 and K=10 are standard choices")
print("- Compare to your full-network GB: 71.2%, 0.780 AUC")
