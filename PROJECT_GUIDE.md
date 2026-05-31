# Team Composition Networks Predict Success: Complete Project Guide

## Project Overview

**Research Question**: Can network structure of team compositions predict match outcomes in League of Legends, and does this differ across skill tiers (Bronze, Gold, Diamond)?

**Network Science Concepts Used**:
- Graph Theory (nodes = champion-role pairs, edges = co-occurrence)
- Community Detection (Louvain algorithm)
- Centrality Measures (degree, betweenness, eigenvector)
- Modularity (clustered vs random structures)
- Machine Learning on Network Features

---

## Folder Structure

```
INA-project/
├── data/
│   ├── bronze/          # Bronze tier raw data
│   ├── gold/            # Gold tier raw data
│   ├── diamond/         # Diamond tier raw data
│   └── champ_names.txt  # Champion list
├── scripts/
│   ├── generate_all_synergy_networks.py  # Step 1: Build networks
│   └── network_analysis.py              # Steps 2-7: Full analysis
├── output/
│   ├── tables/          # CSV results
│   └── figures/         # Visualizations
└── PROJECT_GUIDE.md     # This file
```

---

## Detailed Explanation of Each Component

### STEP 1: Generate Synergy Networks (`generate_all_synergy_networks.py`)

**The Idea**:
We want to understand which champions work well together. In League of Legends, 5 players form a team with specific roles (TOP, JUNGLE, MIDDLE, BOTTOM, UTILITY). If two champions appear together frequently on winning teams, they have "synergy."

**How It Works**:
1. **Input**: Match records in JSON format
   ```json
   {
     "match_id": "EUW1_7861727102",
     "champion": "Yasuo",
     "position": "MIDDLE",
     "win": false,
     "ally_team": ["MonkeyKing", "LeeSin", "Vayne", "Senna"],
     "enemy_team": ["Yone", "Zaahen", "Veigar", "Varus", "Seraphine"]
   }
   ```

2. **Node Creation**: Each champion-position combination becomes a node
   - Example: `Yasuo_MIDDLE`, `LeeSin_JUNGLE`, `Vayne_BOTTOM`

3. **Edge Creation**: For each 5-player team, create edges between all pairs
   - A team of 5 creates C(5,2) = 10 edges
   - Edge weight = number of games played together
   - Edge attribute "winrate" = % of games won together

4. **Output**: CSV with columns:
   - `node1`, `node2`: The two champions
   - `total_games`: How many times they played together
   - `wins`, `losses`: Win/loss counts
   - `winrate`: wins / total_games

**Why This Matters**:
- Reveals which champion combinations are popular
- Shows which pairs win more often
- Creates a network we can analyze with graph algorithms

---

### STEP 2: Compute Network Metrics (`network_analysis.py` - Step 2)

**The Idea**:
Different skill tiers might have different network structures. Higher-ranked players might use more "clustered" strategies (specific champion combinations that work well).

**Metrics Computed**:

1. **Density**: What fraction of possible edges exist?
   - High density = many different champion combinations used
   - Low density = few specific combinations used

2. **Modularity**: How "community-like" is the structure?
   - High modularity (0.3-0.7) = distinct groups of champions that cluster together
   - Low modularity = random connections
   - Computed using Louvain algorithm

3. **Average Clustering Coefficient**: Do teammates form triangles?
   - If A plays with B, and B plays with C, does A play with C?
   - Higher = more synergistic team compositions

4. **Centrality Measures**:
   - **Degree Centrality**: How many partners does each champion have?
   - **Betweenness Centrality**: Which champions bridge different groups?
   - **Eigenvector Centrality**: Which champions connect to other important champions?

5. **Connected Components**: Is the network one piece or fragmented?

**Code Flow**:
```python
for each tier:
    Load synergy network
    Compute density, modularity, clustering
    Run community detection (Louvain)
    Calculate all centrality measures
    Save to network_metrics_comparison.csv
```

---

### STEP 3: Community Structure Analysis (`network_analysis.py` - Step 3)

**The Idea**:
Network communities reveal "meta" strategies - groups of champions that are frequently played together. Comparing communities across tiers shows how strategies evolve.

**Analysis Performed**:

1. **Community Detection**: Using Louvain algorithm
   - Maximizes modularity
   - Finds natural groups in the network
   - Each community = a "strategy cluster"

2. **Role Composition Analysis**:
   - For each community, count how many TOP, JUNGLE, etc.
   - Do communities represent specific team compositions?

3. **Cross-Tier Comparison**:
   - Do Bronze and Diamond have similar communities?
   - Jaccard similarity between community memberships

**Example Output**:
```
Diamond Community 0 (45 members):
  TOP: 8 (17.8%), JUNGLE: 9 (20.0%), MIDDLE: 9 (20.0%), 
  BOTTOM: 10 (22.2%), UTILITY: 9 (20.0%)
  → Well-balanced community
```

---

### STEP 4: Extract Network Features (`network_analysis.py` - Step 4)

**The Idea**:
Can we predict which team will win BEFORE the game starts, using only network properties of their champion picks?

**Features Extracted Per Team** (25+ features):

**A. Centrality Features**:
- `team_avg_degree`: Average popularity of team champions
- `team_avg_betweenness`: How much team bridges different strategies
- `team_avg_eigenvector`: How "important" are team champions in the network
- Plus std and max versions

**B. Network Structure Features**:
- `team_clustering`: How well-connected are the 5 champions?
  - 10 = all possible edges present (fully synergized)
  - 0 = no edges (random picks)
- `team_avg_synergy_games`: How often have these pairs been played?
  - Higher = more "meta" composition
- `team_avg_synergy_winrate`: Historical winrate of these pairs
- `team_synergy_edges`: Count of existing edges (0-10)

**C. Strategic Features**:
- `role_diversity`: How many unique roles (1-5)?
- `has_standard_roles`: Binary (1 if all 5 roles present)
- `community_coherence`: 1 / (number of communities spanned)
  - Higher = all champions from same strategy cluster
- `meta_conformity`: Total games played by these pairs
  - Higher = more common/proven composition

**D. Differential Features**:
For each match, compute Team1 - Team2 for all features:
- `diff_team_clustering`: Which team has better internal synergy?
- `diff_team_avg_eigenvector`: Which team has more central champions?
- etc.

**Why Differential Features**:
- Predicting winner is a binary choice (Team1 or Team2)
- Relative differences matter more than absolute values
- Model learns: "if Team1 has higher clustering than Team2, Team1 wins"

---

### STEP 5: Predictive Modeling (`network_analysis.py` - Step 5)

**The Idea**:
Train machine learning models to predict match outcomes using only network features. If successful, it proves that network structure matters for winning.

**Models Used**:

1. **Logistic Regression**:
   - Linear model, easy to interpret
   - Coefficients show which features increase win probability
   - Good baseline

2. **Random Forest**:
   - Ensemble of decision trees
   - Captures non-linear relationships
   - Provides feature importance rankings
   - Usually more accurate

**Training Process**:
```python
for each tier:
    X = differential_features (team1 - team2)
    y = winner (1 if team1 wins, 0 otherwise)
    
    Split: 70% training, 30% testing
    Train both models
    Evaluate: Accuracy and AUC-ROC
    
    Extract feature importance from Random Forest
```

**Evaluation Metrics**:
- **Accuracy**: % of correct predictions
  - Random guessing = 50%
  - Good model = 60-70%
- **AUC-ROC**: Area under ROC curve
  - 0.5 = random
  - 0.7+ = decent predictive power
  - 0.8+ = strong predictor

**Expected Results**:
- Higher tiers (Diamond) might be MORE predictable
  - Players follow meta more strictly
  - Network structure matters more
- Lower tiers (Bronze) might be LESS predictable
  - More random champion picks
  - Individual skill matters more than composition

---

### STEP 6: Analysis Summary (`network_analysis.py` - Step 6)

**Key Findings Reported**:

1. **Network Structure Differences**:
   - Compare modularity across tiers
   - Hypothesis: Diamond > Gold > Bronze in modularity

2. **Model Performance**:
   - Report accuracy and AUC for each tier
   - Show that network features predict wins

3. **Most Important Features**:
   - Which network properties matter most?
   - Team clustering? Centrality? Meta-conformity?

4. **Key Insights**:
   - Does synergy matter for winning?
   - Do higher-tier players use more synergized comps?
   - Which champions are most "central"?

---

### STEP 7: Visualizations (`network_analysis.py` - Step 7)

**Four Publication-Ready Figures**:

1. **network_metrics_comparison.png**:
   - 4 subplots: Density, Modularity, Clustering, Winrate
   - Bar chart comparing Bronze/Gold/Diamond
   - Color-coded: Bronze=#CD7F32, Gold=#FFD700, Diamond=#B9F2FF

2. **model_performance.png**:
   - Bar chart of AUC scores
   - Compare Logistic Regression vs Random Forest
   - Show baseline (random = 0.5)

3. **feature_importance.png**:
   - Horizontal bar chart
   - Top 15 most important features
   - Clean labels (remove "diff_" prefix)

4. **centrality_distribution.png**:
   - 3 histograms (one per tier)
   - Shows eigenvector centrality distribution
   - Reveals if higher tiers use more "central" champions

All figures saved at 300 DPI for publication quality.

---

## How to Run Everything

### Step 1: Generate Synergy Networks
```bash
cd scripts
python generate_all_synergy_networks.py
```
**What happens**:
- Reads JSON files from data/bronze/, data/gold/, data/diamond/
- Creates champion_synergy_*_all.csv in each folder
- Takes ~1-2 minutes per tier

### Step 2: Run Full Analysis
```bash
python network_analysis.py
```
**What happens**:
- Loads all three synergy networks
- Computes all network metrics
- Runs community detection
- Extracts features from all matches
- Trains ML models
- Generates visualizations
- Takes ~5-10 minutes total

### Output Structure
```
output/
├── tables/
│   ├── network_metrics_comparison.csv    # Network statistics
│   ├── community_analysis.txt           # Community details
│   ├── match_network_features.csv         # Features per match
│   ├── model_performance_by_tier.csv      # ML results
│   └── feature_importance_by_tier.csv     # Feature rankings
└── figures/
    ├── network_metrics_comparison.png     # Tier comparison
    ├── model_performance.png              # ML accuracy
    ├── feature_importance.png             # Key predictors
    └── centrality_distribution.png        # Centrality histograms
```

---

## Research Contribution

**What Makes This Interesting**:

1. **Novel Application**: Network science to esports team composition
2. **Cross-Tier Comparison**: How strategies evolve with skill
3. **Predictive Power**: Can we predict wins from draft alone?
4. **Actionable Insights**: Which team compositions work best?

**Expected Findings**:
- Higher tiers have more modular networks (specialized strategies)
- Team clustering is a strong predictor of wins
- "Meta" compositions (high meta_conformity) win more
- Diamond players pick more "central" champions

---

## Technical Details

**Libraries Used**:
- `networkx`: Graph creation and analysis
- `community` (python-louvain): Community detection
- `pandas`: Data manipulation
- `scikit-learn`: Machine learning
- `matplotlib` + `seaborn`: Visualization

**Key Algorithms**:
- Louvain community detection
- Eigenvector centrality (power iteration)
- Random Forest (100 estimators, max_depth=10)
- Train-test split (70/30, stratified)

**Network Properties**:
- Nodes: ~100-200 per tier (champion-role pairs)
- Edges: ~1000-5000 per tier (champion pairs)
- Undirected, weighted graph
- Edge weights: game co-occurrence counts

---

## Next Steps for Your Report

1. **Run the analysis** - Generate all outputs
2. **Examine results** - What did you find?
3. **Write PNAS report** (~3 pages):
   - Abstract: What you did, what you found
   - Methods: Data, network construction, ML pipeline
   - Results: Tables and figures
   - Discussion: Interpretation, limitations, future work

4. **Submit to Gradescope**:
   - Entry code: RVYW5D
   - Due: May 31st, 11:59pm

---

## Troubleshooting

**Issue**: "File not found" errors
**Fix**: Make sure you're running from the scripts/ folder, or use full paths

**Issue**: Out of memory
**Fix**: The full datasets are large. If needed, modify to use the _200.json files instead

**Issue**: Import errors
**Fix**: Install required packages:
```bash
pip install pandas numpy networkx python-louvain scipy scikit-learn matplotlib seaborn
```

---

## Questions?

This is a complete, publication-ready network science analysis. The methodology combines:
- Graph theory
- Community detection
- Feature engineering
- Machine learning
- Statistical comparison across groups

Perfect for your INA course project and potentially SCORES '26 submission!
