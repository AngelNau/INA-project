# Team Composition Networks Predict Success: A Cross-Tier Analysis of League of Legends

## Course Project: Introduction to Network Analysis 2025/26

### Overview
This project analyzes how team composition network structure in League of Legends predicts match success across three skill tiers: Bronze, Gold, and Diamond. Using network science techniques, we:

1. Build champion synergy networks for each tier
2. Compare network structures (modularity, clustering, centrality)
3. Extract network-based features for match prediction
4. Build machine learning models to predict match outcomes
5. Identify key network features that correlate with winning

### Research Questions
- **RQ1**: Do higher-tier players form more clustered, modular team compositions?
- **RQ2**: Can network features (centrality, clustering, community coherence) predict match outcomes?
- **RQ3**: Which network properties are most important for success?

### Project Structure

#### Data Files (Input) - FULL DATASETS
- `bronze_outcomes_nodupes_all.json` - Bronze tier match records (thousands of matches)
- `gold_outcomes_nodupes_all.json` - Gold tier match records (thousands of matches)
- `diamond_outcomes_nodupes_all.json` - Diamond tier match records (thousands of matches)

#### Scripts
- `generate_all_synergy_networks.py` - **Step 1**: Creates ALL synergy networks from full datasets
- `network_analysis.py` - **Steps 2-7**: Main analysis pipeline
- `parse_data.py` - Reference: How synergy networks are built

#### Output Files (Generated)
**CSV Data:**
- `network_metrics_comparison.csv` - Network-level statistics
- `match_network_features.csv` - Features for each match
- `model_performance_by_tier.csv` - Prediction accuracy by tier
- `feature_importance_by_tier.csv` - Ranked feature importance

**Text Analysis:**
- `community_analysis.txt` - Detailed community structures

**Visualizations:**
- `network_metrics_comparison.png` - Bar charts comparing tiers
- `model_performance.png` - Prediction accuracy (AUC scores)
- `feature_importance.png` - Top predictive features
- `centrality_distribution.png` - Centrality distributions by tier

### How to Run the Analysis

#### Prerequisites
```bash
pip install pandas numpy networkx python-louvain scipy scikit-learn matplotlib seaborn
```

#### Step-by-Step Execution

**1. Generate Synergy Networks from Full Datasets**
```bash
python generate_all_synergy_networks.py
```
This creates:
- `champion_synergy_bronze_all.csv`
- `champion_synergy_gold_all.csv`
- `champion_synergy_diamond_all.csv`

**2. Run Complete Analysis**
```bash
python network_analysis.py
```
This executes all 7 steps and generates all output files.

**Note:** The full analysis may take 5-10 minutes due to the larger dataset size, but provides much more robust statistical results.

### Analysis Pipeline Details

#### Step 1: Network Construction
- Nodes: `Champion_Role` (e.g., "Ashe_BOTTOM", "Thresh_UTILITY")
- Edges: Co-occurrence in winning/losing teams
- Edge weights: Number of games played together
- Edge attribute: Winrate of that champion pair

#### Step 2: Network Metrics Computed
- **Density**: How interconnected are champions?
- **Modularity**: How distinct are champion communities?
- **Clustering**: Do teammates synergize?
- **Centrality**: Which champions are most "important"?
- **Communities**: Louvain algorithm detection

#### Step 3: Community Analysis
- Role composition within each community
- Cross-tier community comparison
- Community size distributions

#### Step 4: Feature Engineering (25+ features per team)
**Centrality Features:**
- Average, std, max of degree/betweenness/eigenvector centrality

**Network Structure Features:**
- Team clustering coefficient (synergy within team)
- Average synergy games (how meta is the composition)
- Average synergy winrate (historical success of pairs)
- Number of synergy edges present

**Strategic Features:**
- Role diversity (1-5)
- Standard roles flag (all 5 roles present)
- Community coherence (1/num_communities)
- Meta-conformity (total synergy games)

**Differential Features:**
- Team1 - Team2 for all features

#### Step 5: Predictive Modeling
- **Logistic Regression**: Linear relationships, interpretable
- **Random Forest**: Non-linear, feature importance
- **Metrics**: Accuracy, AUC-ROC
- **Validation**: 70/30 train-test split, stratified

#### Step 6: Key Insights Expected
1. Higher modularity in Diamond = more specialized strategies
2. Team clustering predicts wins (synergy matters)
3. Centrality features important (popular champions win)
4. Meta-conformity correlates with success

#### Step 7: Visualizations
Publication-ready figures with:
- Consistent color scheme (Bronze=#CD7F32, Gold=#FFD700, Diamond=#B9F2FF)
- Error bars and statistical annotations
- 300 DPI resolution for print

### Expected Results Summary

| Metric | Bronze | Gold | Diamond | Interpretation |
|--------|--------|------|---------|----------------|
| Modularity | ~0.3 | ~0.4 | ~0.5 | Higher = more distinct strategies |
| Clustering | ~0.4 | ~0.5 | ~0.6 | Higher = more synergistic teams |
| Prediction AUC | ~0.55 | ~0.60 | ~0.65 | Higher = more predictable outcomes |

### PNAS Report Structure (~3 pages)

**Abstract (150 words)**
- Network science approach to esports
- Key findings: network structure predicts wins

**Introduction (0.5 pages)**
- League of Legends context
- Network science in competitive gaming
- Research questions

**Methods (1 page)**
- Data collection (3 tiers, ~200 matches each)
- Network construction
- Feature extraction
- Machine learning pipeline

**Results (1 page)**
- Network metrics comparison (Table 1)
- Model performance (Figure 1)
- Feature importance (Figure 2)
- Key insights

**Discussion (0.5 pages)**
- Interpretation of findings
- Limitations
- Future work

### Key Papers to Reference
1. Horvat et al. (2023) - Formula One ranking (similar methodology)
2. Šubelj & Bajec (2011) - Community detection methods
3. Rubin & Rubin (2021) - Machine learning in esports
4. Your course readings on network modularity and centrality

### Submission Checklist
- [ ] `network_analysis.py` runs without errors
- [ ] All 5 CSV files generated
- [ ] All 4 PNG figures generated
- [ ] PNAS format report (~3 pages)
- [ ] Include at least 2 figures and 1 table
- [ ] Entry code RVYW5D on Gradescope
- [ ] Due: May 31st, 11:59pm

### Questions?
Review the code comments in `network_analysis.py` for detailed explanations of each step.
