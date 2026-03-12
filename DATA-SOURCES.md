# March Madness Prediction Model - Data Compilation

## Overview
Build a machine learning model to predict NCAA Men's Basketball Tournament (March Madness) outcomes. The 2025 tournament just concluded with Florida defeating Houston 65-63. For 2026, we'll need current season data + historical patterns.

## Data Sources (All Public)

### 1. **Kaggle Datasets** (Most Comprehensive)
- **Primary:** "March Madness Historical Dataset (2002-2025)" by Jonathan Pilafas
  - URL: https://www.kaggle.com/datasets/jonathanpilafas/2024-march-madness-statistical-analysis
  - Includes: KenPom efficiency ratings, Four Factors (shooting, rebounding, turnovers, FT rate)
  - Coverage: Team stats, game results, tournament outcomes 2002-2025
  
- **Secondary:** "March Madness Data (2008-2026)"
  - URL: https://www.kaggle.com/datasets/nishaanamin/march-madness-data
  - Men's data 2008-2026 (2020 excluded - cancellation)
  
- **Competition:** "March Machine Learning Mania 2026"
  - URL: https://www.kaggle.com/competitions/march-machine-learning-mania-2026/data
  - Updates closer to tournament, includes women's + men's data

### 2. **Sports Reference** (Raw Stats)
- Men's tournament: https://www.sports-reference.com/cbb/postseason/men/2025-ncaa.html
- Includes: Game scores, team matchups, first/second round results
- Historical data available back to 1930s

### 3. **NCAA.org** (Official)
- Tournament bracket data
- Attendance figures & viewership metrics
- Official seeding information

## Key Features to Extract

### Team Performance Metrics
- **Efficiency Ratings** (from KenPom)
  - Adjusted Offensive Efficiency (points per 100 possessions)
  - Adjusted Defensive Efficiency
  - Adjusted Tempo
  
- **Four Factors** (predictive power: 40% FG%, 30% TO%, 20% REB%, 10% FT%)
  - Effective Field Goal % (accounts for 3-pointers)
  - Turnover Ratio (turnovers per possession)
  - Offensive Rebounding %
  - Free Throw Rate
  
- **Advanced Stats**
  - Strength of Schedule (SOS) - difficulty of opponents faced
  - Relative Power Index (RPI) - NCAA's ranking system
  - NET Rating (offensive efficiency - defensive efficiency)
  - Win-Loss Record (overall + conference)

### Tournament Context
- **Seeding** (1-16, strong predictor of first/second round outcomes)
- **Geography** (travel distance, home court proximity)
- **Injury Status** (key players healthy/out)
- **Conference Strength** (is team from Power 5 or mid-major?)
- **Tournament Experience** (seniors + prior tournament runs)

## Historical Patterns (2002-2025)

### Seed-Based Win Probabilities
- #1 seeds: ~95% first round, ~75% Elite Eight+, ~25% Final Four
- #2 seeds: ~90% first round, ~60% Elite Eight+, ~15% Final Four
- #8 seeds: ~45% first round (upsets happen here)
- #11+ seeds: ~20% first round, rare Elite Eight appearances

### Upset Patterns
- **Lowest upset rate in history:** 2025 tournament (no top-4 seeds lost in first round)
- **Sweet 16 surprise:** Mid-major teams (#5-8) often beat lower seeds (#9-12)
- **SEC dominance:** 2025 had 14/16 SEC teams in tournament (record)

### Statistical Correlations
- Offensive Efficiency > Defensive Efficiency for tournament success
- Turnover Ratio inversely correlated with tournament run length
- Teams with SOS < -3 (weak schedule) underperform in tournament
- Rebounding advantage predicts close game outcomes

## Data Collection Workflow

### Phase 1: Historical Data (2002-2025)
1. Download Kaggle datasets (CSV format)
2. Extract: team_id, year, seed, tournament_result, efficiency_metrics
3. Calculate: upset indicator (actual seed vs expected), statistical deltas

### Phase 2: 2025-2026 Season Data
1. **Current season stats** (Dec 2025 - Mar 2026)
   - Scrape Sports Reference or ESPN for live stats
   - Update team efficiency ratings weekly
   - Track injury reports (ESPN Health & Injury)
   
2. **Seeding prediction** (March bracket release)
   - NCAA releases official bracket ~2 weeks before tournament
   - Use RPI/NET rankings released by NCAA

3. **Strength of Schedule**
   - Calculate SOS for each team before tournament
   - Available on Sports Reference / RPI rankings

## Model Architecture Recommendations

### Features (Ordered by Importance)
1. Seed difference (seed1 - seed2) - strongest single predictor
2. Adjusted Efficiency Differential (Offensive - Defensive)
3. Four Factors (especially shooting % and turnover %)
4. Strength of Schedule
5. Win-Loss % in conference
6. Relative Power Index ranking
7. Tournament experience (years in tournament)
8. Conference quality (P5 vs mid-major)

### Target Variable
- Binary: Win/Loss in matchup (for 1st/2nd round modeling)
- Multi-class: Tournament advancement level (1st round, 2nd, Elite 8, Final 4, Champion)
- Regression: Probability of tournament advancement

### Model Candidates
- **Logistic Regression** (baseline, interpretable)
- **Random Forest** (captures non-linear seed/efficiency interactions)
- **XGBoost** (handles imbalanced tournament runs)
- **Neural Network** (if features > 30)
- **Ensemble** (combine multiple models, weight by backtest Sharpe)

## Data Format for Claude Code

### CSV Template (Team Stats)
```
year,team_id,team_name,seed,eff_offensive,eff_defensive,fg_pct,to_ratio,reb_pct,ft_rate,sos,rpi_rank,tournament_result
2025,1,Florida,1,120.5,86.3,0.521,0.128,0.538,0.301,-1.2,5,Champion
2025,2,Houston,1,118.2,84.1,0.512,0.135,0.525,0.295,-0.8,8,Runner-up
...
```

### CSV Template (Game Matchups)
```
year,round,seed1,seed2,team1_id,team1_name,team2_id,team2_name,winner_id,team1_efficiency_differential,team1_sos
2025,R1,1,16,Florida,Northeast_1,Florida_Gulf_Coast,Florida,19.5,-1.2
...
```

## Implementation Timeline for Claude Code

**Goal:** Build end-to-end prediction pipeline (input: 2026 season data, output: tournament bracket predictions)

### Step 1: Data Pipeline
- Download Kaggle datasets
- Parse historical CSV, clean/normalize
- Calculate feature engineering (deltas, ratios, z-scores)

### Step 2: Feature Engineering
- Seed difference transformer
- Efficiency differential calculation
- SOS normalization (0-1 scale)
- Four Factors weighting

### Step 3: Model Training
- Split 2002-2024 as train, 2025 as validation
- Train XGBoost on first/second round games (highest data volume)
- Backtest on 2024-2025 tournaments, report Sharpe ratio

### Step 4: Tournament Prediction
- Ingest 2026 season stats (to be available ~Mar 2026)
- Generate matchup predictions for all possible pairings
- Output: Bracket with win probabilities per round
- Format: Interactive bracket JSON (can be visualized)

## Success Metrics
- **Accuracy:** Correct winner prediction in 70%+ of first-round games
- **Calibration:** Model confidence matches actual win rate
- **Bracket Scoring:** 80+ points on standard March Madness scoring (1/2/4/8/16/32 per round)
- **Upset Detection:** Identify 2+ upsets before bracket release

## Notes for Claude Code
- 2025 tournament data is publicly available; use it for backtesting
- Sports Reference has comprehensive historical tournament results (free)
- KenPom data is the gold standard (verified by professional predictors)
- Seed is the strongest single feature; don't over-engineer
- Tournament is biased toward #1-4 seeds; model must account for this prior
- Build modular: data_pipeline() → feature_engineering() → model.predict() → bracket_generator()
- Test on 2024-2025 before deploying to 2026

---

**Ready for Claude Code to build!** Feed him this doc + prompt to construct the full pipeline.
