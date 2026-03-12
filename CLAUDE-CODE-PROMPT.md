Build an end-to-end March Madness (NCAA Men's Basketball Tournament) prediction model with the following requirements:

## Data Sources
1. Download from Kaggle:
   - "March Madness Historical Dataset (2002-2025)" by Jonathan Pilafas
   - Extract team stats, KenPom efficiency, Four Factors, tournament results
   
2. Historical tournament outcomes from Sports Reference (https://www.sports-reference.com/cbb/postseason/men/)
3. Create synthetic 2026 season data for testing (or use 2024-2025 actual data for backtesting)

## Architecture

### 1. Data Pipeline (data_pipeline.py)
- Load Kaggle CSV (historical team stats 2002-2025)
- Parse tournament outcomes (seed, round reached, winner/loser)
- Create game matchup dataset (team1 vs team2 → winner)
- Handle missing values, normalize stats to 0-1 scale
- Output: train_games.csv, validation_games.csv, features.csv

### 2. Feature Engineering (feature_engineering.py)
Core features (ordered by importance):
- seed_difference = seed1 - seed2 (strongest predictor)
- eff_differential = (team1_off_eff - team1_def_eff) - (team2_off_eff - team2_def_eff)
- fg_pct_avg = (team1_fg_pct + team2_fg_pct) / 2
- turnover_ratio_differential = team1_to_ratio - team2_to_ratio
- rebound_pct_differential = team1_reb_pct - team2_reb_pct
- sos_differential = team1_sos - team2_sos (strength of schedule)
- rpi_differential = team1_rpi_rank - team2_rpi_rank
- conference_p5 = 1 if team in Power 5, 0 otherwise
- tournament_experience = years_in_tournament_last_5_years

Create separate datasets for:
- First round (most games, most data, baseline model)
- Elite Eight+ (deeper runs, rarer outcomes, separate model)
- All rounds ensemble (weighted ensemble of above)

### 3. Model Training (model_training.py)
Primary model: XGBoost (handles non-linear seed/efficiency interactions)
Baseline: Logistic Regression (for comparison)
Ensemble: Average predictions from both

Training procedure:
- Train set: 2002-2024 tournaments (all games)
- Validation set: 2025 tournament (test on actual games)
- Hyperparameters: 
  * learning_rate=0.1, max_depth=6, n_estimators=500
  * min_child_weight=5 (reduce overfitting to seed)
  * subsample=0.8, colsample_bytree=0.8

Metrics to report:
- Accuracy (% correct predictions)
- AUC-ROC (probability calibration)
- Confusion matrix (upsets vs expected)
- Feature importance ranking

Backtest 2025 tournament:
- Predict all actual 2025 matchups
- Report: Correct predictions, upset accuracy, confidence distribution

### 4. Bracket Generator (bracket_generator.py)
Input: 2026 seeding + 16 team stats (after official bracket release)
Output:
- JSON bracket: {"matchup_id": 1, "team1": "...", "team2": "...", "pred_winner": "...", "win_probability": 0.72}
- HTML visualization: Interactive bracket with predictions
- CSV predictions: All possible tournament matchups (first round to finals)

Bracket scoring:
- Points per round: 1 (R1) / 2 (R2) / 4 (Sweet 16) / 8 (Elite 8) / 16 (Final 4) / 32 (Finals)
- Target: 80+ points on standard scoring

### 5. Testing & Validation (main.py)
1. Backtest 2024-2025 tournaments
   - Predict actual matchups from historical data
   - Report accuracy per round
   - Identify model weaknesses (upsets, Cinderellas, etc.)

2. Generate sample 2026 bracket (using 2024-2025 stats as proxy)
   - Show top predictions (high confidence)
   - Show upset picks (model contrarian calls)
   - Show Final Four predictions

3. Error analysis:
   - Where does model fail? (specific seeds, specific conferences)
   - Calibration: Is 72% prediction actually correct 72% of the time?
   - Compare to seed-based baseline (seed difference alone)

## Key Insights to Implement

1. **Seed is strongest single predictor** - don't over-engineer features
2. **Upsets cluster** - #8 vs #9 is 50/50, not determined by stats
3. **Four Factors matter** - Effective FG%, Turnover %, Rebound %, FT rate predict close games
4. **Tournament surprise factor** - 2025 had NO top-4 seed upsets (rare), model must allow for variance
5. **Conference strength varies** - SEC teams beat mid-major teams with equal seed
6. **Travel distance** - Western teams getting to distant East Coast venues underperform

## Outputs (Required)

1. **Trained model file** (XGBoost pickle or joblib)
2. **Feature importance chart** (which features drive predictions)
3. **2025 backtest report** (accuracy by round, upset analysis)
4. **2026 sample bracket JSON** (ready for visualization)
5. **README.md** (how to run pipeline, how to interpret results)

## Technology Stack
- pandas (data loading/manipulation)
- sklearn (preprocessing, logistic regression baseline)
- xgboost (main model)
- matplotlib/seaborn (visualizations)
- json (bracket output format)

## Notes
- Don't use 2020 data (tournament cancelled)
- 2025 tournament was historically low-upset (seed predictions were ~95% accurate)
- Build modular: each step should be a separate function/script
- Use validation set (2025 tournament) to prevent overfitting to historical patterns
- Model should be ready to accept 2026 season data (~early March 2026) and generate predictions

---

IMPORTANT: Use --full-auto flag to auto-approve all file edits. This is a multi-file project.
