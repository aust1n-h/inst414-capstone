

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('figures', exist_ok=True)



#loads main player stats 
df_players = pd.read_csv('data/all_seasons.csv')
print(f"✓ Loaded all_seasons.csv: {len(df_players):,} player-seasons")

#Loads All-Star data
df_allstars = pd.read_csv('data/final_data.csv')
print(f"✓ Loaded final_data.csv: {len(df_allstars):,} records")
print(f"  (Assuming these are All-Star selections)")




#creates full name in All-Star dataset
df_allstars['player_name'] = (df_allstars['first'] + ' ' + df_allstars['last']).str.strip()
df_allstars['season'] = df_allstars['year'].astype(str)

df_allstars['player_clean'] = df_allstars['player_name'].str.strip().str.lower()

print(f"  Sample All-Stars: {df_allstars['player_name'].head(5).tolist()}")
print(f"  Years covered: {df_allstars['year'].min()} to {df_allstars['year'].max()}")



#clean season format 
df_players['season_year'] = df_players['season'].str[:4].astype(int)

#clean player names
df_players['player_clean'] = df_players['player_name'].str.strip().str.lower()

print(f"✓ Processed {len(df_players):,} player-seasons")
print(f"  Seasons: {df_players['season'].min()} to {df_players['season'].max()}")
print(f"  Unique players: {df_players['player_clean'].nunique():,}")



#sorts by player and season
df_players = df_players.sort_values(['player_clean', 'season_year'])

#mark first season as rookie season
df_players['is_rookie_season'] = df_players.groupby('player_clean').cumcount() == 0

#filters to rookies only
df_rookies = df_players[df_players['is_rookie_season']].copy()
df_rookies['rookie_year'] = df_rookies['season_year']

print(f"✓ Identified {len(df_rookies):,} rookie seasons")
print(f"  Rookie years: {df_rookies['rookie_year'].min()} to {df_rookies['rookie_year'].max()}")



def became_allstar_within_5_years(row):
    """Checks if player became All-Star within 5 years of rookie season"""
    player = row['player_clean']
    rookie_year = row['rookie_year']
    
    player_allstar_years = df_allstars[
        df_allstars['player_clean'] == player
    ]['year'].values
    
    if len(player_allstar_years) > 0:
        years_to_allstar = player_allstar_years - rookie_year
        within_5_years = any((years_to_allstar >= 0) & (years_to_allstar <= 5))
        return 1 if within_5_years else 0
    return 0

df_rookies['became_allstar_5yr'] = df_rookies.apply(
    became_allstar_within_5_years, axis=1
)

#checkcs class balance
allstar_count = df_rookies['became_allstar_5yr'].sum()
non_allstar_count = len(df_rookies) - allstar_count
allstar_pct = allstar_count / len(df_rookies) * 100

print(f"\n✓ Target variable created!")
print(f"  All-Stars (within 5 years): {allstar_count} ({allstar_pct:.1f}%)")
print(f"  Non-All-Stars: {non_allstar_count} ({100-allstar_pct:.1f}%)")
print(f"  Class imbalance ratio: 1:{non_allstar_count/allstar_count:.1f}")

allstar_rookies = df_rookies[df_rookies['became_allstar_5yr'] == 1]['player_name'].head(10)
print(f"\n  Example All-Stars: {allstar_rookies.tolist()}")



#converts draft columns to numeric
df_rookies['draft_year_num'] = pd.to_numeric(df_rookies['draft_year'], errors='coerce')
df_rookies['draft_round_num'] = pd.to_numeric(df_rookies['draft_round'], errors='coerce')
df_rookies['draft_number_num'] = pd.to_numeric(df_rookies['draft_number'], errors='coerce')

#marks undrafted players
df_rookies['is_undrafted'] = df_rookies['draft_number'].isna() | (df_rookies['draft_number'] == 'Undrafted')
df_rookies.loc[df_rookies['is_undrafted'], 'draft_number_num'] = 61

#creates per-game stats
df_rookies['ppg'] = df_rookies['pts'] / df_rookies['gp']
df_rookies['rpg'] = df_rookies['reb'] / df_rookies['gp']
df_rookies['apg'] = df_rookies['ast'] / df_rookies['gp']

#draft position categories
df_rookies['top_5_pick'] = (df_rookies['draft_number_num'] <= 5).astype(int)
df_rookies['lottery_pick'] = (df_rookies['draft_number_num'] <= 14).astype(int)
df_rookies['first_round'] = (df_rookies['draft_number_num'] <= 30).astype(int)

#BMI
df_rookies['bmi'] = (df_rookies['player_weight'] / (df_rookies['player_height'] ** 2)) * 703

#features for modeling
features = [
    #draft info
    'draft_number_num', 'draft_round_num', 'is_undrafted',
    'top_5_pick', 'lottery_pick', 'first_round',
    
    #physical attributes
    'age', 'player_height', 'player_weight', 'bmi',
    
    #basic stats (totals)
    'gp', 'pts', 'reb', 'ast',
    
    #per-game stats
    'ppg', 'rpg', 'apg',
    
    #advanced stats
    'net_rating', 'oreb_pct', 'dreb_pct', 'usg_pct', 'ts_pct', 'ast_pct'
]

print(f"✓ Selected {len(features)} features:")
for i, feat in enumerate(features, 1):
    print(f"  {i:2d}. {feat}")



#checks missing values
missing = df_rookies[features].isnull().sum()
missing_pct = (missing / len(df_rookies) * 100).round(2)
missing_df = pd.DataFrame({'Missing': missing, 'Percent': missing_pct})
missing_df = missing_df[missing_df['Missing'] > 0].sort_values('Missing', ascending=False)

if len(missing_df) > 0:
    print("\nFeatures with missing values:")
    print(missing_df)
    
    for feature in missing_df.index:
        median_val = df_rookies[feature].median()
        df_rookies[feature].fillna(median_val, inplace=True)
        print(f"  ✓ Filled {feature} with median: {median_val:.2f}")
else:
    print("✓ No missing values in selected features!")


#keeps only rookies who played at least 20 games
min_games = 20
before = len(df_rookies)
df_rookies = df_rookies[df_rookies['gp'] >= min_games].copy()
after = len(df_rookies)

print(f"✓ Removed {before - after} rookies with <{min_games} games")
print(f"  Remaining: {after:,} rookies")

#Recalculates class balance
allstar_count = df_rookies['became_allstar_5yr'].sum()
print(f"  All-Stars: {allstar_count} ({allstar_count/len(df_rookies)*100:.1f}%)")



#prepare X and y
X = df_rookies[features]
y = df_rookies['became_allstar_5yr']

#checks if enough samples
print(f"Total samples: {len(X)}")
print(f"All-Stars: {y.sum()}")

if y.sum() < 10:
    print("\n⚠️  WARNING: Very few All-Stars in dataset!")
    print("    Consider adjusting filters or target definition")

#split: 60% train, 20% val, 20% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

print(f"\n✓ Dataset splits created:")
print(f"  Training: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
print(f"    All-Stars: {y_train.sum()} ({y_train.sum()/len(y_train)*100:.1f}%)")
print(f"  Validation: {len(X_val)} ({len(X_val)/len(X)*100:.1f}%)")
print(f"    All-Stars: {y_val.sum()} ({y_val.sum()/len(y_val)*100:.1f}%)")
print(f"  Test: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
print(f"    All-Stars: {y_test.sum()} ({y_test.sum()/len(y_test)*100:.1f}%)")



scaler = StandardScaler()
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train), 
    columns=features,
    index=X_train.index
)
X_val_scaled = pd.DataFrame(
    scaler.transform(X_val), 
    columns=features,
    index=X_val.index
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test), 
    columns=features,
    index=X_test.index
)




#saves splits
X_train_scaled.to_csv('data/X_train.csv', index=False)
X_val_scaled.to_csv('data/X_val.csv', index=False)
X_test_scaled.to_csv('data/X_test.csv', index=False)

y_train.to_frame('became_allstar_5yr').to_csv('data/y_train.csv', index=False)
y_val.to_frame('became_allstar_5yr').to_csv('data/y_val.csv', index=False)
y_test.to_frame('became_allstar_5yr').to_csv('data/y_test.csv', index=False)

#saves feature names
with open('data/feature_names.txt', 'w') as f:
    f.write('\n'.join(features))

#saves scaler
import joblib
joblib.dump(scaler, 'models/scaler.pkl')

#saves full processed rookie data for reference
df_rookies[features + ['player_name', 'season', 'became_allstar_5yr']].to_csv(
    'data/processed_rookies.csv', index=False
)




#Feature correlations with target
correlations = X_train.corrwith(y_train).sort_values(ascending=False)

print("\nTop 10 features correlated with All-Star status:")
for feat, corr in correlations.head(10).items():
    print(f"  {feat:20s}: {corr:+.3f}")

print("\nBottom 5 features (negative correlation):")
for feat, corr in correlations.tail(5).items():
    print(f"  {feat:20s}: {corr:+.3f}")

# visualizations
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

train_plot = X_train.copy()
train_plot['All-Star'] = y_train.values

top_features = correlations.head(4).index.tolist()

for idx, feature in enumerate(top_features):
    ax = axes[idx // 2, idx % 2]
    train_plot.boxplot(column=feature, by='All-Star', ax=ax)
    ax.set_title(f'{feature} by All-Star Status (Within 5 Years)', fontsize=12)
    ax.set_xlabel('Became All-Star (0=No, 1=Yes)', fontsize=10)
    ax.set_ylabel(feature, fontsize=10)
    plt.sca(ax)
    plt.xticks([1, 2], ['No', 'Yes'])

plt.suptitle('Top 4 Features Distribution by All-Star Status', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('figures/feature_distributions.png', dpi=300, bbox_inches='tight')

#summary

print(f"\nFinal Dataset Summary:")
print(f"  Total rookies: {len(df_rookies):,}")
print(f"  Features: {len(features)}")
print(f"  All-Stars: {y.sum()} ({y.sum()/len(y)*100:.1f}%)")
print(f"  Non-All-Stars: {len(y)-y.sum()} ({(len(y)-y.sum())/len(y)*100:.1f}%)")
print(f"  Class imbalance: 1:{(len(y)-y.sum())/y.sum():.1f}")

print(f"\nData Splits:")
print(f"  Train: {len(X_train)} samples")
print(f"  Validation: {len(X_val)} samples")
print(f"  Test: {len(X_test)} samples")
