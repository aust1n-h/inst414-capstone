

import pandas as pd
import os



#Checks current directory
print(f"\n📁 Current working directory: {os.getcwd()}")
print(f"\n📂 Files in current directory:")
for item in os.listdir('.'):
    print(f"   - {item}")

if os.path.exists('data'):
    print(f"\n📂 Files in data/ directory:")
    for item in os.listdir('data'):
        print(f"   - {item}")



try:
    df1 = pd.read_csv('data/all_seasons.csv')
    
    print(f"\n✓ Successfully loaded!")
    print(f"  Rows: {len(df1):,}")
    print(f"  Columns: {len(df1.columns)}")
    
    print(f"\n📋 ALL COLUMN NAMES:")
    for i, col in enumerate(df1.columns, 1):
        print(f"  {i:2d}. {col}")
    
    print(f"\n👀 First 5 rows:")
    print(df1.head(5))
    
    print(f"\n📊 Data types:")
    print(df1.dtypes)
    
    print(f"\n🔍 Key information:")
    
    # Checks for player names
    player_cols = [col for col in df1.columns if 'player' in col.lower() or 'name' in col.lower()]
    if player_cols:
        print(f"  ✓ Player column(s): {player_cols}")
        print(f"    Sample: {df1[player_cols[0]].head(3).tolist()}")
    
    # Checks for season/year
    season_cols = [col for col in df1.columns if 'season' in col.lower() or 'year' in col.lower()]
    if season_cols:
        print(f"  ✓ Season column(s): {season_cols}")
        print(f"    Range: {df1[season_cols[0]].min()} to {df1[season_cols[0]].max()}")
        print(f"    Unique values: {df1[season_cols[0]].nunique()}")
    
    # Checks for draft info
    draft_cols = [col for col in df1.columns if 'draft' in col.lower()]
    if draft_cols:
        print(f"  ✓ Draft column(s): {draft_cols}")
    
    # checks for stats
    print(f"\n📊 Looking for common stat columns:")
    common_stats = ['pts', 'ast', 'reb', 'trb', 'stl', 'blk', 'fg%', '3p%', 'ft%']
    found_stats = []
    for stat in common_stats:
        matching = [col for col in df1.columns if stat.lower() in col.lower()]
        if matching:
            found_stats.extend(matching)
    if found_stats:
        print(f"  ✓ Found: {found_stats}")
    
    print(f"\n Missing values:")
    missing = df1.isnull().sum()
    missing_pct = (missing / len(df1) * 100).round(1)
    missing_df = pd.DataFrame({
        'Column': missing.index,
        'Missing': missing.values,
        'Percent': missing_pct.values
    })
    missing_df = missing_df[missing_df['Missing'] > 0].sort_values('Missing', ascending=False)
    if len(missing_df) > 0:
        print(missing_df.head(15).to_string(index=False))
    else:
        print("  ✓ No missing values!")
    
    all_seasons_info = {
        'loaded': True,
        'rows': len(df1),
        'columns': df1.columns.tolist(),
        'player_cols': player_cols,
        'season_cols': season_cols
    }

except FileNotFoundError:
    print("\n❌ ERROR: Could not find 'data/all_seasons.csv'")
    all_seasons_info = {'loaded': False}
except Exception as e:
    print(f"\n❌ ERROR: {e}")
    all_seasons_info = {'loaded': False}



try:
    df2 = pd.read_csv('data/final_data.csv')
    
    print(f"\n✓ Successfully loaded!")
    print(f"  Rows: {len(df2):,}")
    print(f"  Columns: {len(df2.columns)}")
    
    print(f"\n📋 ALL COLUMN NAMES:")
    for i, col in enumerate(df2.columns, 1):
        print(f"  {i:2d}. {col}")
    
    print(f"\n👀 First 5 rows:")
    print(df2.head(5))
    
    print(f"\n📊 Data types:")
    print(df2.dtypes)
    
    print(f"\n🔍 Key information:")
    
    #Checks for player names
    player_cols = [col for col in df2.columns if 'player' in col.lower() or 'name' in col.lower()]
    if player_cols:
        print(f"  ✓ Player column(s): {player_cols}")
        print(f"    Sample: {df2[player_cols[0]].head(3).tolist()}")
    
    #Checks for season/year
    season_cols = [col for col in df2.columns if 'season' in col.lower() or 'year' in col.lower()]
    if season_cols:
        print(f"  ✓ Season column(s): {season_cols}")
        print(f"    Range: {df2[season_cols[0]].min()} to {df2[season_cols[0]].max()}")
        print(f"    Unique values: {df2[season_cols[0]].nunique()}")
    
    #Checks for All-Star indicator
    allstar_cols = [col for col in df2.columns if 'allstar' in col.lower() or 'all-star' in col.lower() or 'all_star' in col.lower()]
    if allstar_cols:
        print(f"  ✓ All-Star column(s): {allstar_cols}")
        print(f"    Values: {df2[allstar_cols[0]].unique()}")
    
    print(f"\n💾 Missing values:")
    missing = df2.isnull().sum()
    missing_pct = (missing / len(df2) * 100).round(1)
    missing_df = pd.DataFrame({
        'Column': missing.index,
        'Missing': missing.values,
        'Percent': missing_pct.values
    })
    missing_df = missing_df[missing_df['Missing'] > 0].sort_values('Missing', ascending=False)
    if len(missing_df) > 0:
        print(missing_df.head(15).to_string(index=False))
    else:
        print("  ✓ No missing values!")
    
    final_data_info = {
        'loaded': True,
        'rows': len(df2),
        'columns': df2.columns.tolist()
    }

except FileNotFoundError:
    print("\n❌ ERROR: Could not find 'data/final_data.csv'")
    final_data_info = {'loaded': False}
except Exception as e:
    print(f"\n❌ ERROR: {e}")
    final_data_info = {'loaded': False}



if all_seasons_info.get('loaded') and final_data_info.get('loaded'):
    print(f"\n📊 all_seasons.csv: {all_seasons_info['rows']:,} rows")
    print(f"📊 final_data.csv: {final_data_info['rows']:,} rows")
    


