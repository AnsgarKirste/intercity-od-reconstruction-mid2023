"""
Prepare Feature Data - builds the city feature table and the OD pair table
from the raw MiD 2023 trip records.

Inputs (all restricted, read from MID_DIR; see paths.py):
    german_cities_100k_fix.xlsx       the 80 cities with code, coordinates
                                      and population (official statistics)
    MiD2023_Regional_Wege_no_intra.csv  the MiD trip records
Input from the repository:
    data/city_code_mapping.txt        municipality-code translation table

Outputs (written to MID_DIR, because od_pairs.csv carries the exact survey
record count per city pair and is not redistributed):
    od_pairs.csv, city_features.csv, city_feature_list.txt

city_features.csv is also shipped in data/: coordinates and population come
from the Excel file, whereas tourism, quali_nv, wohnlage and quali_opnv are
expansion-weighted (W_HOCH) means over the MiD trip records of each city.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA, MID_DIR, add_modules_to_path, require_mid
add_modules_to_path()

import pandas as pd
from math import radians, sin, cos, sqrt, atan2
import re
from collections import defaultdict

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate the great-circle distance between two points on Earth (in km)."""
    R = 6371  # Earth's radius in kilometers
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    return R * c

def normalize_kkz(kkz_value) -> str:
    """Normalize KKZ code to proper string format with leading zeros."""
    kkz_str = str(kkz_value).strip()
    if '.' in kkz_str:
        kkz_str = kkz_str.split('.')[0]
    # Simple heuristic: if length >= 7 it's likely VBGEM (8 digits), else KKZ (5 digits).
    if len(kkz_str) >= 7:
        return kkz_str.zfill(8)
    else:
        return kkz_str.zfill(5)

def load_city_data(city_file: Path) -> pd.DataFrame:
    """Load city data from Excel file."""
    df = pd.read_excel(city_file, dtype={'KKZ': str})
    # Ensure necessary columns exist; adjust if your Excel structure differs
    # Assuming columns: KKZ, City, Lat., Long., Population
    # Renaming for consistency
    if 'Lat.' in df.columns:
        df.rename(columns={'Lat.': 'lat', 'Long.': 'lon'}, inplace=True)
    if 'City' in df.columns:
        df.rename(columns={'City': 'city'}, inplace=True)
    if 'KKZ' in df.columns:
        df.rename(columns={'KKZ': 'kkz'}, inplace=True)
    if 'Population' in df.columns:
        df.rename(columns={'Population': 'population'}, inplace=True)

    df = df[['kkz', 'city', 'lat', 'lon', 'population']].copy()
    df['kkz'] = df['kkz'].apply(normalize_kkz)
    return df

def parse_city_code_mapping(mapping_file: Path) -> dict:
    """Parse city_code_mapping.txt to get Excel code -> MiD code mapping."""
    excel_to_mid = {}
    if not mapping_file.exists():
        print(f"Warning: {mapping_file} not found. Skipping mapping.")
        return {}

    with open(mapping_file, 'r', encoding='utf-8') as f:
        content = f.read()
    pattern = r'(\d+)\s*->\s*(\d+)'
    matches = re.findall(pattern, content)
    for excel_code, mid_code in matches:
        excel_to_mid[excel_code] = mid_code
    return excel_to_mid

# =============================================================================
# NEW FEATURE EXTRACTION LOGIC
# =============================================================================

def get_city_features(cities_df: pd.DataFrame, mapping_file: Path, mid_file: Path):
    """
    Load MiD data and extract:
      1. Tourismus values (set of unique values)
      2. Weighted Average of quali_nv (using W_HOCH)
      3. Weighted Average of wohnlage (using W_HOCH)
      4. Weighted Average of quali_opnv (using W_HOCH)
      5. OD pair counts

    Returns tuple: (city_features, od_counts)
    """
    print("\n[Feature Extraction] Loading MiD Data...")

    excel_to_mid = parse_city_code_mapping(mapping_file)

    # Build Code Map: Normalized_Code -> City_Name
    code_to_city = {}
    for _, row in cities_df.iterrows():
        code_to_city[row['kkz']] = row['city']

    for excel_code, mid_code in excel_to_mid.items():
        if excel_code in code_to_city:
            normalized_mid = normalize_kkz(mid_code)
            code_to_city[normalized_mid] = code_to_city[excel_code]

    cols = ['VBGEM_SO', 'KKZ_SO', 'tourismus_so', 'quali_nv_so', 'wohnlage_so', 'quali_opnv_so',
            'VBGEM_ZO', 'KKZ_ZO', 'tourismus_zo', 'quali_nv_zo', 'wohnlage_zo', 'quali_opnv_zo',
            'W_HOCH']

    df = pd.read_csv(mid_file, usecols=cols, dtype=str, sep=',', low_memory=False)

    # Normalize Codes
    print("Processing codes...")
    df['origin_code_vbgem'] = df['VBGEM_SO'].apply(normalize_kkz)
    df['origin_code_kkz']   = df['KKZ_SO'].apply(normalize_kkz)
    df['dest_code_vbgem']   = df['VBGEM_ZO'].apply(normalize_kkz)
    df['dest_code_kkz']     = df['KKZ_ZO'].apply(normalize_kkz)


    print("Counting OD occurrences and calculating weighted sums...")
    df['W_HOCH'] = pd.to_numeric(df['W_HOCH'], errors='coerce')

    # Now count and sum
    od_counts = {}
    od_weighted_sums = {}

    for _, row in df.iterrows():
        # Find origin city
        origin_city = code_to_city.get(row['origin_code_vbgem']) or code_to_city.get(row['origin_code_kkz'])
        # Find destination city
        dest_city = code_to_city.get(row['dest_code_vbgem']) or code_to_city.get(row['dest_code_kkz'])

        if origin_city and dest_city and pd.notna(row['W_HOCH']):
            pair_key = (origin_city, dest_city)
            od_counts[pair_key] = od_counts.get(pair_key, 0) + 1
            od_weighted_sums[pair_key] = od_weighted_sums.get(pair_key, 0.0) + row['W_HOCH']

    print(f"Found {len(od_counts)} unique OD pairs in MiD data")


    numeric_cols = ['tourismus_so', 'tourismus_zo',
                    'quali_nv_so', 'quali_nv_zo',
                    'wohnlage_so', 'wohnlage_zo',
                    'quali_opnv_so', 'quali_opnv_zo']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    numeric_cols = ['tourismus_so', 'tourismus_zo',
                    'quali_nv_so', 'quali_nv_zo',
                    'wohnlage_so', 'wohnlage_zo',
                    'quali_opnv_so', 'quali_opnv_zo',
                    'W_HOCH']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    city_features = defaultdict(lambda: {
        'tourismus': {'so': set(), 'zo': set()},
        'quali_nv': {'weighted_sum': 0.0, 'total_weight': 0.0, 'values': set()},
        'wohnlage': {'weighted_sum': 0.0, 'total_weight': 0.0, 'values': set()},
        'quali_opnv': {'weighted_sum': 0.0, 'total_weight': 0.0, 'values': set()}
    })

    df = df.dropna(subset=['W_HOCH'])

    def accumulate(direction, code_col, feature_map):
        mask = df[code_col].isin(code_to_city.keys())
        subset = df[mask]

        if subset.empty:
            return

        grouped = subset.groupby(code_col)

        for code, group in grouped:
            city_name = code_to_city[code]

            # --- Tourismus ---
            t_col = feature_map['tourismus']
            valid_t = group[t_col].dropna()
            valid_t = valid_t[valid_t != 95]
            city_features[city_name]['tourismus'][direction].update(valid_t.astype(int).tolist())

            # --- Weighted Features (Quali NV, Wohnlage, Quali OPNV) ---
            # Filtering out 95 and 701 for all weighted features
            invalid_values = [95, 701]

            weighted_feats = [
                ('quali_nv', feature_map['quali_nv']),
                ('wohnlage', feature_map['wohnlage']),
                ('quali_opnv', feature_map['quali_opnv'])
            ]

            for feat_key, col_name in weighted_feats:
                valid_mask = (group[col_name].notna()) & (~group[col_name].isin(invalid_values))
                valid_group = group[valid_mask]

                if not valid_group.empty:
                    city_features[city_name][feat_key]['values'].update(valid_group[col_name].astype(int).tolist())

                    weighted_sum = (valid_group[col_name] * valid_group['W_HOCH']).sum()
                    weight_sum = valid_group['W_HOCH'].sum()

                    city_features[city_name][feat_key]['weighted_sum'] += weighted_sum
                    city_features[city_name][feat_key]['total_weight'] += weight_sum

    print("Aggregating Origin features...")
    accumulate('so', 'origin_code_vbgem', {
        'tourismus': 'tourismus_so',
        'quali_nv': 'quali_nv_so',
        'wohnlage': 'wohnlage_so',
        'quali_opnv': 'quali_opnv_so'
    })
    accumulate('so', 'origin_code_kkz', {
        'tourismus': 'tourismus_so',
        'quali_nv': 'quali_nv_so',
        'wohnlage': 'wohnlage_so',
        'quali_opnv': 'quali_opnv_so'
    })

    print("Aggregating Destination features...")
    accumulate('zo', 'dest_code_vbgem', {
        'tourismus': 'tourismus_zo',
        'quali_nv': 'quali_nv_zo',
        'wohnlage': 'wohnlage_zo',
        'quali_opnv': 'quali_opnv_zo'
    })
    accumulate('zo', 'dest_code_kkz', {
        'tourismus': 'tourismus_zo',
        'quali_nv': 'quali_nv_zo',
        'wohnlage': 'wohnlage_zo',
        'quali_opnv': 'quali_opnv_zo'
    })

    return city_features, od_counts, od_weighted_sums


def create_origin_destination_pairs(cities_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create all origin-destination pairs for cities.
    Excludes self-pairs (same origin and destination).

    Args:
        cities_df: DataFrame with city data

    Returns:
        DataFrame with origin and destination city pairs
    """
    origin_destination_pairs = []

    city_list = cities_df.to_dict('records')

    for origin_city_data in city_list:
        for destination_city_data in city_list:
            # Skip if origin and destination are the same city
            if origin_city_data['city'] != destination_city_data['city']:
                distance = haversine_distance(
                    origin_city_data['lat'], origin_city_data['lon'],
                    destination_city_data['lat'], destination_city_data['lon']
                )
                origin_destination_pairs.append({
                    'origin_city': origin_city_data['city'],
                    'destination_city': destination_city_data['city'],
                    'distance_km': round(distance, 2)  # Round to 2 decimal places
                })

    return pd.DataFrame(origin_destination_pairs)


def main():
    require_mid('german_cities_100k_fix.xlsx', 'MiD2023_Regional_Wege_no_intra.csv')
    city_file = MID_DIR / 'german_cities_100k_fix.xlsx'
    mapping_file = DATA / 'city_code_mapping.txt'
    mid_file = MID_DIR / 'MiD2023_Regional_Wege_no_intra.csv'

    print("=" * 60)
    print("PREPARE FEATURE DATA (Weighted & Extended)")
    print("=" * 60)

    cities = load_city_data(city_file)
    print(f"Loaded {len(cities)} cities.")

    features, od_counts, od_weighted_sums = get_city_features(cities, mapping_file, mid_file)

    # Check identity for simplification (Tourismus only)
    tourismus_identical = True
    for _, row in cities.iterrows():
        city = row['city']
        feats = features.get(city)
        if feats:
            if feats['tourismus']['so'] != feats['tourismus']['zo']:
                tourismus_identical = False
                break

    if tourismus_identical:
        print("NOTICE: Tourismus SO and ZO values match for all cities. Merging into single column.")

    output_file = MID_DIR / 'city_feature_list.txt'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 160 + "\n")

        header = f"{'CITY':<22} | {'CODE':<8} | {'POPULATION':<10}"

        if tourismus_identical:
            header += f" | {'TOURISM':<8}"
        else:
            header += f" | {'TOURISM_SO':<8} | {'TOURISM_ZO':<8}"

        header += f" | {'QUALI_NV':<10} | {'WOHNLAGE':<10} | {'QUALI_OPNV':<10}"

        f.write(header + "\n")
        f.write("=" * 160 + "\n")

        for _, row in cities.iterrows():
            city = row['city']
            code = row['kkz']
            feats = features.get(city)

            # --- Tourism ---
            if feats:
                t_so = str(sorted(list(feats['tourismus']['so'])))
                t_zo = str(sorted(list(feats['tourismus']['zo'])))
            else:
                t_so = "[]"
                t_zo = "[]"

            # --- Weighted Features Helper ---
            def get_weighted_val(key):
                if feats:
                    stats = feats[key]
                    # Check if consistent (only one unique value)
                    if len(stats['values']) == 1:
                        return str(list(stats['values'])[0])  # Return the single value
                    elif stats['total_weight'] > 0:
                        return f"{stats['weighted_sum'] / stats['total_weight']:.4f}"  # Return weighted average
                return "N/A"

            q_nv_str = get_weighted_val('quali_nv')
            wohn_str = get_weighted_val('wohnlage')
            q_opnv_str = get_weighted_val('quali_opnv')

            line = f"{city:<22} | {code:<8} | {row['population']:<10}"

            if tourismus_identical:
                line += f" | {t_so:<8}"
            else:
                line += f" | {t_so:<8} | {t_zo:<8}"

            line += f" | {q_nv_str:<10} | {wohn_str:<10} | {q_opnv_str:<10}"

            print(line.strip())
            f.write(line + "\n")

        f.write("=" * 160 + "\n")

    print("\nCreating origin-destination pairs...")
    od_pairs = create_origin_destination_pairs(cities)
    print(f"Created {len(od_pairs)} origin-destination pairs")

    # Count column to od_pairs using the counts we already calculated
    od_pairs['mid_count'] = od_pairs.apply(
        lambda row: od_counts.get((row['origin_city'], row['destination_city']), 0),
        axis=1
    )
    # Weighted sum column
    od_pairs['weighted_sum'] = od_pairs.apply(
        lambda row: od_weighted_sums.get((row['origin_city'], row['destination_city']), 0.0),
        axis=1
    )
    # Add average weight column (weighted_sum / mid_count, handle division by zero)
    od_pairs['average_weight'] = od_pairs.apply(
        lambda row: row['weighted_sum'] / row['mid_count'] if row['mid_count'] > 0 else 0.0,
        axis=1
    )

    with open(output_file, 'a', encoding='utf-8') as f:
        f.write("\n\n")
        f.write("=" * 160 + "\n")
        f.write("ORIGIN-DESTINATION PAIRS WITH MID COUNTS\n")
        f.write("=" * 160 + "\n")

        total_pairs = len(od_pairs)
        pairs_with_data = (od_pairs['mid_count'] > 0).sum()
        pairs_without_data = (od_pairs['mid_count'] == 0).sum()
        percentage_filled = (pairs_with_data / total_pairs) * 100

        f.write(f"\nSummary Statistics:\n")
        f.write(f"  Total OD pairs: {total_pairs}\n")
        f.write(f"  Pairs with MiD data (count > 0): {pairs_with_data} ({percentage_filled:.2f}%)\n")
        f.write(f"  Pairs with no MiD data (count = 0): {pairs_without_data} ({100-percentage_filled:.2f}%)\n")
        f.write(f"  Total trips counted: {od_pairs['mid_count'].sum()}\n\n")

        # THEN write the table header and data
        f.write(f"{'ORIGIN':<22} | {'DESTINATION':<22} | {'DISTANCE_KM':<12} | {'MID_COUNT':<10} | {'WEIGHTED_SUM':<12} | {'AVG_WEIGHT':<12}\n")
        f.write("-" * 160 + "\n")

        for _, row in od_pairs.iterrows():
            line = f"{row['origin_city']:<22} | {row['destination_city']:<22} | {row['distance_km']:<12.2f} | {row['mid_count']:<10} | {row['weighted_sum']:<12.2f} | {row['average_weight']:<12.4f}\n"
            f.write(line)

        f.write("=" * 160 + "\n")

    print(f"Appended {len(od_pairs)} OD pairs to output file")
    print()
    print("\nExporting data to CSV files...")
    csv_output_dir = MID_DIR

    # 1. Create city features DataFrame
    city_features_list = []
    for _, row in cities.iterrows():
        city_name = row['city']
        city_code = row['kkz']
        city_population = row['population']
        feats = features.get(city_name)

        if feats:
            # Tourism - use 'so' values (they're identical to 'zo')
            tourism_values = sorted(list(feats['tourismus']['so']))
            tourism_str = ','.join(map(str, tourism_values)) if tourism_values else ''

            # Weighted features - check if consistent or averaged
            def get_feature_value(key):
                stats = feats[key]
                if len(stats['values']) == 1:
                    return list(stats['values'])[0]  # Single consistent value
                elif stats['total_weight'] > 0:
                    return stats['weighted_sum'] / stats['total_weight']  # Weighted average
                return None

            quali_nv_val = get_feature_value('quali_nv')
            wohnlage_val = get_feature_value('wohnlage')
            quali_opnv_val = get_feature_value('quali_opnv')
        else:
            tourism_str = ''
            quali_nv_val = None
            wohnlage_val = None
            quali_opnv_val = None

        city_features_list.append({
            'kkz': city_code,
            'city': city_name,
            'lat': row['lat'],
            'lon': row['lon'],
            'population': city_population,
            'tourism': tourism_str,
            'quali_nv': quali_nv_val,
            'wohnlage': wohnlage_val,
            'quali_opnv': quali_opnv_val
        })

    city_features_df = pd.DataFrame(city_features_list)
    city_features_csv = csv_output_dir / 'city_features.csv'
    city_features_df.to_csv(city_features_csv, index=False)
    print(f"  Saved: {city_features_csv}")

    # 2. Save OD pairs DataFrame (already have it)
    od_pairs_csv = csv_output_dir / 'od_pairs.csv'
    od_pairs.to_csv(od_pairs_csv, index=False)
    print(f"  Saved: {od_pairs_csv}")

    print(f"\nSaved feature list to: {output_file}")

if __name__ == '__main__':
    main()
