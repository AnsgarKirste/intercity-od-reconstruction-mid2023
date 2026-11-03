import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from shapely.geometry import Point
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

def find_city_coordinates(code, city_coords_map, city_names_map, city_pops_map):
    """
    Tries to find the city coordinates using various code manipulations.
    Returns (lat, lon, name, pop) or (None, None, None, None).
    """
    code_str = str(code).strip()

    # 1. Exact Match
    if code_str in city_coords_map:
        return *city_coords_map[code_str], city_names_map[code_str], city_pops_map[code_str]

    # 2. Try with leading zero (if not present)
    if not code_str.startswith('0'):
        code_zero = '0' + code_str
        if code_zero in city_coords_map:
             return *city_coords_map[code_zero], city_names_map[code_zero], city_pops_map[code_zero]

    # 3. Try removing leading zero (if present)
    if code_str.startswith('0'):
        code_stripped = code_str.lstrip('0')
        if code_stripped in city_coords_map:
            return *city_coords_map[code_stripped], city_names_map[code_stripped], city_pops_map[code_stripped]

    # 4. FUZZY MATCH: Remove "extra" zero at index 5 (common data artifact)
    if len(code_str) == 8 and code_str[5] == '0':
        code_fixed = code_str[:5] + code_str[6:]
        if code_fixed in city_coords_map:
            return *city_coords_map[code_fixed], city_names_map[code_fixed], city_pops_map[code_fixed]

    return None, None, None, None

def load_city_coordinates():
    """
    Loads city features and creates a mapping from city code (string) to data.
    """
    features_path = "input_files/city_features.csv"
    try:
        df = pd.read_csv(features_path, dtype={'kkz': str})

        city_coords = {}
        city_names = {}
        city_pops = {}

        for _, row in df.iterrows():
            code = row['kkz'].strip()
            lat = float(row['lat'])
            lon = float(row['lon'])
            name = row['city']
            try:
                pop = int(row['population'])
            except (TypeError, ValueError):
                pop = 10000  # default

            city_coords[code] = (lat, lon)
            city_names[code] = name
            city_pops[code] = pop

            if code.startswith('0'):
                stripped_code = code.lstrip('0')
                if stripped_code not in city_coords:
                    city_coords[stripped_code] = (lat, lon)
                    city_names[stripped_code] = name
                    city_pops[stripped_code] = pop

        return city_coords, city_names, city_pops
    except Exception as e:
        print(f"Error loading city features: {e}")
        return {}, {}, {}

def load_germany_map():
    """
    Loads and reprojects the Germany map.
    """
    url = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson"
    try:
        loaded_data = gpd.read_file(url)
        germany_gdf = loaded_data[loaded_data['NAME'] == 'Germany']

        if germany_gdf.empty:
            print("Could not find Germany in map data.")
            return None

        # Reproject to UTM Zone 32N (metric)
        if germany_gdf.crs is None:
             germany_gdf.set_crs(epsg=4326, inplace=True)
        germany_gdf = germany_gdf.to_crs("EPSG:25832")
        return germany_gdf
    except Exception as e:
        print(f"Error loading map: {e}")
        return None

def load_od_matrix(filepath):
    """
    Loads the OD matrix.
    Assumes first column is 'Origin_Matched' or similar ID.
    """
    try:
        # Read with index_col=0 to treat the first column as row labels
        df = pd.read_csv(filepath, index_col=0, dtype=str)

        # Check if the index name implies it's the ID column
        # In the file view, it was 'Origin_Matched'

        # We need to ensure indices and columns are strings for matching
        df.index = df.index.astype(str)
        df.columns = df.columns.astype(str)

        df = df.apply(pd.to_numeric, errors='coerce').fillna(0.0)

        return df
    except Exception as e:
        print(f"Error loading OD matrix: {e}")
        return None

def visualize_network(germany_gdf, matrix_df, city_coords, city_names, city_pops, output_path, mode='green_only'):
    """
    Visualizes the network.
    mode: 'green_only' or 'missing_only' (shows orange/red)
    """
    fig, ax = plt.subplots(figsize=(15, 20))

    # 1. Plot Map
    germany_gdf.plot(
        ax=ax,
        color='#f0f0f0',
        edgecolor='#1a472a',
        linewidth=0.9,
        zorder=1
    )

    # 2. Process Cities and Edges
    # Use the matrix index/columns as the list of relevant cities
    # Ensure we use a unique set of cities from both rows and columns
    valid_cities = list(set(matrix_df.index) | set(matrix_df.columns))

    # Resolve coordinates for all involved cities first
    resolved_cities = {} # code -> (point_geom, pop)

    for code in valid_cities:
        lat, lon, name, pop = find_city_coordinates(code, city_coords, city_names, city_pops)
        if lat is not None:
             resolved_cities[code] = {'lat': lat, 'lon': lon, 'pop': pop, 'name': name}

    # Create Points GeoDataFrame to reproject all at once
    if not resolved_cities:
        print("No cities resolved!")
        return

    city_codes_list = list(resolved_cities.keys())
    points_geom = [Point(resolved_cities[c]['lon'], resolved_cities[c]['lat']) for c in city_codes_list]

    points_gdf = gpd.GeoDataFrame(
        {'code': city_codes_list},
        geometry=points_geom,
        crs="EPSG:4326"
    ).to_crs(germany_gdf.crs)

    # Update resolved_cities with reprojected geometries
    for idx, row in points_gdf.iterrows():
        code = row['code']
        resolved_cities[code]['geometry'] = row.geometry

    # 3. Draw Edges

    available_codes = list(resolved_cities.keys())

    for i in range(len(available_codes)):
        u = available_codes[i]
        for j in range(i + 1, len(available_codes)):
            v = available_codes[j]

            has_u_v = False
            has_v_u = False

            if u in matrix_df.index and v in matrix_df.columns:
                if matrix_df.loc[u, v] > 0:
                    has_u_v = True

            if v in matrix_df.index and u in matrix_df.columns:
                if matrix_df.loc[v, u] > 0:
                    has_v_u = True

            # Determine color
            should_plot = True
            if has_u_v and has_v_u:
                color = 'green'
                zorder = 4
                if mode == 'missing_only':
                    should_plot = False
            elif has_u_v or has_v_u:
                color = 'orange'
                zorder = 3
                if mode == 'green_only':
                    should_plot = False
            else:
                color = 'red'
                zorder = 2
                if mode == 'green_only':
                    should_plot = False

            # Uniform styling
            alpha = 0.5
            linewidth = 0.8

            if should_plot:
                p1 = resolved_cities[u]['geometry']
                p2 = resolved_cities[v]['geometry']
                ax.plot([p1.x, p2.x], [p1.y, p2.y], color=color, alpha=alpha, linewidth=linewidth, zorder=zorder)

    # 3.b Add Legend
    from matplotlib.lines import Line2D

    if mode == 'green_only':
        legend_elements = [
            Line2D([0], [0], color='green', lw=6, label='Bidirectional Data')
        ]
    else:
         legend_elements = [
            Line2D([0], [0], color='orange', lw=6, label='Unidirectional Data'),
            Line2D([0], [0], color='red', lw=6, label='No Data')
        ]

    ax.legend(handles=legend_elements, loc='upper right', fontsize=26, title="Connectivity Status", title_fontsize=30)

    # 4. Draw Cities
    pops = [resolved_cities[c]['pop'] for c in city_codes_list]
    if pops:
        pops_arr = np.array(pops)
        log_pops = np.log10(pops_arr)
        min_log = log_pops.min()
        max_log = log_pops.max()

        if max_log > min_log:
             norm_log_pops = (log_pops - min_log) / (max_log - min_log)
             sizes = 30 + norm_log_pops * (250 - 30)
        else:
             sizes = [30] * len(pops)
    else:
        sizes = 15

    points_gdf.plot(
        ax=ax,
        color='black',
        markersize=sizes,
        edgecolor='none',
        zorder=5, # Top
        label='Cities'
    )

    # 5. Finalize
    ax.set_axis_off()
    plt.tight_layout()

    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Visualization saved to {output_path}")
    plt.close(fig)

if __name__ == "__main__":
    germany_gdf = load_germany_map()
    if germany_gdf is None:
        exit(1)

    city_coords, city_names, city_pops = load_city_coordinates()

    matrix_path = "input_files/sparse_OD_Matrix_80x80.csv"
    matrix_df = load_od_matrix(matrix_path)

    if matrix_df is None:
        exit(1)

    # Output 1: Connected (Green only)
    output_path_green = "visualize_network_connected.png"
    print("Generating connected network visualization...")
    visualize_network(germany_gdf, matrix_df, city_coords, city_names, city_pops, output_path_green, mode='green_only')

    # Output 2: Missing (Red/Orange only)
    output_path_missing = "visualize_network_missing.png"
    print("Generating missing data network visualization...")
    visualize_network(germany_gdf, matrix_df, city_coords, city_names, city_pops, output_path_missing, mode='missing_only')
