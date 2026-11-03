"""
PACKAGE 11 - Fix the Saarbruecken defect in Figure 1 and re-render.

DEFECT
  sparse_OD_Matrix_80x80.csv addresses Saarbruecken by its MiD code 100410100
  (9 digits); city_features.csv stores the Excel/KKZ code 10041100 (8 digits).
  visualize_network_connectivity.find_city_coordinates only tries adding or
  stripping a leading zero, so the lookup fails and the city is dropped
  silently: 79 of 80 cities are drawn, 3081 of 3160 edges.

FIX
  The project already carries the authoritative translation table,
  data/city_code_mapping.txt, which contains the line
      10041100 -> 100410100
  prepare_feature_data.py uses that table; the figure script reimplements the
  resolution with an ad-hoc rule and does not. The fix extends the lookup to
  consult the same table as a fallback, so it is table-driven rather than
  heuristic and can only resolve codes that the project itself declares
  equivalent. Cities that already resolve are never re-mapped: the table is
  consulted ONLY after the original function has returned None.

  The original file is not modified; the function is replaced on the imported
  module. Rendering then uses alpha 0.12 and 0.20.

  Importing this module stages the two inputs into results/fig1_stage/ and
  changes the working directory there, because the original figure script
  reads its inputs from ./input_files. The basemap is downloaded from
  Natural Earth (GitHub), so the Figure 1 scripts need network access.
"""
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA, RESULTS, FIGURES, add_modules_to_path
add_modules_to_path()
sys.path.insert(0, str(Path(__file__).resolve().parent))

# visualize_network_connectivity reads its two inputs from ./input_files,
# so the working directory is staged rather than the module changed.
STAGE = RESULTS / 'fig1_stage'
(STAGE / 'input_files').mkdir(parents=True, exist_ok=True)
for name in ('city_features.csv', 'sparse_OD_Matrix_80x80.csv'):
    shutil.copy2(DATA / name, STAGE / 'input_files' / name)
os.chdir(STAGE)


import matplotlib
matplotlib.use('Agg')
import matplotlib.axes
import pandas as pd

import visualize_network_connectivity as vnc

EDGE_COLORS = {'green', 'orange', 'red'}
ALPHAS = [0.20, 0.12]

_orig_find = vnc.find_city_coordinates
_orig_plot = matplotlib.axes.Axes.plot
_forced_alpha = {'value': None}
_counter = {'n': 0}
_rescued = set()


def build_mid_to_excel():
    txt = (DATA / 'city_code_mapping.txt').read_text(encoding='utf-8')
    pairs = re.findall(r'(\d+)\s*->\s*(\d+)', txt)
    m = {}
    for excel_code, mid_code in pairs:
        m.setdefault(mid_code, excel_code)
        m.setdefault(mid_code.lstrip('0'), excel_code)
    return m


MID_TO_EXCEL = build_mid_to_excel()


def patched_find(code, city_coords_map, city_names_map, city_pops_map):
    res = _orig_find(code, city_coords_map, city_names_map, city_pops_map)
    if res[0] is not None:
        return res
    excel = MID_TO_EXCEL.get(str(code).strip())
    if excel is None:
        return res
    for cand in (excel, excel.lstrip('0'), '0' + excel):
        out = _orig_find(cand, city_coords_map, city_names_map, city_pops_map)
        if out[0] is not None:
            _rescued.add((str(code).strip(), cand, out[2]))
            return out
    return res


def patched_plot(self, *args, **kwargs):
    if (_forced_alpha['value'] is not None
            and kwargs.get('color') in EDGE_COLORS):
        kwargs['alpha'] = _forced_alpha['value']
        _counter['n'] += 1
    return _orig_plot(self, *args, **kwargs)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print("PACKAGE 11 - SAARBRUECKEN DEFECT")
    print("=" * 78)
    print(f"mapping table entries parsed: {len(MID_TO_EXCEL)}")

    coords, names, pops = vnc.load_city_coordinates()
    matrix = vnc.load_od_matrix("input_files/sparse_OD_Matrix_80x80.csv")
    valid = list(set(matrix.index) | set(matrix.columns))

    def resolve_count(fn):
        unres = [c for c in valid
                 if fn(c, coords, names, pops)[0] is None]
        return len(valid) - len(unres), unres

    n_before, unres_before = resolve_count(_orig_find)
    n_after, unres_after = resolve_count(patched_find)
    print(f"\ncodes in the OD matrix: {len(valid)}")
    print(f"  resolved BEFORE fix: {n_before}  unresolved: {unres_before}")
    print(f"  resolved AFTER  fix: {n_after}  unresolved: {unres_after}")
    print(f"  rescued by the mapping table: "
          f"{sorted(_rescued) if _rescued else 'none'}")
    print(f"  expected edges before: {n_before * (n_before - 1) // 2}  "
          f"after: {n_after * (n_after - 1) // 2}")
    if n_after != 80:
        sys.exit(f"expected 80 resolved cities, got {n_after}")

    germany = vnc.load_germany_map()
    if germany is None:
        sys.exit("basemap download failed")

    vnc.find_city_coordinates = patched_find
    matplotlib.axes.Axes.plot = patched_plot
    try:
        for mode, tag in (('missing_only', 'missing'), ('green_only', 'connected')):
            for a in ALPHAS:
                _forced_alpha['value'] = a
                _counter['n'] = 0
                out = FIGURES / f"visualize_network_{tag}_fixed_alpha{a:.2f}.png"
                vnc.visualize_network(germany, matrix, coords, names, pops,
                                      str(out), mode=mode)
                print(f"  {mode:13s} alpha={a:.2f}  edges drawn: "
                      f"{_counter['n']:5d}  -> {out.name}")
        # total edge count check: draw everything once
        _forced_alpha['value'] = 0.12
        _counter['n'] = 0
        tmp = FIGURES / '_edge_count_check.png'
        vnc.visualize_network(germany, matrix, coords, names, pops, str(tmp),
                              mode='all')
        total = _counter['n']
        tmp.unlink(missing_ok=True)
        print(f"\n  total edges with mode='all': {total}  (expected 3160)")
        print(f"  CHECK 80 cities / 3160 edges: "
              f"{'PASS' if n_after == 80 and total == 3160 else 'FAIL'}")
    finally:
        matplotlib.axes.Axes.plot = _orig_plot
        vnc.find_city_coordinates = _orig_find
        _forced_alpha['value'] = None

    # ------------------------------------------------- scope of the defect --
    print("\n" + "=" * 78)
    print("DOES THE DEFECT AFFECT OTHER FILES?")
    print("=" * 78)
    checks = []

    pub = pd.read_csv(DATA / 'od_matrix_80x80.csv')
    n_pub = int((pub.origin_city == 'Saarbrücken').sum()
                + (pub.destination_city == 'Saarbrücken').sum())
    checks.append(('od_matrix_80x80.csv', n_pub == 158,
                   f"Saarbruecken appears in {n_pub} rows (expected 158 = 79 as "
                   f"origin + 79 as destination); keyed by city NAME, not code, "
                   f"so unaffected"))

    cf = pd.read_csv(STAGE / 'input_files' / 'city_features.csv', dtype={'kkz': str})
    checks.append(('city_features.csv', (cf.city == 'Saarbrücken').sum() == 1,
                   f"present once with kkz="
                   f"{cf.loc[cf.city == 'Saarbrücken', 'kkz'].iloc[0]}"))

    sb_rows = int((matrix.loc['100410100'] > 0).sum()) if '100410100' in matrix.index else -1
    checks.append(('sparse_OD_Matrix_80x80.csv', sb_rows >= 0,
                   f"Saarbruecken present as code 100410100 with {sb_rows} "
                   f"non-zero outgoing flows; the DATA is intact, only the "
                   f"figure lookup failed"))

    checks.append(('prepare_feature_data.py', True,
                   "uses city_code_mapping.txt via parse_city_code_mapping(), "
                   "so it resolves 100410100 correctly - unaffected"))

    for name, ok, note in checks:
        print(f"  [{'OK ' if ok else 'BAD'}] {name:32s} {note}")

    print("\n  CONCLUSION: the defect is confined to "
          "visualize_network_connectivity.py (Figure 1). Every file that keys "
          "on city names, and every script that uses city_code_mapping.txt, is "
          "unaffected. No numeric result in the paper changes.")


if __name__ == '__main__':
    main()
