"""
Figure 1, FINAL version, both panels.

Base: visualize_network_connectivity.py with the Saarbruecken fix of
pkg11_fix_saarbruecken.py and the colour scheme of the submitted figure:
  unidirectional #1f77b4 | no data red | bidirectional green
  map fill #f0f0f0, edge #1a472a, city markers scaled by population
  red alpha 0.25, blue and green unchanged at 0.50
  Saarbruecken fix active -> 80 cities, 667 green / 315 blue / 2178 red

Only change vs. those files: the legend moves back INSIDE the map, upper right,
as a compact white box with a thin frame - i.e. the script's own
loc='upper right' in visualize_network_connectivity.visualize_network, which therefore needs
no override at all. Patched are only the font size and the title colour:
  serif retained, title "Connectivity Status" in #666666, entries black,
  font size calibrated so the legend box is about one third of the image width.

With the legend no longer below the map, the whitespace underneath disappears.
The figure aspect is fitted to the map's own aspect so the map fills the frame,
and both panels are rendered at the same figsize so they share one image height.

Output: results/figures/fig1a_connected_final.png, fig1b_missing_final.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import FIGURES, add_modules_to_path
add_modules_to_path()

import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import pkg11_fix_saarbruecken as p11

BLUE = '#1f77b4'
TITLE_GREY = '#666666'
RED_ALPHA = 0.25
TARGET_W = 1400
LEGEND_FRAC = 1 / 3

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
})

_orig_plot = p11._orig_plot
_orig_legend = matplotlib.axes.Axes.legend
_orig_subplots = plt.subplots

_state = {'figsize': (4.70, 6.20), 'font_scale': 1.0}
_count = {'red': 0, 'blue': 0, 'green': 0}


def patched_subplots(*args, **kwargs):
    kwargs['figsize'] = _state['figsize']
    return _orig_subplots(*args, **kwargs)


def patched_plot(self, *args, **kwargs):
    c = kwargs.get('color')
    if c == 'orange':
        kwargs['color'] = BLUE            # unidirectional -> submitted blue
        _count['blue'] += 1
    elif c == 'red':
        kwargs['alpha'] = RED_ALPHA
        _count['red'] += 1
    elif c == 'green':
        _count['green'] += 1
    return _orig_plot(self, *args, **kwargs)


def patched_legend(self, *args, **kwargs):
    for h in kwargs.get('handles', []):
        if h.get_color() == 'orange':
            h.set_color(BLUE)
    s = _state['font_scale']
    kwargs['fontsize'] = kwargs.get('fontsize', 26) * s
    kwargs['title_fontsize'] = kwargs.get('title_fontsize', 30) * s
    # loc='upper right' comes from the script itself - left untouched
    leg = _orig_legend(self, *args, **kwargs)
    leg.get_frame().set_facecolor('white')
    leg.get_frame().set_edgecolor('#b0b0b0')
    leg.get_frame().set_linewidth(0.8)
    if leg.get_title() is not None:
        leg.get_title().set_color(TITLE_GREY)
    return leg


def calibrate_font_scale(target_px):
    """Legend width is set by the font size alone; one legend-only probe suffices."""
    from matplotlib.lines import Line2D
    probe = FIGURES / '_fontprobe.png'
    widths = {}
    for s in (0.40, 0.25):
        fig, ax = _orig_subplots(figsize=(12, 3))
        ax.set_axis_off()
        handles = [Line2D([0], [0], color=BLUE, lw=6, label='Unidirectional Data'),
                   Line2D([0], [0], color='red', lw=6, label='No Data')]
        leg = _orig_legend(ax, handles=handles, loc='center', fontsize=26 * s,
                           title='Connectivity Status', title_fontsize=30 * s)
        leg.get_title().set_color(TITLE_GREY)
        fig.savefig(probe, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        im = np.array(Image.open(probe).convert('RGB'))
        nz = np.where((im < 250).any(2).any(0))[0]
        widths[s] = int(nz.max() - nz.min() + 1)
    probe.unlink(missing_ok=True)
    (s1, w1), (s2, w2) = sorted(widths.items())
    scale = s1 + (target_px - w1) * (s2 - s1) / (w2 - w1)
    print(f"font calibration: {s1} -> {w1} px, {s2} -> {w2} px "
          f"=> scale {scale:.4f} for a {target_px} px legend "
          f"({LEGEND_FRAC:.0%} of {TARGET_W} px)")
    return scale


def render(vnc, germany, matrix, coords, names, pops, mode, out):
    _count.update(red=0, blue=0, green=0)
    vnc.visualize_network(germany, matrix, coords, names, pops, str(out),
                          mode=mode)
    a = np.array(Image.open(out).convert('RGB'))
    h, w, _ = a.shape
    nw = (a < 250).any(2)
    r = np.where(nw.any(1))[0]
    c = np.where(nw.any(0))[0]
    return w, h, (c.max() - c.min() + 1), (r.max() - r.min() + 1), dict(_count)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    vnc = p11.vnc
    print("=" * 76)
    print("FIGURE 1 - FINAL VERSION, BOTH PANELS")
    print("=" * 76)

    coords, names, pops = vnc.load_city_coordinates()
    matrix = vnc.load_od_matrix("input_files/sparse_OD_Matrix_80x80.csv")
    valid = list(set(matrix.index) | set(matrix.columns))
    n_res = sum(1 for c in valid
                if p11.patched_find(c, coords, names, pops)[0] is not None)
    print(f"codes in the OD matrix: {len(valid)} | resolved with the "
          f"Saarbruecken fix: {n_res}")
    if n_res != 80:
        sys.exit(f"expected 80 resolved cities, got {n_res}")

    germany = vnc.load_germany_map()
    if germany is None:
        sys.exit("basemap download failed")

    _state['font_scale'] = calibrate_font_scale(int(TARGET_W * LEGEND_FRAC))
    print(f"  -> legend fontsize {26 * _state['font_scale']:.2f} pt, "
          f"title {30 * _state['font_scale']:.2f} pt")

    vnc.find_city_coordinates = p11.patched_find
    matplotlib.axes.Axes.plot = patched_plot
    matplotlib.axes.Axes.legend = patched_legend
    plt.subplots = patched_subplots
    vnc.plt.subplots = patched_subplots
    try:
        # fit the figure aspect to the map aspect so the map fills the frame,
        # and the width to TARGET_W; calibrated on the missing panel and then
        # reused for both so the two panels share one image height
        probe = FIGURES / '_probe.png'
        print("\ncalibrating figsize (map must fill the frame):")
        for it in range(4):
            w, h, mw, mh, _ = render(vnc, germany, matrix, coords, names, pops,
                                     'missing_only', probe)
            slack_w, slack_h = w - mw, h - mh
            print(f"  probe {it + 1}: image {w}x{h} | map {mw}x{mh} | "
                  f"slack {slack_w}x{slack_h} px")
            if abs(w - TARGET_W) <= 6 and slack_w <= 4 and slack_h <= 4:
                break
            fw = _state['figsize'][0] * (TARGET_W / mw)
            _state['figsize'] = (fw, fw * (mh / mw))
        probe.unlink(missing_ok=True)
        print(f"figsize settled at {_state['figsize'][0]:.3f} x "
              f"{_state['figsize'][1]:.3f} in")

        print("\nfinal renders:")
        out_a = FIGURES / 'fig1a_connected_final.png'
        wa, ha, mwa, mha, ca = render(vnc, germany, matrix, coords, names, pops,
                                      'green_only', out_a)
        print(f"  (a) connected  {wa}x{ha} px | green {ca['green']} | {out_a.name}")

        out_b = FIGURES / 'fig1b_missing_final.png'
        wb, hb, mwb, mhb, cb = render(vnc, germany, matrix, coords, names, pops,
                                      'missing_only', out_b)
        print(f"  (b) missing    {wb}x{hb} px | blue {cb['blue']} "
              f"red {cb['red']} | {out_b.name}")

        # ---- crop both panels to one common content box --------------------
        # matplotlib leaves 5% data margins plus pad_inches=0.1 around the map.
        # Cropping to the content bounding box removes that dead border without
        # touching the rendering, so the map fills the frame. The SAME box is
        # used for both panels, so they stay pixel-aligned and share a height.
        boxes = []
        for p in (out_a, out_b):
            a = np.array(Image.open(p).convert('RGB'))
            nw = (a < 250).any(2)
            r = np.where(nw.any(1))[0]
            c = np.where(nw.any(0))[0]
            boxes.append((c.min(), r.min(), c.max() + 1, r.max() + 1))
        box = (min(b[0] for b in boxes), min(b[1] for b in boxes),
               max(b[2] for b in boxes), max(b[3] for b in boxes))
        print(f"\ncommon crop box {box} -> "
              f"{box[2] - box[0]}x{box[3] - box[1]} px")
        for p in (out_a, out_b):
            im = Image.open(p)
            im.crop(box).save(p, dpi=(300, 300))
        wa, ha = Image.open(out_a).size
        wb, hb = Image.open(out_b).size

        print(f"\nsame image height across panels: {ha == hb} ({ha} vs {hb})")
        print(f"same image width  across panels: {wa == wb} ({wa} vs {wb})")
        print(f"final size: {wa}x{ha} px at 300 dpi (target width ~{TARGET_W})")
        total = ca['green'] + cb['blue'] + cb['red']
        print(f"edge totals: green {ca['green']} + blue {cb['blue']} + "
              f"red {cb['red']} = {total} (expected 3160) "
              f"{'OK' if total == 3160 else 'MISMATCH'}")
    finally:
        matplotlib.axes.Axes.plot = _orig_plot
        matplotlib.axes.Axes.legend = _orig_legend
        plt.subplots = _orig_subplots
        vnc.plt.subplots = _orig_subplots
        vnc.find_city_coordinates = p11._orig_find


if __name__ == '__main__':
    main()
