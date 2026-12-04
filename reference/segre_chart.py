#!/usr/bin/env python3
"""
segre_chart.py  –  interactive Segrè chart (chart of nuclides) from NUBASE2020

A Dash page (http://127.0.0.1:8054/) showing every nuclide in
core/nubase_4.mas20 as a square at (N, Z).  Started from the home page
(Reference section), which opens it in a new tab; it stops a few seconds
after its tab is closed, or with Stop on the home page.

  * Colour by: half-life (log scale; stable black, unknown grey), main decay
    mode, or identified ions (your own marks, with an editing panel).
  * State: ground states, or one isomer level (m, n, p, ...) – each square
    is then that isomer of the nuclide.
  * Hover a square: its NUBASE data, in the same label as a simulated line
    in Theia's Viewer (core.physics.build_hover_label) plus Z and N.
  * Experiment region: outline of the nuclides the simulation includes
    (Z/N window and the el1–el2 diagonal cut from the experiment's
    physics.json) and the reference ion (★).  Reloading the page reads
    physics.json again.
  * Magic numbers: lines around Z, N = 8, 20, 28, 50, 82, 126.
  * Identified ions: a box under the legend counts the identified ground
    states, isomers, new isomers and the half-lives / masses still to measure
    (per nuclide state; unsure ones in brackets).
  * Search: "198Ir", "Ir198", "Ir-198", "198Ir77+", "m186Hf" – zooms to it and
    marks it.  Zoomed in far enough, the squares are labelled A + symbol.
  * Print Region (A3 PDF): the experiment region on one A3 page (orientation
    picked for the biggest squares), every square labelled, with the current
    Colour By / State / overlays, legend and counts box or colour bar
    (reference/segre_print.py).

Usage
-----
    python reference/segre_chart.py      (normally started from the home page)
"""

import datetime
import glob
import logging
import os
import re
import uuid
import socket
import sys

import numpy as np
import pandas as pd

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import browser, icon, jsonfile, logcapture, logpanel, paths, physics, ports, segre_ids, tabwatch, trackpad

# output also to data/logs/ and the page's Log panel (core/logcapture.py)
if __name__ == "__main__":
    logcapture.start("segre")
from core.nubase_reader import get_base_dataframe
from core.physics import build_hover_label, half_life_seconds

import dash
from dash import dcc, html, Input, Output, State, ALL, Patch, ctx
import plotly.graph_objects as go

PORT = ports.port("segre")               # 8054 + this copy's offset
ACCENT, PALE, SIDE, LINE = "#f57d15", "#fff4ec", "#f9f9f9", "#dddddd"
MAGIC = [8, 20, 28, 50, 82, 126]
# overlay lines around the measured nuclides: (checklist value, table column, legend, colour, dash)
LIMIT_LINES = [("mass_limit", "mass_measured", "Measured masses", "#000000", "solid"),
               ("hl_limit", "hl_measured", "Measured half-lives", "#000000", "6px,4px")]
# Overlay lines are drawn over a wider "casing" line of the opposite lightness,
# so they stand out on every square colour (the red / blue / yellow decay
# modes, viridis, the black stable squares): the limit lines black on white,
# the experiment region orange on black.
LIMIT_CASING = "#ffffff"
REGION_CASING = "#000000"


def add_cased_line(fig, xs, ys, colour, casing, width=2.5, dash="solid", name=None):
    """A line with a solid casing underneath (casing width = line width + 3 px)."""
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                             line=dict(color=casing, width=width + 3)))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", name=name,
                             showlegend=name is not None,
                             line=dict(color=colour, width=width, dash=dash)))
LABEL_PX = 30               # squares get A + symbol labels when at least this many pixels high
ISOMER_LEVELS = [("m", "1st isomer (m)"), ("n", "2nd isomer (n)"), ("p", "p"), ("q", "q"),
                 ("r", "r"), ("x", "x")]


# ===========================================================================
# NUBASE table
# ===========================================================================

# decay-mode categories: (name, colour)
MODES = [("stable", "#000000"), ("β−", "#4a90d9"), ("β+ / EC", "#e05a5a"), ("α", "#f2d43a"),
         ("p", "#f5a04a"), ("n", "#9b59b6"), ("SF", "#3cab5a"), ("IT", "#9e9e9e"),
         ("other", "#7fd6d0"), ("unknown", "#e3e3e3")]
MODE_INDEX = {m: i for i, (m, _) in enumerate(MODES)}


def _mode_category(token):
    """NUBASE decay-mode token ('B-', 'B+p', '2EC', 'A', 'SF', '14C', ...) -> category."""
    t = token.strip()
    if t.startswith(("B-", "2B-")):
        return "β−"
    if t.startswith(("B+", "EC", "e+", "2B+", "2EC")):
        return "β+ / EC"
    if t == "A":
        return "α"
    if re.fullmatch(r"\d?p", t):
        return "p"
    if re.fullmatch(r"\d?n", t):
        return "n"
    if t == "SF":
        return "SF"
    if t == "IT":
        return "IT"
    return "other"


def main_decay_mode(br, t):
    """Category of the strongest decay branch ('IS=' abundances ignored);
    'stable' for T = stbl, 'unknown' if no branch is given."""
    if str(t).strip().startswith("stbl"):
        return "stable"
    best, best_v = None, -1.0
    for tok in str(br if isinstance(br, str) else "").split(";"):
        m = re.match(r"\s*([A-Za-z0-9+\-]+)\s*(?:[=~<>]+\s*([\d.]+))?", tok)
        if not m or m.group(1) == "IS":
            continue
        try:
            v = float(m.group(2)) if m.group(2) else 0.0
        except ValueError:
            v = 0.0
        if v > best_v:                      # ties: the first one listed
            best, best_v = m.group(1), v
    return _mode_category(best) if best else "unknown"


def load_table():
    """All NUBASE lines with Z, N, symbol, state ('g' or the isomer letter),
    half-life in s, main decay mode and the hover label."""
    d = get_base_dataframe()
    el = d["Element"].astype(str).str.strip()
    d.loc[el == "1n", "ZZZi"] = 0                       # free neutron (Z = 0)
    d = d[d["ZZZi"].notna() & d["AAA"].notna()].copy()
    d["Z"] = d["ZZZi"].astype(int)
    d["A"] = d["AAA"].astype(int)
    d["N"] = d["A"] - d["Z"]
    d["sym"] = el.loc[d.index].str.replace(r"^\d+", "", regex=True)
    d["state"] = d["Isomer_Flag"].fillna("g").astype(str).str.strip()
    # the suite's ion-name style: '198Ir', 'm186Hf'
    d["name"] = np.where(d["state"] == "g", "", d["state"]) + d["A"].astype(str) + d["sym"]
    d["hl_s"] = [half_life_seconds(t, u) for t, u in zip(d["T"], d["T_unit"])]
    d["mode"] = [main_decay_mode(b, t) for b, t in zip(d["BR"], d["T"])]
    # measured (not from systematics) mass excess; measured half-life = a plain
    # number (no '#' estimate, no '<' / '>' / '~' limit) or stable
    d["mass_measured"] = d["m.e."].notna() & ~d["m.e. sys?"].astype(bool)
    t_str = d["T"].astype(str).str.strip()
    d["hl_measured"] = (t_str.str.fullmatch(r"\d*\.?\d+(?:[Ee][+-]?\d+)?") & d["T_unit"].notna()) \
        | t_str.str.startswith("stbl")
    isomers = (d[~d["state"].isin(["g", "i", "j"])].groupby(["Z", "N"])["state"]
               .apply(lambda s: ", ".join(s)))
    hover = []
    for _, row in d.iterrows():
        lines = build_hover_label(row["name"], row).split("<br>")
        lines.insert(1, f"Z = {row['Z']}, N = {row['N']}")
        if row["state"] == "g" and (row["Z"], row["N"]) in isomers.index:
            lines.append("Isomers: " + isomers.loc[(row["Z"], row["N"])])
        hover.append("<br>".join(lines))
    d["hover"] = hover
    return d.reset_index(drop=True)


TABLE = load_table()
Z_MAX, N_MAX = int(TABLE["Z"].max()), int(TABLE["N"].max())
SYMBOLS = (TABLE[TABLE["state"] == "g"].drop_duplicates("Z").set_index("Z")["sym"].to_dict())
Z_OF = {s.lower(): z for z, s in SYMBOLS.items() if z > 0}   # 'n' = nitrogen here


def z_of(sym):
    """Element symbol -> Z: exact case first ('n' neutron, 'N' nitrogen), then any case."""
    for z, s in SYMBOLS.items():
        if s == sym:
            return z
    return Z_OF.get(sym.lower())


# ===========================================================================
# Colourings
# ===========================================================================
HL_MIN, HL_MAX = -9.0, 18.0          # log10(T½ / s) range of the colour scale
HL_TICKS = [(-6, "1 µs"), (-3, "1 ms"), (0, "1 s"), (np.log10(60), "1 min"),
            (np.log10(3600), "1 h"), (np.log10(86400), "1 d"), (np.log10(3.15576e7), "1 y"),
            (np.log10(3.15576e10), "1 ky"), (np.log10(3.15576e13), "1 My"),
            (np.log10(3.15576e16), "1 Gy")]
VIRIDIS = ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89",
           "#35b779", "#6ece58", "#b5de2b", "#fde725"]


def _stepped(colours):
    """Discrete colour scale: colour i covers z in [i - 0.5, i + 0.5]."""
    n, out = len(colours), []
    for i, c in enumerate(colours):
        out += [[i / n, c], [(i + 1) / n, c]]
    return out


def _continuous_with_ends(colours, low, high, frac=0.04):
    """Colour scale with a flat band at each end (for 'unknown' and 'stable')."""
    out = [[0.0, low], [frac, low]]
    for i, c in enumerate(colours):
        # rounded: a position a hair above 1 - frac (float error) makes plotly drop the scale
        out.append([round(frac + (1 - 2 * frac) * i / (len(colours) - 1), 6), c])
    return out + [[1 - frac, high], [1.0, high]]


def colouring(rows, by, id_cells=None):
    """z values, colour scale, zmin/zmax and colour-bar settings."""
    if by == "identified":
        order = {name: i for i, (name, _) in enumerate(ID_COLOURS)}
        # the square's colour comes from ground-state entries only: a nuclide with only
        # isomers identified stays grey and shows just its purple corner / star
        z = np.array([order[cell_status([e for e in (id_cells or {}).get((zz, nn), [])
                                         if e.get("isomer", "g") == "g"])]
                      for zz, nn in zip(rows["Z"], rows["N"])], dtype=float)
        n = len(ID_COLOURS)
        return z, _stepped([c for _, c in ID_COLOURS]), -0.5, n - 0.5, \
            dict(title="Identified", tickvals=list(range(n)), ticktext=[m for m, _ in ID_COLOURS])
    if by == "halflife":
        frac = 0.04
        span = (HL_MAX - HL_MIN) / (1 - 2 * frac)
        lo, hi = HL_MIN - frac * span, HL_MAX + frac * span
        hl = rows["hl_s"].to_numpy(dtype=float)
        z = np.full(len(rows), lo + frac * span / 2)                  # unknown
        known = np.isfinite(hl) & (hl > 0)
        z[known] = np.clip(np.log10(hl[known]), HL_MIN, HL_MAX)
        z[np.isinf(hl)] = hi - frac * span / 2                       # stable
        ticks = [(lo + frac * span / 2, "unknown")] + HL_TICKS + [(hi - frac * span / 2, "stable")]
        return z, _continuous_with_ends(VIRIDIS, "#d0d0d0", "#000000", frac), lo, hi, \
            dict(title="T½", tickvals=[t for t, _ in ticks], ticktext=[s for _, s in ticks])
    if by == "mode":
        z = rows["mode"].map(MODE_INDEX).to_numpy(dtype=float)
        n = len(MODES)
        return z, _stepped([c for _, c in MODES]), -0.5, n - 0.5, \
            dict(title="Main Decay", tickvals=list(range(n)), ticktext=[m for m, _ in MODES])
    raise ValueError(f"unknown colouring {by!r}")


# ===========================================================================
# Figure
# ===========================================================================

def state_rows(state):
    return TABLE[TABLE["state"] == state]


def region_info():
    """Experiment, its physics settings and the included (Z, N) cells."""
    exp = paths.experiment()
    s = physics.load_shared(exp)
    (z0, z1), (n0, n1) = s["z_lims"], s["n_lims"]
    (a1, zz1), (a2, zz2) = s["el1"], s["el2"]
    g = (zz2 - zz1) / ((a2 - zz2) - (a1 - zz1))
    c = zz2 - g * (a2 - zz2)
    cells = {(z, n) for z in range(z0, z1 + 1) for n in range(n0, n1 + 1) if z < g * n + c}
    # only cells that exist in NUBASE (as nuclear_reader's selection does)
    have = set(zip(TABLE.loc[TABLE["state"] == "g", "Z"], TABLE.loc[TABLE["state"] == "g", "N"]))
    cells &= have
    ref = re.match(r"(\d+)([A-Za-z]+)", s.get("ref_name", ""))
    ref_zn = None
    if ref and z_of(ref.group(2)) is not None:
        z = z_of(ref.group(2))
        ref_zn = (z, int(ref.group(1)) - z)
    return exp, s, cells, ref_zn


def outline(cells):
    """x, y (with None breaks) of the boundary of a set of (Z, N) cells."""
    xs, ys = [], []
    for z, n in cells:
        for dz, dn, seg in ((1, 0, ((n - .5, z + .5), (n + .5, z + .5))),
                            (-1, 0, ((n - .5, z - .5), (n + .5, z - .5))),
                            (0, 1, ((n + .5, z - .5), (n + .5, z + .5))),
                            (0, -1, ((n - .5, z - .5), (n - .5, z + .5)))):
            if (z + dz, n + dn) not in cells:
                xs += [seg[0][0], seg[1][0], None]
                ys += [seg[0][1], seg[1][1], None]
    return xs, ys


def magic_trace(rows):
    """Lines along both sides of each magic proton row and neutron column, as
    one line trace (None gaps).  Not layout shapes: Plotly redraws every shape
    on each zoom step, which made zooming lag."""
    xs, ys = [], []
    for m in MAGIC:
        nz = rows.loc[rows["Z"] == m, "N"]
        if len(nz):
            for y in (m - .5, m + .5):
                xs += [float(nz.min() - 3), float(nz.max() + 3), None]
                ys += [y, y, None]
        zn = rows.loc[rows["N"] == m, "Z"]
        if len(zn):
            for x in (m - .5, m + .5):
                xs += [x, x, None]
                ys += [float(zn.min() - 3), float(zn.max() + 3), None]
    return go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#555555", width=1),
                      name="magic numbers", hoverinfo="skip", showlegend=False)


def _hex(c):
    c = c.lstrip("#")
    return [int(c[i:i + 2], 16) for i in (0, 2, 4)]


def scale_colours(z, scale, zmin, zmax):
    """Hex colour of each z on a plotly-style colour scale [[pos, '#rrggbb'], ...]
    (a step where two entries share a position, as in _stepped)."""
    pos = np.array([p for p, _ in scale], dtype=float)
    rgb = np.array([_hex(c) for _, c in scale], dtype=float)
    t = np.clip((np.asarray(z, dtype=float) - zmin) / (zmax - zmin), 0, 1)
    t = np.round(t * 80) / 80      # 81 shades at most: fewer traces to draw, no visible steps
    out = []
    for v in t:
        j = int(np.searchsorted(pos, v, side="right"))
        j = min(max(j, 1), len(pos) - 1)
        p0, p1 = pos[j - 1], pos[j]
        f = 0.0 if p1 <= p0 else (v - p0) / (p1 - p0)
        r, g, b = rgb[j - 1] + f * (rgb[j] - rgb[j - 1])
        out.append(f"#{int(round(r)):02x}{int(round(g)):02x}{int(round(b)):02x}")
    return out


def _text_colour(hexc):
    r, g, b = _hex(hexc)
    return "#000000" if 0.299 * r + 0.587 * g + 0.114 * b > 150 else "#ffffff"


HALF = 0.47                  # half side of a square (cells are 1 wide: a thin white gap)
STABLE_CORNER = 0.38         # Identified ions: side of the corner triangles (stable / isomer identified)
ISOMER_CORNER_COLOUR = "#8e44ad"   # bottom-left corner: a NUBASE isomer of this nuclide is identified
NEW_STAR_COLOUR = "#ffd21f"        # bottom-left star: a new isomer (not in NUBASE) is logged, or a
                                   # NUBASE isomer is flagged as a first observation (predicted, not seen before)
LEGEND_FONT = 15                   # legend text size (px; was the 12 px page font)
LEGEND_MARK = 15                   # legend symbol size of the square marks (was 11)
LEGEND_SCALE = 1.5                 # legend symbols enlarged by the page (Plotly caps them at 16 px)
LEGEND_ITEMWIDTH = 60              # legend symbol column / line-sample length (px; was 40)
LEGEND_ROW_GAP = 8                 # extra px between legend rows (each row is its own legend group)
LEGEND_ROW_PX = 31                 # approximate legend row pitch (first guess for the counts box)
SUMMARY_GAP = 6                    # px between the legend and the counts box under it
SUMMARY_PAD = 6                    # counts box: padding inside its frame (borderpad, px)
PLOT_MARGIN_L = 55                 # left margin: room for the y tick labels and "Z (protons)"
LEGEND_EDGE = 8                    # legend / counts box: px from the figure's left edge
LEGEND_AXIS_GAP = 10               # px between the legend's right edge and the y-axis title room
LEGEND_MAX_DOMAIN = 0.6            # the plot keeps at least 40 % of the width for the legend room
PLOT_MARGIN_R = 10                 # right margin (px) without a colour bar ...
PLOT_MARGIN_R_CBAR = 120           # ... and with one (half-life / main-decay colourings)
STAR_R = 0.15                      # outer radius of that star, in squares
ALT_COLOUR = "#1f4e9e"             # "Alternatives:" text in the entry cards
ALT_LINE_COLOUR = "#000000"        # curved double arrow (and its label) between an identification and an alternative
SEARCHED_COLOUR = "#d62728"        # bottom-right corner: searched for but not identified
LABEL_INSET = 0.05                 # A + symbol label: distance from the square's top-left corner


SELECT_COLOUR = "#e0242c"     # red circle around the square selected for editing
SELECT_RADIUS = 0.72          # in squares: just outside the corners (half-diagonal 0.66)


def selection_trace(sel):
    """Red circle around the selected square (sel = [Z, N] or None).  Drawn
    in data units (the axes have equal scales), so it zooms with the chart."""
    xs, ys = [], []
    if sel:
        zz, nn = sel
        t = np.linspace(0, 2 * np.pi, 49)
        xs = (nn + SELECT_RADIUS * np.cos(t)).round(4).tolist()
        ys = (zz + SELECT_RADIUS * np.sin(t)).round(4).tolist()
    return go.Scatter(x=xs, y=ys, mode="lines", name="selection", hoverinfo="skip", showlegend=False,
                      line=dict(color=SELECT_COLOUR, width=3.5))


def build_figure(by, state, overlays, mark=None, view=None, uirev="0", sel=None):
    """The squares are SVG path shapes (one per colour), not a heatmap: a
    heatmap is a raster image that Plotly re-encodes after every zoom step,
    and the browser shows a blank frame while it decodes the new one (the
    flicker).  Paths are vectors, so a zoom just redraws them; as layout
    shapes they redraw about twice as fast as filled scatter traces.  On top:
    an invisible WebGL marker per nuclide for the hover label (the page sets
    hoverdistance to the square size after each zoom) and a dummy trace that
    carries the colour bar.

    Since 25 Nov the squares, their corner marks, the stars and the A + symbol
    and charge-state labels are not in the figure at all: they go to the page as
    data (layout.meta.cells) and the page draws them on a canvas under the plot
    on every frame (CANVAS_JS).  Even as shapes, ~3500 SVG squares redrawn on
    every drag / zoom step made the chart lag."""
    rows = state_rows(state)
    id_cells = entries_by_cell(all_entries()) if by == "identified" else None
    z, scale, zmin, zmax, cbar = colouring(rows, by, id_cells)
    cols = scale_colours(z, scale, zmin, zmax)
    n_arr, z_arr = rows["N"].to_numpy(), rows["Z"].to_numpy()
    hover = rows["hover"].to_numpy()
    srch = searched_cells() if by == "identified" else set()
    links, alt_back = alt_links([e for es in (id_cells or {}).values() for e in es]) if id_cells else ({}, {})
    if id_cells or srch:
        hover = np.array([h + "".join("<br>" + entry_hover_line(e) for e in (id_cells or {}).get((zz, nn), []))
                          + "".join("<br>" + t for t in alt_back.get((zz, nn), []))
                          + ("<br>✗ searched, not identified" if (zz, nn) in srch else "")
                          for h, zz, nn in zip(hover, z_arr, n_arr)], dtype=object)

    fig = go.Figure()
    # trace 0: outline of the square selected for editing (Identified ions);
    # kept first so the selection callback can patch data[0]
    fig.add_trace(selection_trace(sel))
    # the squares, their corner marks and the stars are drawn by the page on a
    # canvas under the plot (layout.meta.cells, see CANVAS_JS), not as Plotly shapes:
    # redrawing ~3500 SVG squares on every frame made dragging and zooming slow
    pal, ci = [], []
    pal_index = {}
    for c in cols:
        if c not in pal_index:
            pal_index[c] = len(pal)
            pal.append(c)
        ci.append(pal_index[c])
    tpal = ["#000000", "#ffffff"]
    canvas = {"half": HALF, "k": STABLE_CORNER, "starR": STAR_R, "inset": LABEL_INSET,
              "labelPx": LABEL_PX, "pal": pal, "tpal": tpal,
              "n": n_arr.astype(int).tolist(), "z": z_arr.astype(int).tolist(), "ci": ci,
              # A + symbol label and its colour (index into tpal) per square
              "lab": (rows["A"].astype(str) + rows["sym"]).tolist(),
              "lc": [tpal.index(_text_colour(c)) if _text_colour(c) in tpal else 0 for c in cols],
              "stable": [], "iso": [], "srch": [], "star": [],
              "q": {"n": [], "z": [], "t": [], "c": []}}
    if by == "identified":
        # stable nuclides: the top-right corner of the square filled in black
        st_rows = rows[np.isinf(rows["hl_s"].to_numpy(dtype=float))]
        canvas["stable"] = [v for n, zz in zip(st_rows["N"], st_rows["Z"]) for v in (int(n), int(zz))]
        if canvas["stable"]:
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="stable",
                                     marker=dict(symbol="triangle-ne", size=LEGEND_MARK, color="#000000"),
                                     hoverinfo="skip", showlegend=True))
        # a known NUBASE isomer identified (an entry with isomer m, n, ... not flagged as a first
        # observation): bottom-left corner purple.  A first observation shows only the star.
        iso_cells = [c for c, es in (id_cells or {}).items()
                     if any(e.get("isomer", "g") not in ("g", NEW_ISOMER) and not is_first_obs(e) for e in es)]
        canvas["iso"] = [v for zz, n in iso_cells for v in (int(n), int(zz))]
        if iso_cells:
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="isomer identified",
                                     marker=dict(symbol="triangle-sw", size=LEGEND_MARK, color=ISOMER_CORNER_COLOUR),
                                     hoverinfo="skip", showlegend=True))
        # searched for but not identified: bottom-right corner red
        canvas["srch"] = [v for zz, n in sorted(srch) for v in (int(n), int(zz))]
        if srch:
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="searched, not identified",
                                     marker=dict(symbol="triangle-se", size=LEGEND_MARK, color=SEARCHED_COLOUR),
                                     hoverinfo="skip", showlegend=True))
        # an isomer not seen before (a new one not in NUBASE, or a NUBASE one flagged as a first
        # observation): yellow star in the bottom-left corner (in data units, so it zooms with the
        # square; drawn over the purple corner when a known isomer is identified as well)
        new_cells = [c for c, es in (id_cells or {}).items() if any(star_entry(e) for e in es)]
        canvas["star"] = [v for zz, n in new_cells for v in (int(n), int(zz))]
        if new_cells:
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="isomer not seen before",
                                     marker=dict(symbol="star", size=LEGEND_MARK + 3, color=NEW_STAR_COLOUR,
                                                 line=dict(color="#000000", width=0.8)),
                                     hoverinfo="skip", showlegend=True))
    # hover: one invisible square marker per nuclide, coloured like its square
    # (the hover label takes that colour, as the heatmap's did).  WebGL: 3500
    # SVG markers made every zoom step slow to redraw; WebGL ones cost nothing.
    fig.add_trace(go.Scattergl(
        x=n_arr, y=z_arr, mode="markers", name="hover",
        marker=dict(symbol="square", size=1, color=cols, opacity=0),
        hovertext=hover, hoverinfo="text", showlegend=False))
    # identified charge states ("72+ 73+", every entry of the nuclide: g / isomers, confident /
    # unsure, own / Theia list) at the bottom-right corner, two per line, extra lines growing
    # upwards; drawn by the page on the canvas like the A + symbol labels
    if by == "identified" and id_cells:
        q = canvas["q"]
        for zz, nn, c in zip(z_arr, n_arr, cols):
            es = id_cells.get((int(zz), int(nn)))
            if not es:
                continue
            qs = [f"{qq}+" for qq in sorted({int(e["charge"]) for e in es})]
            q["n"].append(int(nn))
            q["z"].append(int(zz))
            q["t"].append("\n".join(" ".join(qs[i:i + 2]) for i in range(0, len(qs), 2)))
            q["c"].append(_text_colour(c))
    # colour key: Identified ions -> square entries in the legend (first, above the corner marks);
    # the other colourings keep their colour bar
    if by == "identified":
        for i, (name, colour) in enumerate(ID_COLOURS):
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name, hoverinfo="skip",
                                     showlegend=True, legendrank=100 + i,
                                     marker=dict(symbol="square", size=LEGEND_MARK + 2, color=colour,
                                                 line=dict(color="#999999", width=1))))
    else:
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers", name="colourbar", hoverinfo="skip", showlegend=False,
            marker=dict(color=[zmin], colorscale=scale, cmin=zmin, cmax=zmax, showscale=True,
                        colorbar=dict(thickness=14, len=0.9, x=1, xanchor="left", xpad=8, **cbar))))

    shapes = []
    region_text = ""
    if "region" in overlays:
        try:
            exp, s, cells, ref_zn = region_info()
        except Exception as exc:                   # no experiment / unreadable physics.json
            exp, s, cells, ref_zn = None, None, set(), None
            region_text = f"⚠ experiment region not shown: {exc}"
    if "region" in overlays and s is not None:
        xs, ys = outline(cells)
        add_cased_line(fig, xs, ys, ACCENT, REGION_CASING, width=3, name="Experiment region")
        if ref_zn:
            fig.add_trace(go.Scatter(x=[ref_zn[1]], y=[ref_zn[0]], mode="markers",
                                     marker=dict(symbol="star", size=13, color=ACCENT,
                                                 line=dict(color="#000", width=1)),
                                     hoverinfo="skip", showlegend=False))
        region_text = (f"{exp}: Z {s['z_lims'][0]}–{s['z_lims'][1]}, N {s['n_lims'][0]}–{s['n_lims'][1]}, "
                       f"below el1 {s['el1'][0]},{s['el1'][1]} – el2 {s['el2'][0]},{s['el2'][1]} "
                       f"(A,Z) · ★ {s['ref_name']} · {len(cells)} nuclides")
    # limits of measured masses / half-lives: exact outline of the measured
    # nuclides of the states shown (gaps inside get their own boxes)
    for key, col, label, colour, dash in LIMIT_LINES:
        if key not in overlays:
            continue
        sel = rows[rows[col]]
        xs, ys = outline(set(zip(sel["Z"], sel["N"])))
        add_cased_line(fig, xs, ys, colour, LIMIT_CASING, width=2.5, dash=dash, name=label)
        extra = f"{label}: {len(sel)} of {len(rows)}"
        region_text = f"{region_text} · {extra}" if region_text else extra
    if "magic" in overlays:          # on top of the other lines, as the shapes were
        fig.add_trace(magic_trace(TABLE[TABLE["state"] == "g"]))
    if mark:
        zz, nn = mark
        shapes.append(dict(type="rect", x0=nn - .5, x1=nn + .5, y0=zz - .5, y1=zz + .5,
                           line=dict(color=ACCENT, width=4), layer="above"))

    # every legend row its own legend group, so tracegroupgap spaces the rows out
    # (room for the symbols the page enlarges by LEGEND_SCALE)
    for t in fig.data:
        if t.showlegend and not t.legendgroup:
            t.legendgroup = t.name
    xr, yr = (view or {}).get("x"), (view or {}).get("y")
    fig.update_layout(
        # see-through: the squares are on the page's canvas behind the plot (white page behind it)
        # fixed margins (autoexpand off): the legend sits outside the plot area, and Plotly's
        # auto-expanding margin then grew a little on every relayout (the plot shrank / drifted
        # while zooming); the colour bar gets its own right margin instead
        margin=dict(l=PLOT_MARGIN_L, r=PLOT_MARGIN_R if by == "identified" else PLOT_MARGIN_R_CBAR,
                    t=10, b=45, autoexpand=False), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        hovermode="closest", hoverdistance=1,
        # legend in the space left of the plot: the page sets xaxis.domain so the legend fits left of the y-axis title, and
        # legend.x = LEGEND_EDGE px from the figure's edge (a negative paper fraction, known only
        # in the browser; x here is a first guess).  Not xref="container": that makes Plotly
        # widen the left margin for the legend.
        legend=dict(x=-0.034, y=0.99, xanchor="left", yanchor="top", bgcolor="#ffffff",
                    bordercolor="#999999", borderwidth=1, font=dict(size=LEGEND_FONT),
                    itemwidth=LEGEND_ITEMWIDTH, tracegroupgap=LEGEND_ROW_GAP),
        shapes=shapes, dragmode="pan", uirevision=uirev,
        # altlinks: uncertain identification <-> its alternatives, drawn by the page on hover;
        # cells: the squares, marks and labels, drawn by the page on its canvas
        meta={"altlinks": links if by == "identified" else {}, "cells": canvas},
        xaxis=dict(title="N (neutrons)", range=xr or [-1, N_MAX + 1], showgrid=False,
                   zeroline=False, constrain="range", ticks="outside"),
        yaxis=dict(title="Z (protons)", range=yr or [-1, Z_MAX + 1], showgrid=False,
                   zeroline=False, scaleanchor="x", scaleratio=1, ticks="outside"),
        font=dict(family='-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif', size=12),
    )
    if by == "identified":
        # counts box just under the legend, styled like it.  Its height in px is only known in
        # the browser, so the page moves the box ("idsummary") to the legend's bottom edge after
        # each draw / resize; y here is an estimate (legend rows of LEGEND_ROW_PX) so it starts close.
        n_leg = sum(1 for t in fig.data if t.showlegend)
        items = id_summary_items([e for es in id_cells.values() for e in es])
        fig.update_layout(meta=dict(fig.layout.meta or {}, summary=items, summary_indent=SUMMARY_INDENT))
        fig.add_annotation(
            name="idsummary", text=id_summary_text(items),
            xref="paper", yref="paper", x=0, xshift=LEGEND_EDGE - PLOT_MARGIN_L,  # = legend's left edge
            y=0.99, xanchor="left", yanchor="top",
            yshift=-(n_leg * LEGEND_ROW_PX + 2 + SUMMARY_GAP), align="left", showarrow=False,
            valign="top",                         # the page stretches it to the plot's bottom
            bgcolor="#ffffff", bordercolor="#999999", borderwidth=1, borderpad=SUMMARY_PAD,
            font=dict(size=LEGEND_FONT))          # text colour as the legend's
    return fig, region_text


# ===========================================================================
# Search
# ===========================================================================

def find_nuclide(q):
    """'198Ir', 'Ir198', 'Ir-198', '198Ir77+', 'm186Hf', '186Hfm', 'Z82 N126'
    -> ((Z, N), text) or (None, message)."""
    s = re.sub(r"[\s\-]+", "", q or "")
    m = re.fullmatch(r"[Zz]=?(\d+),?[Nn]=?(\d+)", s)
    if m:
        z, n = int(m.group(1)), int(m.group(2))
    else:
        s = re.sub(r"\d+\+$", "", s)
        m = (re.fullmatch(r"[a-z]?(\d{1,3})([A-Za-z]{1,2})[a-z]?", s)
             or re.fullmatch(r"([A-Za-z]{1,2})(\d{1,3})[a-z]?", s))
        if not m:
            return None, f"✗ can't read '{q.strip()}'"
        a, sym = (m.group(1), m.group(2)) if m.group(1).isdigit() else (m.group(2), m.group(1))
        z = z_of(sym)
        if z is None:
            return None, f"✗ no element '{sym}'"
        n = int(a) - z
    hit = TABLE[(TABLE["Z"] == z) & (TABLE["N"] == n) & (TABLE["state"] == "g")]
    if hit.empty:
        return None, f"✗ Z = {z}, N = {n} is not in NUBASE2020"
    return (z, n), f"{hit.iloc[0]['name']}: Z = {z}, N = {n}"


# ===========================================================================
# Identified ions (Colour by -> Identified ions)
# ===========================================================================
# Your own marks, per experiment, in data/<exp>/outputs/identified/segre_identified.json:
#   {"format": "asphodel-segre-identified", "version": 1,
#    "entries": [{"id", "Z", "N", "A", "sym", "isomer": "g"/"m"/..., "charge",
#                 "harmonic", "status": "confident"/"unsure", "notes", "updated",
#                 "peaks": [...]  (sent from Theia; see core/segre_ids.py)}],
#    "confirmed_lists": ["confirmed_....csv", ...]}     <- Theia lists shown too
# Marks belong to the nuclide's ground-state square; the isomer is a field of
# the entry.  A square is green if any entry for it is confident, else orange.
IDS_FILE = "segre_identified.json"
ID_COLOURS = [("confident", "#2e9e4a"), ("unsure", "#f59a23"), ("not identified", "#ececec")]
_CONF_CACHE = {}                      # path -> (mtime, entries)


def ids_path():
    return segre_ids.ids_path()         # shared with the other tools (core/segre_ids.py)


_OWN_MTIME = [None]                     # file time after this page's last save (not a change from outside)


def _ids_mtime():
    try:
        return os.path.getmtime(ids_path())
    except OSError:
        return None


def load_ids():
    d = {"format": "asphodel-segre-identified", "version": 1, "entries": [], "confirmed_lists": [],
         "searched": [],          # [{"Z", "N", "updated"}]: searched for, not identified
         "list_addons": {}}       # {Theia-list entry id: {"alts", "notes", "first_obs", "updated"}}
    # missing -> empty; damaged -> set aside, backup restored if there is one
    # (core/jsonfile.py)
    saved = jsonfile.read(ids_path(), {})
    if isinstance(saved, dict):
        d["entries"] = [e for e in saved.get("entries", []) if isinstance(e, dict)]
        d["confirmed_lists"] = [str(x) for x in saved.get("confirmed_lists", [])]
        d["searched"] = [x for x in saved.get("searched", []) if isinstance(x, dict) and "Z" in x and "N" in x]
        d["list_addons"] = {k: v for k, v in (saved.get("list_addons") or {}).items()
                            if isinstance(v, dict)}
    return d


def save_ids(d):
    # atomic, previous version kept as .bak (core/jsonfile.py); raises on failure
    jsonfile.write(ids_path(), d, indent=1, ensure_ascii=False)
    _OWN_MTIME[0] = _ids_mtime()


def parse_int_list(text, lo, hi):
    """'72', '70, 71 72', '70-72', '212, 214-215' -> (sorted unique ints, None)
    or ([], error text).  Required: an empty field is an error."""
    t = str(text or "").strip()
    if not t:
        return [], "required"
    out = set()
    for part in re.split(r"[,;\s]+", t):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            return [], f"can't read '{part}'"
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else a
        if b < a:
            a, b = b, a
        if b - a > 50:
            return [], f"range '{part}' is too long"
        for v in range(a, b + 1):
            if v < lo or (hi is not None and v > hi):
                return [], f"{v} is out of range"
            out.add(v)
    return sorted(out), None


NEW_ISOMER = "new"            # Energy State value of a newly identified isomer (not in NUBASE)
NEW_FIELDS = ["new_ex", "new_ex_unc", "new_t", "new_t_unc"]     # optional numbers of a new isomer
# "first_obs": True on an entry of a NUBASE isomer (m, n, ...) = predicted in NUBASE but not
# seen before (a first observation): shown with the same star as a new isomer.


def is_first_obs(e):
    return bool(e.get("first_obs")) and e.get("isomer", "g") not in ("g", NEW_ISOMER)


def star_entry(e):
    """An isomer not seen before: a new one (not in NUBASE) or a NUBASE one seen for the first time."""
    return e.get("isomer") == NEW_ISOMER or is_first_obs(e)
T_UNITS = ["ns", "us", "ms", "s", "m", "h", "d", "y"]


def _num(v):
    return f"{v:g}" if isinstance(v, (int, float)) else None


def new_isomer_text(e, html_=False):
    """'E_x = 1234 ± 5 keV, T½ = 3 ± 1 s' for a new isomer ('' if nothing is known yet)."""
    parts = []
    ex, exu = _num(e.get("new_ex")), _num(e.get("new_ex_unc"))
    if ex:
        parts.append(f"E_x = {ex}" + (f" ± {exu}" if exu else "") + " keV")
    t, tu = _num(e.get("new_t")), _num(e.get("new_t_unc"))
    if t:
        parts.append(f"T½ = {t}" + (f" ± {tu}" if tu else "") + f" {e.get('new_t_unit') or 's'}")
    return ", ".join(parts)


def ion_name(e):
    """'186Hf72+', 'm186Hf72+'; a new isomer by its energy: '186Hf(1234 keV)72+'
    ('186Hf(new)72+' while its energy is not known)."""
    if e.get("isomer") == NEW_ISOMER:
        ex = _num(e.get("new_ex"))
        return f"{e['A']}{e['sym']}({ex + ' keV' if ex else 'new'}){e['charge']}+"
    iso = "" if e.get("isomer", "g") == "g" else e["isomer"]
    return f"{iso}{e['A']}{e['sym']}{e['charge']}+"


def _confirmed_dirs():
    """Folders with Theia's confirmed lists: the one in use first, then the other
    connected output folders of kind 'Confirmed IDs' (home page → Folders)."""
    first = paths.outputs("confirmed")
    dirs = [first] + [f["path"] for f in paths.connected("output", "confirmed")
                      if os.path.isdir(f["path"]) and f["path"] != first]
    return first, dirs


def _confirmed_path(name):
    """A list is stored by its file name if it is in the folder in use, else by its full path."""
    return name if os.path.isabs(name) else os.path.join(paths.outputs("confirmed"), name)


def confirmed_files():
    """Theia's confirmed lists of the experiment: [(value, label)], newest first."""
    out = []
    first, dirs = _confirmed_dirs()
    files = []
    for d in dirs:
        try:
            files += glob.glob(os.path.join(d, "*.csv"))
        except OSError:
            pass
    files.sort(key=lambda f: os.path.getmtime(f) if os.path.exists(f) else 0, reverse=True)
    for f in files:
        head = {}
        try:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if not line.startswith("# "):
                        break
                    k, _, v = line[2:].partition(": ")
                    head[k.strip()] = v.strip()
        except OSError:
            continue
        label = (f"{head.get('filter', '').replace('ions: ', '') or os.path.basename(f)}"
                 f" · {head.get('saved', '')[:16].replace('T', ' ')}"
                 f" · {head.get('accepted', '?')} accepted, {head.get('unsure', '?')} unsure")
        in_use = os.path.dirname(f) == first
        if not in_use:
            label += f" · {os.path.basename(os.path.dirname(f))}/"
        out.append((os.path.basename(f) if in_use else f, label))
    return out


def confirmed_entries(name):
    """Entries from one Theia confirmed list: one per (ion, harmonic);
    confident if any peak of it was accepted, unsure if only unsure ones
    (rejected peaks are left out).  Read-only, cached by file time."""
    path = _confirmed_path(name)
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return []
    hit = _CONF_CACHE.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    out = []
    try:
        df = pd.read_csv(path, comment="#")
        df = df[df["decision"].isin(["accepted", "unsure"])]
        for (ion, harm), g in df.groupby(["ion", "harmonic"]):
            m = re.match(r"([a-z]?)(\d+)([A-Za-z]+)(\d+)\+$", str(ion))
            if not m:
                continue
            r0 = g.iloc[0]
            out.append({"id": f"theia:{name}:{ion}:{int(harm)}", "Z": int(r0["Z"]), "N": int(r0["N"]),
                        "A": int(m.group(2)), "sym": m.group(3), "isomer": m.group(1) or "g",
                        "charge": int(m.group(4)), "harmonic": int(harm),
                        "status": "confident" if (g["decision"] == "accepted").any() else "unsure",
                        "notes": "",
                        "peaks": f"{(g['decision'] == 'accepted').sum()} accepted, "
                                 f"{(g['decision'] == 'unsure').sum()} unsure peaks",
                        "source": name})
    except Exception as exc:                    # unreadable list: skip it, say so on the console
        print(f"Segrè chart: can't read {name}: {exc}", flush=True)
    _CONF_CACHE[path] = (mtime, out)
    return out


def searched_cells(d=None):
    d = d or load_ids()
    return {(int(x["Z"]), int(x["N"])) for x in d.get("searched", [])}


def all_entries(d=None):
    """Own entries + those of the selected Theia lists, the latter with the
    alternatives and notes added to them here (list_addons; the CSV is never changed)."""
    d = d or load_ids()
    out = [dict(e, source=None) for e in d["entries"]]
    addons = d.get("list_addons") or {}
    for name in d["confirmed_lists"]:
        for e in confirmed_entries(name):
            ad = addons.get(e["id"]) or {}
            out.append(dict(e, alts=ad.get("alts") or [], notes=ad.get("notes") or "",
                            first_obs=bool(ad.get("first_obs")), updated=ad.get("updated")))        # copies: the list cache stays clean
    return out


def entries_by_cell(entries):
    cells = {}
    for e in entries:
        cells.setdefault((e["Z"], e["N"]), []).append(e)
    for v in cells.values():
        v.sort(key=lambda e: (e.get("isomer", "g") != "g", e.get("isomer", ""), -e["charge"], e["harmonic"]))
    return cells


def cell_status(es):
    if any(e["status"] == "confident" for e in es):
        return "confident"
    return "unsure" if es else "not identified"


# NUBASE "measured" flags of every state (same rule as the Measured masses / half-lives lines)
MEASURED = {(int(z), int(n), s): (bool(h), bool(m)) for z, n, s, h, m in
            zip(TABLE["Z"], TABLE["N"], TABLE["state"], TABLE["hl_measured"], TABLE["mass_measured"])}


def id_summary(entries):
    """Counts for the box under the legend (Identified ions), per nuclide state: one count per
    ground state / NUBASE isomer / new isomer (told apart by energy), however many charge states
    and harmonics.  A state is confident if any of its entries is, else unsure.
    Returns [(label, confident, unsure)]:
      Ground states, Isomers (NUBASE + new), New isomers (new + first observations),
      New half-lives / masses to measure (identified states whose NUBASE half-life / mass excess
      is not measured, as for the limit lines; a new isomer counts as both)."""
    states = {}                                     # key -> [confident?, new?, first_obs?]
    for e in entries:
        iso = e.get("isomer", "g") or "g"
        key = (int(e["Z"]), int(e["N"]), iso, e.get("new_ex") if iso == NEW_ISOMER else None)
        s = states.setdefault(key, [False, iso == NEW_ISOMER, False])
        s[0] = s[0] or e.get("status") == "confident"
        s[2] = s[2] or is_first_obs(e)
    rows = {k: [0, 0] for k in ("gs", "iso", "new", "hl", "mass")}
    for (zz, nn, iso, _), (conf, new, first) in states.items():
        i = 0 if conf else 1
        rows["gs" if iso == "g" else "iso"][i] += 1
        if new or first:
            rows["new"][i] += 1
        hl, mass = (False, False) if new else MEASURED.get((zz, nn, iso), (False, False))
        if not hl:
            rows["hl"][i] += 1
        if not mass:
            rows["mass"][i] += 1
    labels = [("gs", "Ground states"), ("iso", "Isomers"), ("new", "New isomers"),
              ("hl", "New half-lives to measure"), ("mass", "New masses to measure")]
    return [(lbl, rows[k][0], rows[k][1]) for k, lbl in labels]


# every nuclide on the chart: NUBASE ground states, the free neutron left out
ALL_NUCLIDES = {(int(z), int(n)) for z, n in
                zip(TABLE.loc[TABLE["state"] == "g", "Z"], TABLE.loc[TABLE["state"] == "g", "N"]) if z > 0}


def id_coverage(entries):
    """Percentage lines for the counts box (decided by Zac, 27 Nov): nuclides whose ground state
    is identified (as the square colours: confident if any g.s. entry is, else unsure), as a
    percentage of the nuclides inside the experiment (simulated) region and of every NUBASE
    nuclide.  Returns [(label, confident %, unsure %)]; the region line is left out when
    there is no experiment region (no experiment / unreadable physics.json)."""
    status = {}
    for e in entries:
        if (e.get("isomer", "g") or "g") != "g":
            continue
        zn = (int(e["Z"]), int(e["N"]))
        status[zn] = status.get(zn) or e.get("status") == "confident"
    try:
        region = region_info()[2]
    except Exception:
        region = None
    out = []
    for lbl, cells in (("Simulated region identified", region), ("Nuclear chart identified", ALL_NUCLIDES)):
        if not cells:
            continue
        conf = sum(1 for zn, c in status.items() if c and zn in cells)
        uns = sum(1 for zn, c in status.items() if not c and zn in cells)
        out.append((lbl, 100 * conf / len(cells), 100 * uns / len(cells)))
    return out


SUMMARY_INDENT = "\u00a0" * 8    # value lines indented under their label (no-break spaces)


def id_summary_items(entries):
    """The box's counts as [label, bold value, rest]: ['Ground states:', '42', ' (+7 unsure)'],
    then the percentages ['Simulated region identified:', '42.1 %', ' (+9.8 % unsure)']."""
    items = []
    for lbl, conf, uns in id_summary(entries):
        items.append([f"{lbl}:", f"{conf}", f" (+{uns} unsure)" if uns else ""])
    for lbl, conf, uns in id_coverage(entries):
        items.append([f"{lbl}:", f"{conf:.1f} %", f" (+{uns:.1f} % unsure)" if uns else ""])
    return items


def id_summary_text(items):
    """The box's text as Python draws it: every count with label and value on two lines,
    value indented ('Ground states:' / '        42 (+7 unsure)').  The page then puts each
    count on one line where it fits at the font it picks (27 Nov, decided by Zac); the
    two-line form is what it measures the box from (same items in layout.meta.summary)."""
    lines = []
    for lbl, val, rest in items:
        lines += [lbl, SUMMARY_INDENT + f"<b>{val}</b>" + rest]
    return "<br>".join(lines)


_ALT_RE = re.compile(r"([a-z])?(\d{1,3})([A-Z][a-z]?)(\d{1,3})\+(?:\s*h\s*=?\s*(\d+))?")


def parse_alts(text):
    """'204Au79+ h214, m203Pt78+' -> ([{Z, N, A, sym, isomer, charge, harmonic}], None)
    or ([], error).  A missing harmonic (None) means 'the entry's own harmonic'."""
    out = []
    for part in [p.strip() for p in re.split(r"[,;]", str(text or "")) if p.strip()]:
        m = _ALT_RE.fullmatch(part)
        if not m:
            return [], f"can't read '{part}' (e.g. 204Au79+ h214 or m203Pt78+)"
        iso, a, sym, q, h = m.groups()
        z = z_of(sym)
        if z is None:
            return [], f"no element '{sym}' in '{part}'"
        a, q = int(a), int(q)
        n = a - z
        if TABLE[(TABLE["Z"] == z) & (TABLE["N"] == n) & (TABLE["state"] == "g")].empty:
            return [], f"{a}{sym} is not in NUBASE2020"
        if iso and TABLE[(TABLE["Z"] == z) & (TABLE["N"] == n) & (TABLE["state"] == iso)].empty:
            return [], f"{a}{sym} has no isomer '{iso}' in NUBASE2020"
        if not 1 <= q <= z:
            return [], f"charge {q}+ of {a}{sym} must be 1–{z}"
        out.append({"Z": z, "N": n, "A": a, "sym": SYMBOLS.get(z, sym), "isomer": iso or "g",
                    "charge": q, "harmonic": int(h) if h else None})
    return out, None


def alt_text(alt, entry=None):
    """'204Au79+ h214' (the entry's harmonic when the alternative has none)."""
    h = alt.get("harmonic") or (entry or {}).get("harmonic")
    return ion_name(alt) + (f" h{h}" if h else "")


def alts_input_text(e):
    """The form text that gives back an entry's alternatives."""
    return ", ".join(ion_name(a) + (f" h{a['harmonic']}" if a.get("harmonic") else "")
                     for a in e.get("alts") or [])


def active_alts(e):
    """Alternatives of an entry (own or Theia-list), confident or unsure."""
    return e.get("alts") or []


def alt_links(entries):
    """Curved-line data for the page: {"Z,N": [[N1, Z1, N2, Z2, [alternative ions]], ...]}
    for both ends of every (uncertain nuclide -> alternative nuclide) pair, and the
    hover lines of the alternatives' squares: {(Z, N): ["↔ possible alternative for …"]}."""
    pairs, back = {}, {}
    for e in entries:
        for a in active_alts(e):
            src, dst = (e["Z"], e["N"]), (a["Z"], a["N"])
            back.setdefault(dst, []).append(
                f"↔ {alt_text(a, e)}: possible alternative for {ion_name(e)} h{e['harmonic']}")
            if src == dst:
                continue
            names = pairs.setdefault((src, dst), [])
            if alt_text(a, e) not in names:
                names.append(alt_text(a, e))
    links = {}
    for (src, dst), names in pairs.items():
        seg = [src[1], src[0], dst[1], dst[0], names]
        for c in (src, dst):
            links.setdefault(f"{c[0]},{c[1]}", []).append(seg)
    return links, back


def entry_hover_line(e):
    mark = "✓" if e["status"] == "confident" else "?"
    note = (e.get("notes") or "").strip().replace("<", "&lt;")
    if len(note) > 60:
        note = note[:57] + "…"
    src = " [Theia list]" if e.get("source") else ""
    new = f" [new isomer{': ' + new_isomer_text(e) if new_isomer_text(e) else ''}]" \
        if e.get("isomer") == NEW_ISOMER else (" [first observation]" if is_first_obs(e) else "")
    alts = active_alts(e)
    alt = (" ↔ or " + ", ".join(alt_text(a, e) for a in alts)) if alts else ""
    return f"{mark} {ion_name(e)} h{e['harmonic']}{new}{src}{alt}" + (f" – {note}" if note else "")


# ===========================================================================
# Page
# ===========================================================================
CSS = f"""
*{{box-sizing:border-box}}
body{{margin:0;font-family:-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;color:#222;
  background:#fff;font-size:14px;overflow:hidden}}
.page{{height:100vh;display:flex;flex-direction:column}}
header{{flex:none;height:52px;display:flex;align-items:center;gap:14px;padding:0 18px;
  border-bottom:3px solid {ACCENT}}}
header .logo{{font-weight:800;font-size:18px;letter-spacing:.5px}} header .logo span{{color:{ACCENT}}}
header .exp{{color:#777;font-family:monospace;font-size:12px}}
.bar{{flex:none;display:flex;flex-wrap:wrap;align-items:center;gap:8px 18px;padding:8px 18px;
  background:{SIDE};border-bottom:1px solid {LINE};font-size:13px}}
.bar .grp{{display:flex;align-items:center;gap:6px}} .bar .grp>*{{flex:none}}
.bar label.t{{font-size:11px;text-transform:uppercase;letter-spacing:.7px;color:#777;font-weight:700}}
.bar .dd{{width:190px}} .bar .dd-s{{width:150px}}
.bar .msg{{min-width:190px}}
.bar input[type=text]{{width:150px!important;flex:none;padding:4px 7px;border:1px solid {LINE};border-radius:4px;font-size:13px}}
.bar .chk label{{margin-right:12px}} .bar .chk input{{accent-color:{ACCENT};margin-right:4px}}
.bar .radio label{{margin-right:10px;color:#222!important}} .bar .radio input{{accent-color:{ACCENT};margin-right:3px}}
.btn{{border:1px solid {LINE};background:#fff;border-radius:4px;padding:4px 10px;cursor:pointer;font-size:12px}}
.btn:hover{{border-color:{ACCENT};color:{ACCENT}}}
.msg{{color:#8a4a10;font-size:12px}}
.info{{flex:none;padding:4px 18px;font-size:12px;color:#8a4a10;background:{PALE};
  border-bottom:1px solid {LINE};min-height:24px}}
.main{{flex:1 1 auto;min-height:0;display:flex}}
.graph{{flex:1 1 auto;min-width:0;min-height:0;background:#ffffff}}
/* Identified ions: editing panel on the right */
.panel{{flex:none;width:370px;border-left:1px solid {LINE};background:{SIDE};padding:12px 14px;
  overflow-y:auto;font-size:13px}}
.panel h4{{margin:0 0 8px;font-size:13px;text-transform:uppercase;letter-spacing:.7px;color:#555}}
.panel h4 span{{color:#777;text-transform:none;letter-spacing:0;font-weight:400;margin-left:6px}}
.panel .sub{{font-size:11px;text-transform:uppercase;letter-spacing:.7px;color:#777;font-weight:700;margin:14px 0 6px}}
.panel .selt{{font-weight:700;font-size:15px;margin:10px 0 6px}} .panel .selt span{{font-weight:400;color:#777;font-size:12px}}
.panel .hint{{color:#777;font-size:12px}}
.panel details{{background:#fff;border:1px solid {LINE};border-radius:5px;padding:6px 8px}}
.panel summary{{cursor:pointer;font-weight:600}}
.panel .lists label{{display:block;margin:4px 0;font-size:12px;word-break:break-all}}
.panel .lists input{{accent-color:{ACCENT};margin-right:5px}}
.entry{{background:#fff;border:1px solid {LINE};border-left:5px solid #ccc;border-radius:4px;padding:6px 8px;margin:6px 0}}
.entry.confident{{border-left-color:{ID_COLOURS[0][1]}}} .entry.unsure{{border-left-color:{ID_COLOURS[1][1]}}}
.panel .searched label{{font-weight:600;color:{SEARCHED_COLOUR}}}
.panel .searched input{{accent-color:{SEARCHED_COLOUR}}}
.entry .alts{{color:{ALT_COLOUR};font-weight:600;margin-top:3px}}
.entry .newiso{{color:{ISOMER_CORNER_COLOUR};font-weight:600;margin-top:3px}}
.entry .ion{{font-weight:700;font-family:monospace;font-size:13px}} .entry .st{{color:#555;margin-left:6px}}
.entry .notes{{white-space:pre-wrap;margin-top:3px;color:#333}} .entry .src{{color:#777;font-size:11px;margin-top:3px;word-break:break-all}}
.entry .btns{{margin-top:5px;display:flex;gap:6px}}
.entry table.peaks{{border-collapse:collapse;font-size:11px;margin-top:2px;width:100%}}
.entry table.peaks th{{text-align:left;color:#555;font-weight:600;border-bottom:1px solid {LINE};padding:1px 4px}}
.entry table.peaks td{{padding:1px 4px;font-family:monospace;white-space:nowrap}}
.entry table.peaks td.spec{{white-space:normal;word-break:break-all;font-family:inherit}}
.form{{background:#fff;border:1px solid {LINE};border-radius:5px;padding:8px 10px;margin-top:8px}}
.form .row{{display:flex;gap:10px}} .form .row>div{{flex:1}}
.form label.f{{display:block;font-size:11px;color:#777;margin:6px 0 2px;text-transform:uppercase;letter-spacing:.5px}}
.form input[type=text]{{width:100%;padding:4px 6px;border:1px solid {LINE};border-radius:4px;font-size:13px}}
.form textarea{{width:100%;min-height:70px;padding:4px 6px;border:1px solid {LINE};border-radius:4px;font-size:13px;font-family:inherit}}
.form .radio label{{margin-right:12px}} .form .radio input{{accent-color:{ACCENT};margin-right:3px}}
.form .btns{{margin-top:8px;display:flex;gap:8px;align-items:center}}
.form input#id-alts{{width:100%;padding:4px 6px;border:1px solid {LINE};border-radius:4px;font-size:13px}}
.form .newbox{{border-left:4px solid {ISOMER_CORNER_COLOUR};padding:2px 0 4px 8px;margin-top:6px}}
.btn.primary{{background:{ACCENT};border-color:{ACCENT};color:#fff}} .btn.primary:hover{{color:#fff;opacity:.9}}
.btn.danger:hover{{border-color:#c62828;color:#c62828}}
.alllist{{max-height:260px;overflow-y:auto}}
.alllist button{{display:block;width:100%;text-align:left;margin:3px 0;font-family:monospace;font-size:12px}}
"""

app = dash.Dash(__name__, title="Segrè Chart", suppress_callback_exceptions=True)

# The squares, corner marks, stars and labels, drawn on a canvas under the plot
# (Plotly's backgrounds are see-through) from layout.meta.cells, on every frame
# of a drag / wheel zoom (plotly_relayouting carries the live axis ranges) and
# after every redraw.  ~3500 rectangles take a few ms; as SVG shapes Plotly
# needed ~70-100 ms per frame.  Also the PNG download: Plotly's own export does
# not see the canvas, so the modebar camera button makes a picture of both.
CANVAS_JS = r"""
window.segreCanvas = (function() {
  var FONT = '"Open Sans", verdana, arial, sans-serif';
  function cellsOf(gd) { return ((gd.layout || {}).meta || {}).cells; }
  function groups(C) {           // square indices by colour, made once per figure
    // (Plotly.react may update the old meta object in place: check the arrays)
    if (C._g && C._gci === C.ci && C._gpal === C.pal) return C._g;
    var g = C.pal.map(function() { return []; });
    for (var i = 0; i < C.n.length; i++) g[C.ci[i]].push(i);
    C._gci = C.ci; C._gpal = C.pal;
    return (C._g = g);
  }
  // draw everything for axis ranges xr, yr into a w x h area at (ox, oy) of ctx
  function draw(ctx, C, xr, yr, w, h, ox, oy) {
    var sx = w / (xr[1] - xr[0]), sy = h / (yr[1] - yr[0]);
    var X = function(n) { return ox + (n - xr[0]) * sx; };
    var Y = function(z) { return oy + h - (z - yr[0]) * sy; };
    var H = C.half, k = C.k, px = Math.abs(sy);
    var nlo = Math.min(xr[0], xr[1]) - 1, nhi = Math.max(xr[0], xr[1]) + 1;
    var zlo = Math.min(yr[0], yr[1]) - 1, zhi = Math.max(yr[0], yr[1]) + 1;
    var inView = function(n, z) { return n >= nlo && n <= nhi && z >= zlo && z <= zhi; };
    var side = 2 * H;
    groups(C).forEach(function(idx, g) {
      ctx.fillStyle = C.pal[g];
      for (var j = 0; j < idx.length; j++) {
        var i = idx[j], n = C.n[i], z = C.z[i];
        if (!inView(n, z)) continue;
        var x0 = X(n - H), x1 = X(n + H), y0 = Y(z + H), y1 = Y(z - H);
        ctx.fillRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0));
      }
    });
    // corner triangles: [list, colour, corner (dx, dy) signs]
    [[C.stable, '#000000', 1, 1], [C.iso, '#8e44ad', -1, -1], [C.srch, '#d62728', 1, -1]].forEach(function(t) {
      var L = t[0] || [];
      if (!L.length) return;
      ctx.fillStyle = t[1];
      ctx.beginPath();
      for (var i = 0; i < L.length; i += 2) {
        var n = L[i], z = L[i + 1];
        if (!inView(n, z)) continue;
        var cx = n + t[2] * H, cz = z + t[3] * H;
        ctx.moveTo(X(cx), Y(cz));
        ctx.lineTo(X(cx - t[2] * k), Y(cz));
        ctx.lineTo(X(cx), Y(cz - t[3] * k));
        ctx.closePath();
      }
      ctx.fill();
    });
    // stars: an isomer not seen before (bottom-left corner)
    if ((C.star || []).length) {
      var R = C.starR, c0 = -H + R + 0.03, pts = [];
      for (var a = 0; a < 10; a++) {
        var ang = Math.PI / 2 + a * Math.PI / 5, r = a % 2 === 0 ? R : R * 0.42;
        pts.push([r * Math.cos(ang), r * Math.sin(ang)]);
      }
      ctx.beginPath();
      for (var i = 0; i < C.star.length; i += 2) {
        var n = C.star[i], z = C.star[i + 1];
        if (!inView(n, z)) continue;
        pts.forEach(function(p, q) {
          var xx = X(n + c0 + p[0]), yy = Y(z + c0 + p[1]);
          if (q) ctx.lineTo(xx, yy); else ctx.moveTo(xx, yy);
        });
        ctx.closePath();
      }
      ctx.fillStyle = '#ffd21f'; ctx.fill();
      ctx.lineWidth = 0.8; ctx.strokeStyle = '#000000'; ctx.stroke();
    }
    // labels once the squares are big enough to read them
    if (px >= C.labelPx) {
      var fs = Math.round(Math.min(26, Math.max(9, px * 0.22)));
      var pad = Math.max(1, fs * 0.15);
      ctx.font = fs + 'px ' + FONT;
      ctx.textAlign = 'left'; ctx.textBaseline = 'top';
      for (var i = 0; i < C.n.length; i++) {
        var n = C.n[i], z = C.z[i];
        if (!inView(n, z)) continue;
        ctx.fillStyle = C.tpal[C.lc[i]];
        ctx.fillText(C.lab[i], X(n - H + C.inset) + pad, Y(z + H - C.inset) + pad);
      }
      // identified charge states, bottom-right corner, extra lines growing upwards
      var Q = C.q || {n: []};
      ctx.textAlign = 'right'; ctx.textBaseline = 'bottom';
      for (var i = 0; i < Q.n.length; i++) {
        var n = Q.n[i], z = Q.z[i];
        if (!inView(n, z)) continue;
        ctx.fillStyle = Q.c[i];
        var lines = String(Q.t[i]).split('\n');
        for (var l = 0; l < lines.length; l++)
          ctx.fillText(lines[l], X(n + H - C.inset) - pad,
                       Y(z - H + C.inset) - pad - (lines.length - 1 - l) * fs * 1.3);
      }
    }
  }
  function layer(gd) {
    var box = gd.querySelector('.svg-container');
    if (!box) return null;
    var cv = gd._segreCanvas;
    if (!cv || cv.parentNode !== box) {
      cv = document.createElement('canvas');
      cv.className = 'segre-cells';
      cv.style.position = 'absolute';
      cv.style.pointerEvents = 'none';
      box.insertBefore(cv, box.firstChild);      // under Plotly's (see-through) SVG
      gd._segreCanvas = cv;
    }
    return cv;
  }
  function area(fl) {
    var xa = fl.xaxis, ya = fl.yaxis;
    return {l: xa._offset, t: ya._offset, w: xa._length, h: ya._length};
  }
  function paint(gd, ranges) {
    var fl = gd._fullLayout, C = cellsOf(gd);
    if (!fl || !fl.xaxis || !fl.yaxis || !(fl.xaxis._length > 0)) return;
    var cv = layer(gd);
    if (!cv) return;
    // the axes' own extent: narrower than the plot area fl._size (xaxis.domain leaves
    // room for the legend on the left)
    var s = area(fl), dpr = window.devicePixelRatio || 1;
    var W = Math.max(1, Math.round(s.w * dpr)), Hh = Math.max(1, Math.round(s.h * dpr));
    if (cv.width !== W || cv.height !== Hh) { cv.width = W; cv.height = Hh; }
    cv.style.left = s.l + 'px'; cv.style.top = s.t + 'px';
    cv.style.width = s.w + 'px'; cv.style.height = s.h + 'px';
    var ctx = cv.getContext('2d');
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, W, Hh);
    if (!C) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    var xr = (ranges && ranges.x) || fl.xaxis.range, yr = (ranges && ranges.y) || fl.yaxis.range;
    draw(ctx, C, xr.map(Number), yr.map(Number), s.w, s.h, 0, 0);
  }
  function schedule(gd) {
    if (gd._segreFrame) return;
    gd._segreFrame = requestAnimationFrame(function() { gd._segreFrame = 0; paint(gd); });
  }
  // PNG: Plotly's picture (see-through background) over the squares on white
  function exportPng(gd) {
    var opts = ((gd._context || {}).toImageButtonOptions) || {};
    var scale = opts.scale || 1, fl = gd._fullLayout, s = area(fl);
    var W = fl.width, Hh = fl.height;
    return Plotly.toImage(gd, {format: 'png', width: W, height: Hh, scale: scale}).then(function(url) {
      return new Promise(function(res, rej) {
        var img = new Image();
        img.onload = function() {
          var cv = document.createElement('canvas');
          cv.width = Math.round(W * scale); cv.height = Math.round(Hh * scale);
          var ctx = cv.getContext('2d');
          ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, cv.width, cv.height);
          ctx.setTransform(scale, 0, 0, scale, 0, 0);
          ctx.save();
          ctx.beginPath(); ctx.rect(s.l, s.t, s.w, s.h); ctx.clip();
          var C = cellsOf(gd);
          if (C) draw(ctx, C, fl.xaxis.range.map(Number), fl.yaxis.range.map(Number), s.w, s.h, s.l, s.t);
          ctx.restore();
          ctx.setTransform(1, 0, 0, 1, 0, 0);
          ctx.drawImage(img, 0, 0, cv.width, cv.height);
          var a = document.createElement('a');
          a.href = cv.toDataURL('image/png');
          a.download = (opts.filename || 'segre_chart') + '.png';
          document.body.appendChild(a); a.click(); a.remove();
          res();
        };
        img.onerror = rej;
        img.src = url;
      });
    });
  }
  function install(gd) {
    if (gd._segreCanvasHook) { schedule(gd); return; }
    gd._segreCanvasHook = true;
    // live ranges during a drag / wheel zoom
    gd.on('plotly_relayouting', function(ev) {
      var fl = gd._fullLayout;
      var x = [ev['xaxis.range[0]'], ev['xaxis.range[1]']], y = [ev['yaxis.range[0]'], ev['yaxis.range[1]']];
      paint(gd, {x: x[0] != null && x[1] != null ? x : fl.xaxis.range,
                 y: y[0] != null && y[1] != null ? y : fl.yaxis.range});
    });
    gd.on('plotly_relayout', function() { schedule(gd); });
    gd.on('plotly_afterplot', function() { schedule(gd); });
    window.addEventListener('resize', function() { schedule(gd); });
    // the camera button: our picture instead of Plotly's (which has no squares)
    gd.addEventListener('click', function(ev) {
      var b = ev.target.closest && ev.target.closest('.modebar-btn');
      if (!b) return;
      var t = b.getAttribute('data-title') || '';
      if (!/^download plot/i.test(t)) return;        // "Download plot as a PNG"
      ev.preventDefault(); ev.stopImmediatePropagation();
      exportPng(gd).catch(function(e) { console.log('[segre png] ' + e); });
    }, true);
    schedule(gd);
  }
  return {install: install, paint: paint, schedule: schedule, exportPng: exportPng, draw: draw};
})();
"""

app.index_string = app.index_string.replace("</head>", f"<style>{CSS}</style></head>")
app.index_string = app.index_string.replace(
    "{%scripts%}", "{%scripts%}\n<script>" + CANVAS_JS + "</script>")
app.index_string = app.index_string.replace(
    "{%scripts%}", "{%scripts%}\n<script>" + tabwatch.watch_js("Segrè Chart") + "</script>")
trackpad.install_dash(app)           # touchpad zoom (core/trackpad.py)
icon.use_in_dash(app, "segre")       # core/icons/segre.png, else asphodel.png


def id_panel():
    """Right-hand panel of the Identified ions colouring."""
    d = load_ids()
    files = confirmed_files()
    have = {n for n, _ in files}
    lbl = lambda t: html.Label(t, className="f")
    return html.Div([
        html.H4(["Identified Ions", html.Span(id="id-count")]),
        html.Details([
            html.Summary(f"Theia Confirmed Lists ({len(files)})", id="id-lists-summary"),
            html.Div("Lists whose ions are shown as identified too (read-only; "
                     "accepted → confident, only unsure → unsure).", className="hint"),
            dcc.Checklist(id="id-lists", className="lists",
                          options=[{"label": lab, "value": n} for n, lab in files],
                          value=[n for n in d["confirmed_lists"] if n in have]),
            html.Div("No confirmed lists in outputs/confirmed." if not files else "", className="hint",
                     id="id-lists-empty"),
            # lists saved in Theia while this page is open appear within a few seconds
            dcc.Interval(id="id-lists-tick", interval=3000),
        ], id="id-lists-box"),
        html.Div(id="id-sel-title", className="selt"),
        html.Div(dcc.Checklist(id="id-searched", value=[], className="lists",
                               options=[{"label": "Searched but not identified", "value": "yes"}]),
                 id="id-searched-box", className="searched", style={"display": "none"}),
        html.Div(id="id-entries"),
        html.Div([
            lbl("Energy State"),
            dcc.Dropdown(id="id-iso", clearable=False, value="g",
                         options=[{"label": "ground state", "value": "g"}]),
            # a newly identified isomer: every number optional (fill in later by editing)
            html.Div([
                html.Div([html.Div([lbl("Energy E_x (keV)"),
                                    dcc.Input(id="id-new-ex", type="text", inputMode="decimal",
                                              placeholder="optional", autoComplete="off")]),
                          html.Div([lbl("± (keV)"),
                                    dcc.Input(id="id-new-ex-unc", type="text", inputMode="decimal",
                                              placeholder="optional", autoComplete="off")])],
                         className="row"),
                html.Div([html.Div([lbl("Half-Life T½"),
                                    dcc.Input(id="id-new-t", type="text", inputMode="decimal",
                                              placeholder="optional", autoComplete="off")]),
                          html.Div([lbl("±"),
                                    dcc.Input(id="id-new-t-unc", type="text", inputMode="decimal",
                                              placeholder="optional", autoComplete="off")]),
                          html.Div([lbl("Unit"),
                                    dcc.Dropdown(id="id-new-t-unit", clearable=False, value="s",
                                                 options=T_UNITS)])],
                         className="row"),
                html.Div("All optional: rough values or ones measured later can be added by editing.",
                         className="hint"),
            ], id="id-new-box", className="newbox", style={"display": "none"}),
            # a NUBASE isomer (m, n, ...) predicted but not seen before
            html.Div(dcc.Checklist(id="id-first-obs", value=[], className="lists",
                                   options=[{"label": "First observation (in NUBASE, not seen before)",
                                             "value": "yes"}]),
                     id="id-first-box", className="newbox", style={"display": "none"}),
            html.Div([html.Div([lbl("Charge state(s) q *"),
                                dcc.Input(id="id-charge", type="text", inputMode="numeric", debounce=False,
                                          placeholder="72 or 70-72", autoComplete="off")]),
                      html.Div([lbl("Harmonic(s) *"),
                                dcc.Input(id="id-harm", type="text", inputMode="numeric", debounce=False,
                                          placeholder="213 or 212, 214", autoComplete="off")])],
                     className="row"),
            html.Div("Several values (commas, spaces or ranges like 212-214) add one entry per "
                     "charge state × harmonic, with the same status and notes.", className="hint"),
            lbl("Status"),
            dcc.RadioItems(id="id-status", value="confident", className="radio", inline=True,
                           options=[{"label": "Confident", "value": "confident"},
                                    {"label": "Unsure", "value": "unsure"}]),
            html.Div([
                lbl("Alternative Identifications"),
                dcc.Input(id="id-alts", type="text", className="wide", autoComplete="off",
                          placeholder="e.g. 204Au79+ h214, m203Pt78+"),
                html.Div("Other ions this peak could be, separated by commas; the harmonic is "
                         "optional (same as above if left out).", className="hint"),
            ], id="id-alts-box"),
            lbl("Notes"),
            dcc.Textarea(id="id-notes", value=""),
            html.Div([html.Button("Add", id="id-save", className="btn primary", n_clicks=0),
                      html.Button("Cancel Edit", id="id-cancel", className="btn", n_clicks=0,
                                  style={"display": "none"})], className="btns"),
            html.Div(id="id-msg", className="msg"),
        ], id="id-form", className="form", style={"display": "none"}),
        html.Div("All Identified", className="sub"),
        html.Div(id="id-all", className="alllist"),
    ], id="id-panel", className="panel", style={"display": "none"})


# ticked overlay boxes (experiment region, measured masses / half-lives, magic numbers),
# remembered per experiment in <experiment>/settings/segre_chart.json
SETTINGS_NAME = "segre_chart.json"
OVERLAY_KEYS = ["region", "mass_limit", "hl_limit", "magic"]
OVERLAY_DEFAULT = ["region", "magic"]


def load_overlays():
    try:
        v = jsonfile.read(paths.settings_file(SETTINGS_NAME), {}).get("overlays")
    except Exception:
        v = None
    if not isinstance(v, list):
        return list(OVERLAY_DEFAULT)
    return [k for k in OVERLAY_KEYS if k in v]


@app.callback(Output("overlays-saved", "data"), Input("overlays", "value"), prevent_initial_call=True)
def _save_overlays(value):
    v = [k for k in OVERLAY_KEYS if k in (value or [])]
    try:
        jsonfile.update(paths.settings_file(SETTINGS_NAME), {"overlays": v})
    except Exception as exc:
        print(f"Segrè chart: could not save the overlay boxes: {exc}")
    return v


def serve_layout():
    levels = [{"label": lbl, "value": v} for v, lbl in ISOMER_LEVELS if (TABLE["state"] == v).any()]
    return html.Div([
        html.Header([html.Div(["Segrè ", html.Span("Chart")], className="logo"),
                     html.Div(f"NUBASE2020 · core/nubase_4.mas20 · experiment {paths.experiment()}",
                              className="exp"),
                     logpanel.dash_button(style={"marginLeft": "auto"})]),
        html.Div([
            html.Div([html.Label("Colour By", className="t"),
                      dcc.Dropdown(id="by", clearable=False, className="dd", value="identified",
                                   options=[{"label": "Half-life", "value": "halflife"},
                                            {"label": "Main decay mode", "value": "mode"},
                                            {"label": "Identified ions", "value": "identified"}])],
                     className="grp"),
            html.Div([html.Label("State", className="t"),
                      dcc.RadioItems(id="state", value="g", className="radio", inline=True,
                                     options=[{"label": "Ground states", "value": "g"},
                                              {"label": "Isomers", "value": "iso"}]),
                      dcc.Dropdown(id="level", clearable=False, className="dd-s", value="m",
                                   options=levels, disabled=True)], className="grp"),
            html.Div(dcc.Checklist(id="overlays", value=load_overlays(), className="chk", inline=True,
                                   options=[{"label": "Experiment region", "value": "region"},
                                            {"label": "Measured masses", "value": "mass_limit"},
                                            {"label": "Measured half-lives", "value": "hl_limit"},
                                            {"label": "Magic numbers", "value": "magic"}]),
                     className="grp"),
            dcc.Store(id="overlays-saved"),
            html.Div([html.Label("Find", className="t"),
                      dcc.Input(id="q", type="text", placeholder="198Ir, Ir198, m186Hf",
                                debounce=False, n_submit=0, autoComplete="off",
                                style={"width": "150px"}),
                      html.Span(id="q-msg", className="msg")], className="grp"),
            html.Div([html.Button("Experiment Region", id="zoom-region", className="btn", n_clicks=0,
                                  title="Zoom to the experiment's Z/N window"),
                      html.Button("Whole Chart", id="zoom-all", className="btn", n_clicks=0)],
                     className="grp"),
            html.Div([html.Button("Print Region (A3 PDF)", id="print-region", className="btn", n_clicks=0,
                                  title="The experiment region on an A3 page (PDF), every square labelled, "
                                        "with the current Colour By, State and overlays"),
                      html.Span(id="print-msg", className="msg"),
                      dcc.Download(id="print-dl")], className="grp"),
        ], className="bar"),
        html.Div(id="region-info", className="info"),
        html.Div([
            dcc.Graph(id="chart", className="graph", style={"height": "100%"}, responsive=True,
                      config={"scrollZoom": True, "displaylogo": False,
                              "toImageButtonOptions": {"filename": "segre_chart", "scale": 3}}),
            id_panel(),
        ], className="main"),
        dcc.Store(id="id-sel", data=None),          # [Z, N] of the square being edited
        dcc.Store(id="id-editing", data=None),      # id of the entry loaded into the form
        dcc.Store(id="id-ver", data=0),             # bumped after every change -> redraw
        dcc.Store(id="ids-mtime", data=_ids_mtime()),  # file time of segre_identified.json last drawn
        html.Div(id="labels-dummy", style={"display": "none"}),
        dcc.Store(id="view", data={"rev": 0, "mark": None, "x": None, "y": None}),
        # the view on screen (set by the page after every zoom / pan), so a
        # redraw for another option keeps it
        dcc.Store(id="cur-view", data=None),
    ], className="page")


app.layout = logpanel.dash_layout(serve_layout, "Segrè Chart")
logpanel.register_dash(app)


@app.callback(Output("level", "disabled"), Input("state", "value"))
def _level_enabled(state):
    return state != "iso"


@app.callback(
    Output("view", "data"), Output("q-msg", "children"),
    Input("q", "n_submit"), Input("zoom-region", "n_clicks"), Input("zoom-all", "n_clicks"),
    State("q", "value"), State("view", "data"),
    prevent_initial_call=True,
)
def _set_view(_s, _r, _a, q, view):
    """Search (Enter) and the zoom buttons: a new view (and a new uirevision,
    so the zoom is applied even if the chart was zoomed by hand)."""
    t = ctx.triggered_id
    rev = (view or {}).get("rev", 0) + 1
    if t == "q":
        zn, msg = find_nuclide(q)
        if not zn:
            return dash.no_update, msg
        z, n = zn
        return {"rev": rev, "mark": [z, n], "x": [n - 12, n + 12], "y": [z - 8, z + 8]}, msg
    if t == "zoom-region":
        s = physics.load_shared(paths.experiment())
        (z0, z1), (n0, n1) = s["z_lims"], s["n_lims"]
        return {"rev": rev, "mark": (view or {}).get("mark"), "x": [n0 - 3, n1 + 3],
                "y": [z0 - 3, z1 + 3]}, dash.no_update
    return {"rev": rev, "mark": None, "x": None, "y": None}, ""


@app.callback(
    Output("chart", "figure"), Output("region-info", "children"),
    Input("by", "value"), Input("state", "value"), Input("level", "value"),
    Input("overlays", "value"), Input("view", "data"), Input("id-ver", "data"),
    State("cur-view", "data"), State("id-sel", "data"),
)
def _draw(by, state, level, overlays, view, _ver, cur, sel):
    """Redraw for any option.  The view stays where it is (the ranges on
    screen are put into the new figure), except after a search or a zoom
    button, which set their own view."""
    st = "g" if state != "iso" else (level or "m")
    if by == "identified":
        st = "g"                       # identifications are marked on the ground-state squares
    view = view or {}
    mark = tuple(view["mark"]) if view.get("mark") else None
    shown = view
    if ctx.triggered_id != "view" and cur and cur.get("x") and cur.get("y"):
        shown = dict(view, x=cur["x"], y=cur["y"])
    fig, info = build_figure(by, st, overlays or [], mark=mark, view=shown,
                             uirev=str(view.get("rev", 0)),
                             sel=sel if by == "identified" else None)
    n = len(state_rows(st))
    what = "ground states" if st == "g" else f"isomers '{st}'"
    text = (info + " · " if info else "") + f"{n} {what} shown"
    if by == "identified":
        text += " · identified ions are marked on the ground-state squares: click a square to edit"
    return fig, text


# ---------------------------------------------------------------- A3 print of the region

BY_NAMES = {"identified": "Identified Ions", "halflife": "Half-Life", "mode": "Main Decay Mode"}


@app.callback(
    Output("print-dl", "data"), Output("print-msg", "children"),
    Input("print-region", "n_clicks"),
    State("by", "value"), State("state", "value"), State("level", "value"), State("overlays", "value"),
    prevent_initial_call=True,
)
def _print_region(_n, by, state, level, overlays):
    """A3 PDF of the experiment region (reference/segre_print.py), with the same
    Colour By / State / overlays as the page (same figure as _draw)."""
    import segre_print                              # matplotlib: loaded only when printing
    try:
        exp, _s, cells, _ref = region_info()
    except Exception as exc:
        print(f"[segre print] no experiment region: {exc}")
        return dash.no_update, f"⚠ No experiment region: {exc}"
    if not cells:
        print("[segre print] the experiment region has no nuclides")
        return dash.no_update, "⚠ The experiment region has no nuclides"
    st = "g" if state != "iso" or by == "identified" else (level or "m")
    fig, info = build_figure(by, st, overlays or [])
    ns, zs = [n for _, n in cells], [z for z, _ in cells]
    what = "Ground States" if st == "g" else f"Isomers ({st})"
    try:
        pdf = segre_print.region_pdf(
            fig, (min(ns), max(ns), min(zs), max(zs)),
            title=f"Segrè Chart: {exp} Experiment Region",
            subtitle=(f"Colour By: {BY_NAMES.get(by, by)} · {what} · "
                      f"{datetime.date.today():%-d %b %Y}"),
            info=info)
    except Exception as exc:
        logging.exception("A3 print failed")
        print(f"[segre print] failed: {exc}")
        return dash.no_update, f"⚠ Print failed: {exc}"
    name = f"segre_{exp}_region_A3.pdf"
    print(f"[segre print] {name}: {len(pdf) // 1024} kB")
    return dcc.send_bytes(pdf, name), ""


# ---------------------------------------------------------------- Identified ions

@app.callback(Output("id-panel", "style"), Input("by", "value"))
def _id_panel_shown(by):
    return {} if by == "identified" else {"display": "none"}


@app.callback(
    Output("id-sel", "data"),
    Input("chart", "clickData"), Input({"type": "idgo", "z": ALL, "n": ALL}, "n_clicks"),
    State("by", "value"),
    prevent_initial_call=True,
)
def _id_select(click, _go, by):
    """Click a square (Identified ions only), or a nuclide in the 'All Identified' list."""
    t = ctx.triggered_id
    if isinstance(t, dict) and t.get("type") == "idgo":
        if not (ctx.triggered and ctx.triggered[0]["value"]):
            return dash.no_update
        return [t["z"], t["n"]]
    if by != "identified" or not click or not click.get("points"):
        return dash.no_update
    pt = click["points"][0]
    try:
        nn, zz = int(round(pt["x"])), int(round(pt["y"]))
    except (KeyError, TypeError, ValueError):
        return dash.no_update
    if TABLE[(TABLE["Z"] == zz) & (TABLE["N"] == nn) & (TABLE["state"] == "g")].empty:
        return dash.no_update
    return [zz, nn]


@app.callback(Output("chart", "figure", allow_duplicate=True), Input("id-sel", "data"),
              State("by", "value"), prevent_initial_call=True)
def _id_outline(sel, by):
    """Move the selection circle (trace 0) without redrawing the chart."""
    t = selection_trace(sel if by == "identified" else None)
    p = Patch()
    p["data"][0]["x"] = list(t.x or [])
    p["data"][0]["y"] = list(t.y or [])
    return p


def _gs_row(zz, nn):
    r = TABLE[(TABLE["Z"] == zz) & (TABLE["N"] == nn) & (TABLE["state"] == "g")]
    return None if r.empty else r.iloc[0]


def _peak_num(p, key, fmt):
    try:
        return format(float(p[key]), fmt)
    except (KeyError, TypeError, ValueError):
        return "–"


def _peaks_table(peaks):
    """The spectra / peaks an own entry was sent from (Theia's 'Send to PID Plot');
    the rest of the saved details are in the row's tooltip."""
    head = html.Tr([html.Th(x) for x in ("Spectrum", "Peak (Hz)", "Δ (Hz)", "SNR")])
    body = []
    for p in peaks:
        if not isinstance(p, dict):
            continue
        tip = "\n".join([f"Database: {os.path.basename(str(p.get('database', '')))}",
                          f"Predicted: {_peak_num(p, 'sim_freq', '.1f')} Hz",
                          f"Power: {_peak_num(p, 'power', '.4g')}",
                          f"Kind: {p.get('kind', '–')}",
                          f"Sent: {str(p.get('sent', ''))[:16].replace('T', ' ')}"])
        body.append(html.Tr([html.Td(str(p.get("spectrum", "?")), className="spec"),
                             html.Td(_peak_num(p, "peak_freq", ".1f")),
                             html.Td(_peak_num(p, "delta_hz", "+.1f")),
                             html.Td(_peak_num(p, "snr", ".1f"))], title=tip))
    n = len(body)
    return html.Div([html.Div(f"Sent From Theia ({n} peak{'s' if n != 1 else ''})", className="src"),
                     html.Table([html.Thead(head), html.Tbody(body)], className="peaks")])


def _entry_card(e):
    st = "confident" if e["status"] == "confident" else "unsure"
    body = [html.Span(ion_name(e), className="ion"),
            html.Span(f"h = {e['harmonic']} · {st}", className="st")]
    out = [html.Div(body)]
    if e.get("isomer") == NEW_ISOMER:
        out.append(html.Div("New isomer" + (": " + new_isomer_text(e) if new_isomer_text(e) else
                                            " (energy and half-life not given yet)"), className="newiso"))
    elif is_first_obs(e):
        out.append(html.Div("First observation (in NUBASE, not seen before)", className="newiso"))
    if e.get("alts"):
        txt = "Alternatives: " + ", ".join(alt_text(a, e) for a in e["alts"])
        out.append(html.Div(txt, className="alts"))
    if (e.get("notes") or "").strip():
        out.append(html.Div(e["notes"], className="notes"))
    if e.get("peaks"):
        out.append(_peaks_table(e["peaks"]))
    if e.get("source"):
        out.append(html.Div(f"Theia list: {os.path.basename(e['source'])} · {e.get('peaks', '')}",
                            className="src"))
        out.append(html.Div(html.Button("Edit", id={"type": "idedit", "id": e["id"]}, className="btn",
                                        n_clicks=0, title="Add alternatives / notes (the list itself "
                                                          "and the status from it stay as they are)"),
                            className="btns"))
    else:
        if e.get("updated"):
            out.append(html.Div(f"updated {e['updated'][:16].replace('T', ' ')}", className="src"))
        out.append(html.Div([
            html.Button("Edit", id={"type": "idedit", "id": e["id"]}, className="btn", n_clicks=0),
            dcc.ConfirmDialogProvider(
                html.Button("Delete", className="btn danger"), id={"type": "iddel", "id": e["id"]},
                message=f"Delete the identification {ion_name(e)} h{e['harmonic']}?"),
        ], className="btns"))
    return html.Div(out, className=f"entry {st}")


@app.callback(
    Output("id-sel-title", "children"), Output("id-entries", "children"),
    Output("id-form", "style"), Output("id-iso", "options"),
    Output("id-all", "children"), Output("id-count", "children"),
    Output("id-searched", "value"), Output("id-searched-box", "style"),
    Input("id-sel", "data"), Input("id-ver", "data"),
)
def _id_panel(sel, _ver):
    entries = all_entries()
    cells = entries_by_cell(entries)
    own = sum(1 for e in entries if not e.get("source"))
    srch = searched_cells()
    count = (f"{len(cells)} nuclides · {own} own + {len(entries) - own} from Theia lists"
             + (f" · {len(srch)} searched, not identified" if srch else ""))
    # the list of all identified / searched nuclides (click = select)
    allrows = []
    for (zz, nn) in sorted(set(cells) | srch):
        es = cells.get((zz, nn), [])
        r = _gs_row(zz, nn)
        nm = r["name"] if r is not None else f"Z{zz} N{nn}"
        if es:
            txt = f"{'✓' if cell_status(es) == 'confident' else '?'} {nm}: " + \
                ", ".join(f"{ion_name(e)} h{e['harmonic']}" for e in es) + \
                ("  (also marked searched)" if (zz, nn) in srch else "")
        else:
            txt = f"✗ {nm}: searched, not identified"
        allrows.append(html.Button(txt, id={"type": "idgo", "z": zz, "n": nn}, className="btn", n_clicks=0))
    if not allrows:
        allrows = [html.Div("Nothing identified yet.", className="hint")]
    if not sel:
        return ([html.Span("Click a square to select a nuclide", className="hint")], [],
                {"display": "none"}, [{"label": "ground state", "value": "g"}], allrows, count,
                [], {"display": "none"})
    zz, nn = sel
    r = _gs_row(zz, nn)
    title = [r["name"] if r is not None else f"Z = {zz}, N = {nn}",
             html.Span(f"  Z = {zz}, N = {nn}")]
    isos = [{"label": "ground state", "value": "g"}] + [
        {"label": f"{st} (E_x {x} keV)" if str(x) not in ("", "nan") else st, "value": st}
        for st, x in TABLE[(TABLE["Z"] == zz) & (TABLE["N"] == nn) & ~TABLE["state"].isin(["g", "i", "j"])]
        [["state", "E_x"]].itertuples(index=False)]
    isos.append({"label": "New isomer (not in NUBASE)", "value": NEW_ISOMER})
    es = cells.get((zz, nn), [])
    cards = [_entry_card(e) for e in es] or [html.Div("Not identified yet – add it below.", className="hint")]
    return title, cards, {}, isos, allrows, count, (["yes"] if (zz, nn) in srch else []), {}


@app.callback(
    Output("id-ver", "data", allow_duplicate=True), Output("id-msg", "children", allow_duplicate=True),
    Input("id-searched", "value"), State("id-sel", "data"), State("id-ver", "data"),
    prevent_initial_call=True,
)
def _id_searched(value, sel, ver):
    """'Searched but not identified' box of the selected nuclide: saved at once.
    (Setting the box when a nuclide is selected changes nothing, so nothing is saved.)"""
    if not sel:
        return dash.no_update, dash.no_update
    zz, nn = int(sel[0]), int(sel[1])
    want = bool(value)
    d = load_ids()
    have = (zz, nn) in searched_cells(d)
    if want == have:
        return dash.no_update, dash.no_update
    r = _gs_row(zz, nn)
    nm = r["name"] if r is not None else f"Z{zz} N{nn}"
    if want:
        d["searched"].append({"Z": zz, "N": nn, "updated": datetime.datetime.now().isoformat(timespec="seconds")})
        msg = f"{nm} marked as searched but not identified."
    else:
        d["searched"] = [x for x in d["searched"] if (int(x["Z"]), int(x["N"])) != (zz, nn)]
        msg = f"{nm}: 'searched but not identified' removed."
    save_ids(d)
    return (ver or 0) + 1, msg


@app.callback(Output("id-new-box", "style"), Output("id-first-box", "style"), Input("id-iso", "value"))
def _id_new_box(iso):
    hide = {"display": "none"}
    return ({} if iso == NEW_ISOMER else hide), ({} if iso not in (None, "g", NEW_ISOMER) else hide)


EDIT_OUTPUTS = ["ver", "editing", "iso", "charge", "harm", "status", "notes",
                "new_ex", "new_ex_unc", "new_t", "new_t_unc", "new_t_unit", "alts", "first_obs",
                "msg", "save_label", "cancel_style", "lock_iso", "lock_charge", "lock_harm", "status_opts"]
STATUS_OPTS = [{"label": "Confident", "value": "confident"}, {"label": "Unsure", "value": "unsure"}]
LOCKED = dict(lock_iso=True, lock_charge=True, lock_harm=True,
              status_opts=[dict(o, disabled=True) for o in STATUS_OPTS])
UNLOCKED = dict(lock_iso=False, lock_charge=False, lock_harm=False, status_opts=STATUS_OPTS)


def _out(**kw):
    """The outputs of _id_edit in order; anything not given is left unchanged."""
    return tuple(kw.get(k, dash.no_update) for k in EDIT_OUTPUTS)


def _cleared(**kw):
    """Outputs that empty the form (the harmonic and status are kept: often the same)."""
    base = dict(editing=None, iso="g", charge="", notes="", alts="", first_obs=[], new_ex="", new_ex_unc="", new_t="",
                new_t_unc="", new_t_unit="s", save_label="Add", cancel_style={"display": "none"},
                **UNLOCKED)
    base.update(kw)
    return _out(**base)


def _opt_float(text, name):
    """Optional non-negative number from a text field: (value or None, error or None)."""
    t = str(text or "").strip()
    if not t:
        return None, None
    try:
        v = float(t)
    except ValueError:
        return None, f"⚠ {name}: can't read '{t}' (a number, or leave it empty)."
    if v < 0 or v != v:
        return None, f"⚠ {name}: must be ≥ 0."
    return v, None


def _str(v):
    return "" if v is None else f"{v:g}"


@app.callback(
    Output("id-ver", "data"), Output("id-editing", "data"),
    Output("id-iso", "value"), Output("id-charge", "value"), Output("id-harm", "value"),
    Output("id-status", "value"), Output("id-notes", "value"),
    Output("id-new-ex", "value"), Output("id-new-ex-unc", "value"),
    Output("id-new-t", "value"), Output("id-new-t-unc", "value"), Output("id-new-t-unit", "value"),
    Output("id-alts", "value"), Output("id-first-obs", "value"),
    Output("id-msg", "children"), Output("id-save", "children"), Output("id-cancel", "style"),
    Output("id-iso", "disabled"), Output("id-charge", "disabled"), Output("id-harm", "disabled"),
    Output("id-status", "options"),
    Input("id-save", "n_clicks"), Input("id-cancel", "n_clicks"),
    Input({"type": "idedit", "id": ALL}, "n_clicks"),
    Input({"type": "iddel", "id": ALL}, "submit_n_clicks"),
    Input("id-sel", "data"),
    State("id-iso", "value"), State("id-charge", "value"), State("id-harm", "value"),
    State("id-status", "value"), State("id-notes", "value"),
    State("id-new-ex", "value"), State("id-new-ex-unc", "value"),
    State("id-new-t", "value"), State("id-new-t-unc", "value"), State("id-new-t-unit", "value"),
    State("id-alts", "value"), State("id-first-obs", "value"),
    State("id-editing", "data"), State("id-ver", "data"),
    prevent_initial_call=True,
)
def _id_edit(_save, _cancel, _edit, _del, sel, iso, charge, harm, status, notes,
             new_ex, new_ex_unc, new_t, new_t_unc, new_t_unit, alts_text, first_obs, editing, ver):
    """Add / save / edit / delete an identification of the selected nuclide."""
    t = ctx.triggered_id
    ver = ver or 0
    if t == "id-sel" or t == "id-cancel":
        return _cleared(msg="")
    if isinstance(t, dict):
        if not (ctx.triggered and ctx.triggered[0]["value"]):
            return _out()
        d = load_ids()
        e = next((x for x in d["entries"] if x.get("id") == t["id"]), None)
        if e is None and str(t["id"]).startswith("theia:") and t["type"] == "idedit":
            # a Theia-list ion: only its alternatives and notes can be edited here
            e = next((x for x in all_entries(d) if x.get("id") == t["id"]), None)
            if e is None:
                return _out(msg="⚠ that list entry is no longer shown")
            return _out(editing=e["id"], iso=e.get("isomer", "g"), charge=str(e["charge"]),
                        harm=str(e["harmonic"]), status=e["status"], notes=e.get("notes", ""),
                        alts=alts_input_text(e), first_obs=["yes"] if is_first_obs(e) else [],
                        save_label="Save Changes", cancel_style={},
                        msg=f"Editing {ion_name(e)} h{e['harmonic']} from a Theia list: only its "
                            "alternatives, notes and first-observation flag are saved here "
                            "(the rest comes from the list).",
                        **LOCKED)
        if e is None:
            return _out(msg="⚠ that entry no longer exists")
        if t["type"] == "iddel":
            d["entries"] = [x for x in d["entries"] if x.get("id") != t["id"]]
            save_ids(d)
            return _cleared(ver=ver + 1, msg=f"Deleted {ion_name(e)} h{e['harmonic']}.")
        return _out(editing=e["id"], iso=e.get("isomer", "g"), charge=str(e["charge"]),
                    harm=str(e["harmonic"]), status=e["status"], notes=e.get("notes", ""),
                    new_ex=_str(e.get("new_ex")), new_ex_unc=_str(e.get("new_ex_unc")),
                    new_t=_str(e.get("new_t")), new_t_unc=_str(e.get("new_t_unc")),
                    new_t_unit=e.get("new_t_unit") or "s", alts=alts_input_text(e),
                    first_obs=["yes"] if is_first_obs(e) else [],
                    msg=f"Editing {ion_name(e)} h{e['harmonic']}", save_label="Save Changes",
                    cancel_style={}, **UNLOCKED)
    # Save a Theia-list ion's add-ons (alternatives, notes)
    if editing and str(editing).startswith("theia:"):
        d = load_ids()
        e = next((x for x in all_entries(d) if x.get("id") == editing), None)
        if e is None:
            return _cleared(msg="⚠ that list entry is no longer shown")
        alts, err = parse_alts(alts_text)
        if err:
            return _out(msg=f"⚠ Alternative identifications: {err}.")
        if any(a["Z"] == e["Z"] and a["N"] == e["N"] and a["isomer"] == e.get("isomer", "g")
               and a["charge"] == e["charge"] and a["harmonic"] in (None, e["harmonic"]) for a in alts):
            return _out(msg="⚠ An alternative can't be the identification itself.")
        note = (notes or "").strip()
        fo = bool(first_obs) and e.get("isomer", "g") not in ("g", NEW_ISOMER)
        if alts or note or fo:
            d["list_addons"][editing] = {"alts": alts, "notes": note, "first_obs": fo,
                                         "updated": datetime.datetime.now().isoformat(timespec="seconds")}
        else:
            d["list_addons"].pop(editing, None)
        save_ids(d)
        return _cleared(ver=ver + 1, msg=f"Saved {ion_name(e)} h{e['harmonic']} (Theia list).")
    # Add / Save changes
    if not sel:
        return _out(msg="Select a nuclide first (click its square).")
    zz, nn = sel
    r = _gs_row(zz, nn)
    qs, err = parse_int_list(charge, 1, zz)
    if err:
        return _out(msg=f"⚠ Charge state q: {err} (whole numbers from 1 to {zz}).")
    hs, err = parse_int_list(harm, 1, None)
    if err:
        return _out(msg=f"⚠ Harmonic: {err} (whole numbers ≥ 1).")
    if editing and (len(qs) > 1 or len(hs) > 1):
        return _out(msg="⚠ An edited entry has one charge state and one harmonic – "
                        "add the others as new entries.")
    iso = iso or "g"
    newvals = {}
    if iso == NEW_ISOMER:
        for key, text, name in [("new_ex", new_ex, "Energy"), ("new_ex_unc", new_ex_unc, "Energy ±"),
                                ("new_t", new_t, "Half-life"), ("new_t_unc", new_t_unc, "Half-life ±")]:
            v, err = _opt_float(text, name)
            if err:
                return _out(msg=err)
            newvals[key] = v
        newvals["new_t_unit"] = new_t_unit if new_t_unit in T_UNITS else "s"
    alts, err = parse_alts(alts_text)          # confident and unsure entries alike
    if err:
        return _out(msg=f"⚠ Alternative identifications: {err}.")
    if any(a["Z"] == zz and a["N"] == nn and a["isomer"] == iso and a["charge"] in qs
           and (a["harmonic"] is None or a["harmonic"] in hs) for a in alts):
        return _out(msg="⚠ An alternative can't be the identification itself.")
    d = load_ids()
    now = datetime.datetime.now().isoformat(timespec="seconds")
    base = {"Z": zz, "N": nn, "A": zz + nn, "sym": r["sym"] if r is not None else SYMBOLS.get(zz, "?"),
            "isomer": iso, "status": "unsure" if status == "unsure" else "confident",
            "notes": (notes or "").strip(), "updated": now, **newvals}
    if alts is not None:
        base["alts"] = alts
    if first_obs and iso not in ("g", NEW_ISOMER):
        base["first_obs"] = True

    def clash(q, h):
        # a new isomer is told apart from other new isomers of the nuclide by its energy
        return next((x for x in d["entries"] if x.get("id") != editing and x["Z"] == zz and x["N"] == nn
                     and x.get("isomer", "g") == iso and x["charge"] == q and x["harmonic"] == h
                     and (iso != NEW_ISOMER or x.get("new_ex") == newvals.get("new_ex"))), None)

    old = next((x for x in d["entries"] if x.get("id") == editing), None) if editing else None
    if old is not None:
        q, h = qs[0], hs[0]
        c = clash(q, h)
        if c:
            return _out(msg=f"⚠ {ion_name(c)} h{h} is already in the list – edit that one.")
        for k in NEW_FIELDS + ["new_t_unit", "first_obs"]:   # no stale values from another state
            old.pop(k, None)
        old.update(base, charge=q, harmonic=h)
        msg = f"Saved {ion_name(old)} h{h}."
    else:
        # one entry per (charge state, harmonic) combination; existing ones are skipped
        added, skipped = [], []
        for q in qs:
            for h in hs:
                e = dict(base, charge=q, harmonic=h)
                if clash(q, h):
                    skipped.append(f"{ion_name(e)} h{h}")
                    continue
                e["id"] = uuid.uuid4().hex[:10]
                d["entries"].append(e)
                added.append(f"{ion_name(e)} h{h}")
        if not added:
            return _out(msg="⚠ Already in the list: " + ", ".join(skipped) + " – edit those.")
        msg = f"Added {len(added)}: " + ", ".join(added) + "." + \
            (f" Skipped (already in the list): {', '.join(skipped)}." if skipped else "")
    save_ids(d)
    return _cleared(ver=ver + 1, msg=msg)


@app.callback(
    Output("id-lists", "options"), Output("id-lists-summary", "children"),
    Output("id-lists-empty", "children"),
    Input("id-lists-tick", "n_intervals"), Input("id-lists-box", "open"),
    State("by", "value"), State("id-lists", "options"),
    prevent_initial_call=True,
)
def _id_lists_refresh(_n, _open, by, current):
    """Re-read Theia's confirmed lists (a list saved in Theia shows up here
    without reloading the page).  Only while the Identified ions panel is shown,
    and only sends anything when the set of lists changed."""
    nu = dash.no_update
    if by != "identified":
        return nu, nu, nu
    files = confirmed_files()
    opts = [{"label": lab, "value": n} for n, lab in files]
    if opts == (current or []):
        return nu, nu, nu
    return (opts, f"Theia Confirmed Lists ({len(files)})",
            "" if files else "No confirmed lists in outputs/confirmed.")


@app.callback(
    Output("ids-mtime", "data"), Output("id-ver", "data", allow_duplicate=True),
    Input("id-lists-tick", "n_intervals"),
    State("ids-mtime", "data"), State("id-ver", "data"),
    prevent_initial_call=True,
)
def _ids_changed_outside(_n, seen, ver):
    """segre_identified.json changed by another tool (e.g. Theia's 'Send to
    PID plot'): redraw the chart and the panel.  This page's own saves already
    redraw, so they are skipped."""
    nu = dash.no_update
    m = _ids_mtime()
    if m == seen:
        return nu, nu
    if m == _OWN_MTIME[0]:
        return m, nu
    return m, (ver or 0) + 1


@app.callback(
    Output("id-ver", "data", allow_duplicate=True), Output("id-msg", "children", allow_duplicate=True),
    Input("id-lists", "value"), State("id-ver", "data"),
    prevent_initial_call=True,
)
def _id_lists(chosen, ver):
    """Ticking / unticking a Theia list loads / removes it at once."""
    d = load_ids()
    chosen = list(chosen or [])
    if chosen == d["confirmed_lists"]:
        return dash.no_update, dash.no_update
    d["confirmed_lists"] = chosen
    save_ids(d)
    n = sum(len(confirmed_entries(x)) for x in d["confirmed_lists"])
    return (ver or 0) + 1, f"{len(d['confirmed_lists'])} Theia list(s) shown ({n} ion/harmonic entries)."


# Page hooks, set up once per graph: the canvas with the squares (CANVAS_JS),
# the hover distance, the counts box under the legend, the enlarged legend
# symbols and the alternative-identification arrows.  The hover distance and
# the remembered view are updated only when the view is still (0.4 s after the
# last wheel step, never while a mouse button is held): a relayout during a
# wheel zoom throws Plotly's preview away (the zoom pulses).
app.clientside_callback(
    r"""
    function(_fig) {
        setTimeout(function() {
            var gd = document.querySelector('#chart .js-plotly-plot');
            if (!gd) return;
            if (window.segreCanvas) window.segreCanvas.install(gd);   // squares (CANVAS_JS)
            if (!gd._segreHook) {
                gd._segreHook = true;
                var timer = null, lastWheel = 0, mouseDown = false, QUIET = 400;
                var update = function() {
                    if (!gd._fullLayout || !gd._fullLayout.yaxis || !gd.data || !gd.data.length) return;
                    var ya = gd._fullLayout.yaxis, r = ya.range;
                    var px = ya._length / Math.abs(r[1] - r[0]);       // one square, in pixels
                    var jobs = [], relayoutHD = null;
                    // WebGL hover finds the nearest marker centre within hoverdistance
                    // pixels; the nearest centre is the square under the mouse, so a
                    // radius of ~0.6 square covers the whole square
                    var hd = Math.max(2, Math.round(px * 0.6));
                    if (gd._fullLayout.hoverdistance !== hd) relayoutHD = hd;
                    // remember the view for the next redraw (other colouring, state, overlays)
                    var cv = {x: gd._fullLayout.xaxis.range.map(Number), y: r.map(Number)};
                    var cvKey = JSON.stringify(cv);
                    if (cvKey !== gd._segreView) {
                        gd._segreView = cvKey;
                        window.dash_clientside.set_props('cur-view', {data: cv});
                    }
                    var sumFix = summaryShift();
                    if (!jobs.length && relayoutHD === null && !sumFix) return;
                    gd._segreBusy = true;
                    var p = Promise.resolve();
                    if (relayoutHD !== null)
                        p = p.then(function() { return Plotly.relayout(gd, {hoverdistance: relayoutHD}); });
                    if (sumFix)
                        p = p.then(function() { return Plotly.relayout(gd, sumFix); });
                    jobs.forEach(function(j) { p = p.then(function() { return Plotly.restyle(gd, j[0], j[1]); }); });
                    p.then(function() { gd._segreBusy = false; }, function() { gd._segreBusy = false; });
                };
                // Identified ions: the counts box ("idsummary" annotation) sits just under the
                // legend.  Both are anchored at the same paper y; the box is moved down by the
                // legend's height (known only once drawn) through its yshift, so it stays
                // under the legend at any window size.  Returns the relayout, or null if in place.
                // Both boxes also get the same width, the wider of the two: the counts box
                // through its 'width' (text width; its frame is width + 2 x borderpad + border),
                // the legend by setting the width of its background/frame rect (Plotly has no
                // width setting for a vertical legend: entrywidth only works for horizontal ones).
                // Natural widths (as Plotly draws them) are kept in gd._segreSum, reset per figure.
                var sumIndex = function() {
                    var anns = (gd.layout && gd.layout.annotations) || [], i = -1;
                    anns.forEach(function(a, k) { if (a.name === 'idsummary') i = k; });
                    return i;
                };
                var sumWidths = function() {
                    var i = sumIndex(), S = gd._segreSum || (gd._segreSum = {});
                    if (i < 0) return null;
                    var leg = gd.querySelector('g.legend rect.bg');
                    var box = gd.querySelector('g.annotation[data-index="' + i + '"] rect.bg');
                    if (!leg || !box) return null;
                    var lw = parseFloat(leg.getAttribute('width'));
                    if (isFinite(lw) && lw !== S.W) S.legNat = lw;          // drawn by Plotly
                    if (gd.layout.annotations[i].width == null) S.boxNat = parseFloat(box.getAttribute('width'));
                    if (!(S.legNat > 0) || !(S.boxNat > 0)) return null;
                    S.W = Math.max(S.legNat, S.boxNat);
                    return {i: i, W: S.W, leg: leg, boxNat: S.boxNat};
                };
                // legend symbols enlarged (Plotly caps legend markers at 16 px): a scale after
                // Plotly's own translate; put back whenever Plotly redraws them
                var LEG_SCALE = ' scale(%s)';
                var fixLegend = function() {
                    gd.querySelectorAll('g.legend .legendpoints path.scatterpts').forEach(function(p) {
                        var t = p.getAttribute('transform') || '';
                        if (t.indexOf('scale(') < 0) p.setAttribute('transform', t + LEG_SCALE);
                    });
                    var s = sumWidths();
                    if (s && parseFloat(s.leg.getAttribute('width')) !== s.W) s.leg.setAttribute('width', s.W);
                };
                var summaryShift = function() {
                    var i = sumIndex(), fix = {};
                    var bg = gd.querySelector('g.legend rect.bg');
                    if (i >= 0) {
                        var a = gd.layout.annotations[i];
                        var h = bg ? parseFloat(bg.getAttribute('height')) : NaN;
                        if (!isFinite(h) || h <= 0) h = ((gd._fullLayout.legend || {})._height) || 0;
                        if (h) {
                            var want = -Math.round(h + %d);
                            if (Math.abs((a.yshift || 0) - want) >= 1) fix['annotations[' + i + '].yshift'] = want;
                        }
                        var PAD = %d, S = gd._segreSum || (gd._segreSum = {});
                        var s = sumWidths();
                        if (s && s.boxNat < s.W) {
                            var tw = s.W - 2 * PAD - 1;
                            if (a.width == null || Math.abs(a.width - tw) >= 1) fix['annotations[' + i + '].width'] = tw;
                        }
                        // counts box stretched down to the bottom of the window, EDGE px above it
                        // (27 Nov, Zac), its font as big as fits: limited by that height and by the
                        // legend's width (the box never gets wider than the legend), at least MINF px.
                        // Each count (layout.meta.summary: [label, bold value, rest]) goes on one
                        // line where it fits that width, else label / indented value on two lines;
                        // the font is chosen first (biggest that fits with the fewest lines), then
                        // the one-line counts at that size (Zac).  Text widths from a canvas at
                        // 100 px, scaled, calibrated against Plotly's own drawing of the two-line
                        // text (read while height / width are unset, kept per figure in
                        // gd._segreSum).  'height' is the text height (frame = + 2 x pad + border).
                        var bx = gd.querySelector('g.annotation[data-index="' + i + '"] rect.bg');
                        if (a.height == null && bx) {
                            S.boxNatH = parseFloat(bx.getAttribute('height')) - 2 * PAD - 2;
                            S.boxFont = (a.font && a.font.size) || 15;       // the size it was measured at
                        }
                        var L0 = gd._fullLayout, ys = fix['annotations[' + i + '].yshift'], MINF = 9;
                        var BOT = %d, items = ((gd.layout.meta || {}).summary) || [];
                        if (ys == null) ys = a.yshift || 0;
                        if (L0 && L0._size && L0.height > 0 && S.boxNatH > 0 && items.length
                                && S.boxNat > 0 && S.legNat > 0) {
                            if (!S.unit) {               // widths at 1 px font: [one line, two lines]
                                var cv = S.cv || (S.cv = document.createElement('canvas')).getContext('2d');
                                var fam = (L0.font && L0.font.family) || 'sans-serif';
                                var ind = gd.layout.meta.summary_indent || '';
                                var mw = function(t, b) { cv.font = (b ? 'bold ' : '') + '100px ' + fam;
                                                          return cv.measureText(t).width / 100; };
                                S.unit = items.map(function(it) {
                                    var v = mw(it[1], true) + mw(it[2]);
                                    return [mw(it[0] + ' ') + v, Math.max(mw(it[0]), mw(ind) + v)];
                                });
                                var two = Math.max.apply(null, S.unit.map(function(u) { return u[1]; }));
                                S.k = (S.boxNat - 2 * PAD - 2) / (S.boxFont * two);   // canvas -> Plotly
                                S.lh = S.boxNatH / (2 * items.length * S.boxFont);    // line height / font
                            }
                            var top = L0._size.t + (1 - a.y) * L0._size.h - ys;
                            var avail = L0.height - BOT - top - 2 * PAD - 2;
                            var maxW = 0.97 * (S.legNat - 2 * PAD - 2);
                            var layout = function(f) {          // [one-line flags, lines] or null
                                var one = [], n = 0;
                                for (var j = 0; j < S.unit.length; j++) {
                                    if (S.unit[j][1] * S.k * f > maxW) return null;
                                    one.push(S.unit[j][0] * S.k * f <= maxW);
                                    n += one[j] ? 1 : 2;
                                }
                                return n * S.lh * f <= avail ? [one, n] : null;
                            };
                            var fs = Math.floor(Math.min(avail / (items.length * S.lh),
                                                         maxW / (S.k * Math.max.apply(null,
                                                             S.unit.map(function(u) { return u[1]; })))) * 10) / 10;
                            var lay = null;
                            for (; fs > MINF; fs = Math.round((fs - 0.1) * 10) / 10)
                                if ((lay = layout(fs))) break;
                            if (!lay) { fs = MINF; lay = [S.unit.map(function(u) { return u[0] * S.k * MINF <= maxW; }), 0]; }
                            var ind2 = gd.layout.meta.summary_indent || '', lines = [], nl = 0;
                            items.forEach(function(it, j) {
                                var v = '<b>' + it[1] + '</b>' + it[2];
                                if (lay[0][j]) { lines.push(it[0] + ' ' + v); nl += 1; }
                                else { lines.push(it[0], ind2 + v); nl += 2; }
                            });
                            var txt = lines.join('<br>');
                            if (a.text !== txt) fix['annotations[' + i + '].text'] = txt;
                            var th = Math.round(Math.max(nl * S.lh * fs, avail));
                            if (a.height == null || Math.abs(a.height - th) >= 1) fix['annotations[' + i + '].height'] = th;
                            if (Math.abs(((a.font && a.font.size) || S.boxFont) - fs) >= 0.1)
                                fix['annotations[' + i + '].font.size'] = fs;
                        }
                    }
                    fixLegend();
                    // legend (and the counts box under it) in the blank space left of the plot:
                    // legend at EDGE px from the figure's left edge; the x axis starts far enough
                    // right that the y-axis title (in the left margin) clears the legend by GAP.
                    // The plot fills the rest (xaxis constrain 'range': square cells are kept by
                    // showing more N / Z, not by shrinking the plot).
                    var EDGE = %d, GAP = %d, MAXD = %s;
                    var L = gd._fullLayout;
                    if (L && L.width > 0 && L._size && L._size.w > 0 && gd.layout.legend) {
                        var lx = (EDGE - L._size.l) / L._size.w;
                        if (Math.abs((gd.layout.legend.x || 0) - lx) > 1e-4) fix['legend.x'] = lx;
                        var lw = bg ? parseFloat(bg.getAttribute('width')) : 0;
                        var bb = i >= 0 ? gd.querySelector('g.annotation[data-index="' + i + '"] rect.bg') : null;
                        if (bb) lw = Math.max(lw || 0, parseFloat(bb.getAttribute('width')) || 0);
                        var d = lw > 0 ? Math.min(MAXD, (EDGE + lw + GAP) / L._size.w) : 0;
                        d = Math.round(d * 1e4) / 1e4;
                        // compared with the domain last asked for, not gd.layout.xaxis.domain:
                        // Plotly writes the constrained (square-cell) domain back into the layout,
                        // which changes with every zoom; re-setting it each time made the plot
                        // stutter and shrink/drift while zooming
                        if (gd._segreDomain == null || Math.abs(gd._segreDomain - d) > 0.002) {
                            fix['xaxis.domain'] = [d, 1];
                            gd._segreDomain = d;
                        }
                        if (i >= 0) {                   // counts box: same left edge as the legend
                            var xs = Math.round(EDGE - L._size.l);
                            if (gd.layout.annotations[i].xshift !== xs) fix['annotations[' + i + '].xshift'] = xs;
                        }
                    }
                    return Object.keys(fix).length ? fix : null;
                };
                // Plotly redraws the legend (back to its own width / symbol size) on some updates:
                // put ours back
                new MutationObserver(fixLegend).observe(gd, {subtree: true, childList: true, attributes: true,
                                                             attributeFilter: ['width', 'transform']});
                fixLegend();
                var placeSummary = function() {
                    var fix = summaryShift();
                    if (!fix) return;
                    gd._segreBusy = true;
                    Plotly.relayout(gd, fix).then(function() { gd._segreBusy = false; },
                                                  function() { gd._segreBusy = false; });
                };
                gd._segrePlaceSummary = placeSummary;
                var soon = function() {
                    clearTimeout(timer);
                    timer = setTimeout(function run() {
                        if (mouseDown || Date.now() - lastWheel < QUIET) {
                            timer = setTimeout(run, QUIET);
                            return;
                        }
                        update();
                    }, QUIET);
                };
                gd.addEventListener('wheel', function() { lastWheel = Date.now(); soon(); },
                                    {capture: true, passive: true});
                gd.addEventListener('mousedown', function() { mouseDown = true; }, true);
                window.addEventListener('mouseup', function() { if (mouseDown) { mouseDown = false; soon(); } });
                gd.on('plotly_relayout', function() { if (!gd._segreBusy) soon(); clearAlt(); });
                // Identified ions: hovering an uncertain identification (or one of its
                // alternatives) draws curved double arrows between the two nuclides.
                // Drawn in an SVG overlay, not by Plotly, so the chart is not redrawn.
                var NS = 'http://www.w3.org/2000/svg', altSvg = null;
                var clearAlt = function() { if (altSvg) altSvg.innerHTML = ''; altTargets = null; };
                var mk = function(tag, attrs, parent) {
                    var el = document.createElementNS(NS, tag);
                    for (var k in attrs) el.setAttribute(k, attrs[k]);
                    if (parent) parent.appendChild(el);
                    return el;
                };
                // rectangles (overlay px) that the lines and their labels keep clear of:
                // Plotly's hover labels
                var avoidRects = function(origin) {
                    var out = [], hl = L0().hoverlayer;
                    if (!hl) return out;
                    hl.querySelectorAll('g.hovertext').forEach(function(g) {
                        var r = g.getBoundingClientRect();
                        if (r.width) out.push([r.left - origin.left - 6, r.top - origin.top - 6,
                                               r.right - origin.left + 6, r.bottom - origin.top + 6]);
                    });
                    return out;
                };
                var L0 = function() {
                    var L = gd._fullLayout;
                    return {hoverlayer: L && L._hoverlayer && L._hoverlayer.node()};
                };
                var inRects = function(x, y, rects) {
                    for (var i = 0; i < rects.length; i++) {
                        var r = rects[i];
                        if (x > r[0] && x < r[2] && y > r[1] && y < r[3]) return true;
                    }
                    return false;
                };
                var boxHits = function(b, rects) {
                    for (var i = 0; i < rects.length; i++) {
                        var r = rects[i];
                        if (b[0] < r[2] && b[2] > r[0] && b[1] < r[3] && b[3] > r[1]) return true;
                    }
                    return false;
                };
                var bez = function(p0, c1, c2, p1, t) {
                    var u = 1 - t;
                    return [u*u*u*p0[0] + 3*u*u*t*c1[0] + 3*u*t*t*c2[0] + t*t*t*p1[0],
                            u*u*u*p0[1] + 3*u*u*t*c1[1] + 3*u*t*t*c2[1] + t*t*t*p1[1]];
                };
                // Plotly's hover label must not cover the alternative's square: if it does,
                // it is moved beside the hovered square (right, left, above or below, the
                // first spot clear of every alternative square and of the hovered square).
                // Plotly redraws the label on every mouse move, so an observer puts it back.
                var altTargets = null;          // {hov: [x0,y0,x1,y1], far: [[...], ...]} in overlay px
                var ovl = function(a, b) {
                    var w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
                    var h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
                    return (w > 0 && h > 0) ? w * h : 0;
                };
                var moveLabel = function() {
                    if (!altTargets) return;
                    var hl = L0().hoverlayer;
                    if (!hl) return;
                    var L = gd._fullLayout;
                    hl.querySelectorAll('g.hovertext').forEach(function(g) {
                        var mv = g._segreMoved, tr = g.getAttribute('transform') || '';
                        var path = g.querySelector('path');
                        if (!path) return;
                        if (mv && mv.t === tr && mv.d === path.getAttribute('d')) return;   // ours
                        var m = /translate\(\s*([-\d.e]+)[ ,]+([-\d.e]+)/.exec(tr);
                        if (!m) return;
                        var tx = +m[1], ty = +m[2];
                        // the box = union of the label's texts + Plotly's 3 px padding (the
                        // path also holds the arrow notch)
                        var bx = null;
                        g.querySelectorAll('text').forEach(function(t) {
                            var b = t.getBBox();
                            if (!b.width) return;
                            bx = bx ? [Math.min(bx[0], b.x), Math.min(bx[1], b.y),
                                       Math.max(bx[2], b.x + b.width), Math.max(bx[3], b.y + b.height)]
                                    : [b.x, b.y, b.x + b.width, b.y + b.height];
                        });
                        if (!bx) return;
                        bx = [bx[0] - 3, bx[1] - 3, bx[2] + 3, bx[3] + 3];
                        var w = bx[2] - bx[0], h = bx[3] - bx[1];
                        var now = [tx + bx[0], ty + bx[1], tx + bx[2], ty + bx[3]];
                        var far = altTargets.far, hov = altTargets.hov;
                        var hitsFar = function(r) {
                            var s = 0;
                            far.forEach(function(f) { s += ovl(r, f); });
                            return s;
                        };
                        if (!hitsFar(now)) return;        // Plotly's spot is fine
                        var cx = (hov[0] + hov[2]) / 2, cy = (hov[1] + hov[3]) / 2, gap = 6;
                        var xs = {right: hov[2] + gap, left: hov[0] - gap - w, mid: cx - w / 2};
                        var ys = {mid: cy - h / 2, top: hov[1], bot: hov[3] - h,
                                  above: hov[1] - gap - h, below: hov[3] + gap};
                        var cands = [[xs.right, ys.mid], [xs.left, ys.mid],
                                     [xs.right, ys.top], [xs.right, ys.bot],
                                     [xs.left, ys.top], [xs.left, ys.bot],
                                     [xs.mid, ys.above], [xs.mid, ys.below],
                                     [xs.right, ys.above], [xs.right, ys.below],
                                     [xs.left, ys.above], [xs.left, ys.below]];
                        var best = null;
                        cands.forEach(function(c, k) {
                            // keep it inside the figure
                            var x = Math.max(0, Math.min(c[0], L.width - w));
                            var y = Math.max(0, Math.min(c[1], L.height - h));
                            var r = [x, y, x + w, y + h];
                            var score = hitsFar(r) * 1e4 + ovl(r, hov) * 10 + k;
                            if (!best || score < best.score) best = {score: score, x: x, y: y};
                        });
                        var ntr = 'translate(' + (best.x - bx[0]) + ',' + (best.y - bx[1]) + ')';
                        // a plain box: the arrow notch would point nowhere
                        var nd = 'M' + bx[0] + ',' + bx[1] + 'H' + bx[2] + 'V' + bx[3] + 'H' + bx[0] + 'Z';
                        g._segreMoved = {t: ntr, d: nd};
                        path.setAttribute('d', nd);
                        g.setAttribute('transform', ntr);
                    });
                };
                var watchLabels = function() {
                    var hl = L0().hoverlayer;
                    if (!hl || hl._segreWatched) return;
                    hl._segreWatched = true;
                    new MutationObserver(moveLabel).observe(hl, {subtree: true, childList: true,
                        attributes: true, attributeFilter: ['transform', 'd']});
                };
                var drawAlt = function(ev) {
                    clearAlt();
                    var meta = (gd.layout && gd.layout.meta) || {}, links = meta.altlinks || {};
                    var pt = ((ev && ev.points) || []).filter(function(p) {
                        return p.data && p.data.name === 'hover'; })[0];
                    if (!pt) return;
                    var segs = links[Math.round(pt.y) + ',' + Math.round(pt.x)];
                    if (!segs || !segs.length) return;
                    var L = gd._fullLayout, xa = L.xaxis, ya = L.yaxis;
                    if (!altSvg) {
                        var host = gd.querySelector('.svg-container') || gd;
                        altSvg = mk('svg', {'class': 'segre-alt'});
                        altSvg.style.cssText = 'position:absolute;left:0;top:0;pointer-events:none;overflow:visible';
                        // between the plot and Plotly's top layer, so hover labels stay on top
                        var layers = host.querySelectorAll('svg.main-svg');
                        if (layers.length > 1) host.insertBefore(altSvg, layers[layers.length - 1]);
                        else host.appendChild(altSvg);
                    }
                    altSvg.setAttribute('width', L.width); altSvg.setAttribute('height', L.height);
                    var origin = altSvg.getBoundingClientRect();
                    // move Plotly's label off the alternatives' squares before routing round it
                    var sq0 = ya._length / Math.abs(ya.range[1] - ya.range[0]), hs = sq0 / 2;
                    var sqRect = function(n, z) {
                        var c = [xa._offset + xa.d2p(n), ya._offset + ya.d2p(z)];
                        return [c[0] - hs, c[1] - hs, c[0] + hs, c[1] + hs];
                    };
                    altTargets = {hov: sqRect(pt.x, pt.y), far: segs.map(function(sg) {
                        var mine = Math.round(sg[0]) === Math.round(pt.x) && Math.round(sg[1]) === Math.round(pt.y);
                        return mine ? sqRect(sg[2], sg[3]) : sqRect(sg[0], sg[1]);
                    })};
                    watchLabels();
                    moveLabel();
                    var avoid = avoidRects(origin);
                    var curvePts = [];                 // points of the curves drawn so far
                    var defs = mk('defs', {}, altSvg);
                    var m = mk('marker', {id: 'segreArrow', viewBox: '0 0 10 10', refX: '8', refY: '5',
                                          markerWidth: '4', markerHeight: '4',
                                          orient: 'auto-start-reverse', markerUnits: 'strokeWidth'}, defs);
                    mk('path', {d: 'M0,0 L10,5 L0,10 z', fill: '%s', stroke: '#ffffff', 'stroke-width': '1'}, m);
                    var sq = ya._length / Math.abs(ya.range[1] - ya.range[0]);     // one square in px
                    var px = function(n, z) { return [xa._offset + xa.d2p(n), ya._offset + ya.d2p(z)]; };
                    var hovered = px(pt.x, pt.y);
                    segs.forEach(function(sg) {
                        // always from the hovered square to the other end
                        var p0 = hovered, far = (Math.round(sg[0]) === Math.round(pt.x) &&
                                                 Math.round(sg[1]) === Math.round(pt.y)) ? px(sg[2], sg[3]) : px(sg[0], sg[1]);
                        var dx = far[0] - p0[0], dy = far[1] - p0[1], len = Math.sqrt(dx * dx + dy * dy);
                        if (len < 1) return;
                        // A symmetric arc: it leaves the hovered square at angle th to the
                        // straight line and comes back into the other one at the mirror angle,
                        // the arrowheads at the square edges.  Short links (neighbouring
                        // squares) leave steeply and reach well out, so the arc has room to
                        // swing out and curve back in instead of hugging the squares.
                        // Candidates (both sides, a few angles) in order of preference; the
                        // first that stays clear of the hover labels wins, shorter breaking ties.
                        var cut = Math.min(0.5 * sq, len / 3);
                        var ux = dx / len, uy = dy / len;
                        var short = len < 3.5 * sq;
                        var angles = short ? [65, 80, 50] : [32, 48, 65];
                        var reach = short ? Math.max(0.6 * len, 1.6 * sq) : Math.max(0.4 * len, 1.6 * sq);
                        var rot = function(vx, vy, deg) {
                            var r = deg * Math.PI / 180, c = Math.cos(r), s = Math.sin(r);
                            return [vx * c - vy * s, vx * s + vy * c];
                        };
                        var best = null, k = 0;
                        angles.forEach(function(th) {
                            [1, -1].forEach(function(side) {
                                var o = rot(ux, uy, side * th);          // out of the hovered square
                                var i = rot(-ux, -uy, -side * th);       // into the other one (mirror)
                                var a = [p0[0] + o[0] * cut, p0[1] + o[1] * cut];
                                var b = [far[0] + i[0] * cut, far[1] + i[1] * cut];
                                var c1 = [a[0] + o[0] * reach, a[1] + o[1] * reach];
                                var c2 = [b[0] + i[0] * reach, b[1] + i[1] * reach];
                                var hits = 0, length = 0, prev = a;
                                for (var n = 1; n <= 40; n++) {
                                    var q = bez(a, c1, c2, b, n / 40);
                                    if (inRects(q[0], q[1], avoid)) hits++;
                                    length += Math.hypot(q[0] - prev[0], q[1] - prev[1]); prev = q;
                                }
                                var score = hits * 1e6 + length * (1 + 0.08 * k);
                                k++;
                                if (!best || score < best.score) best = {score: score, a: a, c1: c1, c2: c2, b: b};
                            });
                        });
                        var d = 'M' + best.a[0] + ',' + best.a[1] + ' C' + best.c1[0] + ',' + best.c1[1] + ' ' +
                                best.c2[0] + ',' + best.c2[1] + ' ' + best.b[0] + ',' + best.b[1];
                        mk('path', {d: d, fill: 'none', stroke: '#ffffff', 'stroke-width': '7.5',
                                    'stroke-linecap': 'round'}, altSvg);
                        mk('path', {d: d, fill: 'none', stroke: '%s', 'stroke-width': '3.5',
                                    'marker-start': 'url(#segreArrow)', 'marker-end': 'url(#segreArrow)'}, altSvg);
                        // the line's label: on the curve, at the first spot clear of the hover labels
                        var text = 'Alternative Identification: ' + (sg[4] || []).join(', ');
                        var g = mk('g', {}, altSvg);
                        var t = mk('text', {'font-size': '15', 'font-family': 'sans-serif', 'font-weight': '600',
                                            fill: '%s'}, g);
                        t.textContent = text;
                        var w = t.getComputedTextLength ? t.getComputedTextLength() : text.length * 8.2, h = 21;
                        // Spots along the curve, each with boxes beside / above / below it.  A
                        // box must stay clear of the hover labels, earlier line labels, the
                        // hovered and alternative squares and the curves themselves; if none
                        // is, the one with the least overlap wins (earlier spots on ties).
                        var curve = [];
                        for (var n2 = 0; n2 <= 60; n2++) curve.push(bez(best.a, best.c1, best.c2, best.b, n2 / 60));
                        curvePts = curvePts.concat(curve);
                        var sqs = [altTargets.hov].concat(altTargets.far);
                        var bw = w + 12, spots = [0.5, 0.6, 0.4, 0.7, 0.3, 0.8, 0.2, 0.9, 0.1];
                        var offs = [[8, -h - 6], [8, 8], [-bw - 8, -h - 6], [-bw - 8, 8],
                                    [-bw / 2, -h - 10], [-bw / 2, 10]];
                        var placed = null, bestScore = Infinity, k2 = 0;
                        for (var j = 0; j < spots.length && bestScore > 0; j++) {
                            var q = bez(best.a, best.c1, best.c2, best.b, spots[j]);
                            for (var oi = 0; oi < offs.length; oi++, k2++) {
                                var o = offs[oi];
                                var box = [q[0] + o[0], q[1] + o[1], q[0] + o[0] + bw, q[1] + o[1] + h];
                                if (box[0] < 0 || box[2] > L.width || box[1] < 0 || box[3] > L.height) continue;
                                var sc = 0;
                                avoid.forEach(function(r) { sc += 1e4 * ovl(box, r); });
                                sqs.forEach(function(r) { sc += 100 * ovl(box, r); });
                                var big = [box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3];
                                curvePts.forEach(function(c) {
                                    if (c[0] > big[0] && c[0] < big[2] && c[1] > big[1] && c[1] < big[3]) sc += 500;
                                });
                                if (sc === 0) { placed = box; bestScore = 0; break; }
                                if (sc + k2 * 0.01 < bestScore) { bestScore = sc + k2 * 0.01; placed = box; }
                            }
                        }
                        if (!placed) {
                            var qm = bez(best.a, best.c1, best.c2, best.b, 0.5);
                            placed = [qm[0] + 8, qm[1] - h - 4, qm[0] + 20 + w, qm[1] - 4];
                        }
                        avoid.push(placed);                  // a second line's label goes elsewhere
                        mk('rect', {x: placed[0], y: placed[1], width: w + 12, height: h, rx: 3,
                                    fill: 'rgba(255,255,255,0.92)', stroke: '%s', 'stroke-width': '1'}, g)
                            .parentNode.insertBefore(g.lastChild, t);
                        t.setAttribute('x', placed[0] + 6); t.setAttribute('y', placed[1] + 15.5);
                    });
                };
                gd.on('plotly_hover', drawAlt);
                gd.on('plotly_unhover', clearAlt);
                window.addEventListener('resize', soon);
                gd._segreSoon = soon;
            }
            gd._segreCover = null;           // a new figure has no labels yet
            gd._segreSum = {};               // ... and its own legend / counts-box widths
            gd._segreDomain = null;          // ... and no x domain for the legend room yet
            gd._segrePlaceSummary();         // counts box under the legend straight away
            gd._segreSoon();
        }, 150);
        return window.dash_clientside.no_update;
    }
    """ % (LEGEND_SCALE, SUMMARY_GAP, SUMMARY_PAD, LEGEND_EDGE, LEGEND_EDGE, LEGEND_AXIS_GAP, LEGEND_MAX_DOMAIN,
           ALT_LINE_COLOUR, ALT_LINE_COLOUR, ALT_LINE_COLOUR, ALT_LINE_COLOUR),
    Output("labels-dummy", "children"),
    Input("chart", "figure"),
)


_TABS = tabwatch.TabTracker(on_last_closed=lambda: os._exit(0), name="Segrè Chart")
tabwatch.install_flask(app.server, _TABS)


def _port_open(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) == 0


if __name__ == "__main__":
    url = f"http://127.0.0.1:{PORT}/"
    if _port_open(PORT):                # already running: just show it
        browser.open_url(url)
        sys.exit(0)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    print(f"Segrè chart at {url}")
    browser.open_when_ready(url, PORT)      # as soon as the server answers
    app.run(debug=False, host="127.0.0.1", port=PORT)
