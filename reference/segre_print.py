"""
segre_print.py  –  A3 PDF of the Segrè chart's experiment region

Used by reference/segre_chart.py ("Print Region (A3 PDF)" button).  It takes
the same Plotly figure the page shows (build_figure with the current Colour
By / State / overlay settings) and redraws it with matplotlib on an A3 page:

  * the experiment region's Z/N extent (+ PAD squares) fills the page; the
    orientation (landscape / portrait) is whichever gives the bigger squares,
    and the spare room on the long side shows the neighbouring nuclides;
  * every square gets its A + symbol label and (Identified ions) its charge
    states; label sizes are fitted so the longest text fits its square;
  * legend, counts box (Identified ions) or colour bar (half-life / main decay)
    in a strip left of the chart, as on screen, never over the squares.

Vector output (matplotlib's PDF backend): squares, lines and text stay sharp
at any zoom.  Not printed: the selection circle, the search marker and the
hover-only alternative-identification arrows.
"""

import datetime
import io
from functools import lru_cache

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.collections import PolyCollection, LineCollection  # noqa: E402
from matplotlib.font_manager import FontProperties                 # noqa: E402
from matplotlib.patches import Rectangle, Polygon                  # noqa: E402
from matplotlib.textpath import text_to_path                       # noqa: E402

MM = 1 / 25.4                    # inch per mm
PT_PER_MM = 72 / 25.4
A3 = (420.0, 297.0)              # mm, landscape
PAGE_MARGIN = 10.0               # mm round the page
TITLE_H = 16.0                   # mm: title + info line + divider
STRIP_GAP = 6.0                  # mm between the legend strip and the y tick labels
AXIS_L, AXIS_B = 13.0, 12.0      # mm: room for the tick labels and axis titles
PAD = 1                          # squares of margin round the region's extent
PX = 0.75                        # pt per screen px (line widths, legend sizes)
ACCENT = "#f57d15"
TEXT = "#222222"
GREY = "#666666"
FONT = 9.5                       # pt: legend / counts box text
STRIP_MIN, STRIP_MAX = 55.0, 85.0   # mm: legend strip width limits

_FP = FontProperties(family="DejaVu Sans")
_FP_BOLD = FontProperties(family="DejaVu Sans", weight="bold")


@lru_cache(maxsize=None)
def _w1(text, bold=False):
    """Width of text in pt at font size 1 pt."""
    if not text:
        return 0.0
    prop = (_FP_BOLD if bold else _FP).copy()
    prop.set_size(100)                          # advance width (spaces count), measured at 100 pt
    w, _, _ = text_to_path.get_text_width_height_descent(text, prop, ismath=False)
    return w / 100


def _tw(text, size, bold=False):
    """Width of text in mm at size pt."""
    return _w1(text, bold) * size / PT_PER_MM


def _scale_colour(scale, t):
    """Colour at t (0–1) on a Plotly colour scale [[pos, '#rrggbb'], ...]."""
    pos = np.array([p for p, _ in scale], dtype=float)
    rgb = np.array([[int(c.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)] for _, c in scale], dtype=float)
    j = int(np.searchsorted(pos, t, side="right"))
    j = min(max(j, 1), len(pos) - 1)
    p0, p1 = pos[j - 1], pos[j]
    f = 0.0 if p1 <= p0 else (t - p0) / (p1 - p0)
    return tuple((rgb[j - 1] + f * (rgb[j] - rgb[j - 1])) / 255)


def _dash(dash, lw):
    """Plotly dash ('solid', 'dash', '6px,4px') -> matplotlib linestyle."""
    if not dash or dash == "solid":
        return "solid"
    if dash == "dash":
        on_off = (9, 9)
    elif dash == "dot":
        on_off = (3, 3)
    else:
        on_off = tuple(float(v.strip().rstrip("px")) for v in dash.split(","))
    return (0, tuple(v * PX / max(lw, 0.1) for v in on_off))   # dashes are scaled by the line width


def _star_pts(R, inner=0.42):
    return [(r * np.cos(np.pi / 2 + a * np.pi / 5), r * np.sin(np.pi / 2 + a * np.pi / 5))
            for a, r in ((a, R if a % 2 == 0 else R * inner) for a in range(10))]


# --------------------------------------------------------------------------- layout

def _layout(nx, nz, strip_w, landscape):
    """Square size (mm) and plot box for one orientation."""
    pw, ph = A3 if landscape else A3[::-1]
    x0 = PAGE_MARGIN + strip_w + STRIP_GAP + AXIS_L
    y0 = PAGE_MARGIN + AXIS_B
    w = pw - PAGE_MARGIN - x0
    h = ph - PAGE_MARGIN - TITLE_H - y0
    s = min(w / nx, h / nz)
    return s, (pw, ph), (x0, y0, w, h)


# --------------------------------------------------------------------------- legend items

def _legend_items(fig):
    """[(kind, spec, name)] in Plotly's order (legendrank, then trace order)."""
    rows = []
    for i, t in enumerate(fig.data):
        if not t.showlegend or not t.name:
            continue
        rank = t.legendrank if t.legendrank is not None else 1000
        if t.mode == "markers":
            m = t.marker
            spec = dict(symbol=m.symbol, colour=m.color,
                        edge=(m.line.color if m.line and m.line.color else None),
                        edgew=(m.line.width if m.line and m.line.width else 0))
            rows.append((rank, i, "marker", spec, t.name))
        elif t.mode == "lines":
            casing = None
            if i > 0 and fig.data[i - 1].mode == "lines" and not fig.data[i - 1].showlegend \
                    and fig.data[i - 1].x == t.x:
                casing = (fig.data[i - 1].line.color, fig.data[i - 1].line.width)
            rows.append((rank, i, "line", dict(colour=t.line.color, width=t.line.width or 2,
                                               dash=t.line.dash, casing=casing), t.name))
    rows.sort(key=lambda r: (r[0], r[1]))
    return [(k, s, n) for _, _, k, s, n in rows]


def _draw_legend_symbol(ax, kind, spec, cx, cy, size):
    """Legend symbol centred at (cx, cy) mm, about size mm high."""
    h = size / 2
    if kind == "line":
        L = size * 1.6
        if spec["casing"]:
            ax.plot([cx - L / 2, cx + L / 2], [cy, cy], color=spec["casing"][0],
                    lw=spec["casing"][1] * PX, solid_capstyle="butt")
        lw = spec["width"] * PX
        ax.plot([cx - L / 2, cx + L / 2], [cy, cy], color=spec["colour"], lw=lw,
                linestyle=_dash(spec["dash"], lw), solid_capstyle="butt", dash_capstyle="butt")
        return
    sym, col = spec["symbol"], spec["colour"]
    edge = spec["edge"] or "none"
    ew = (spec["edgew"] or 0) * PX
    if sym == "square":
        ax.add_patch(Rectangle((cx - h, cy - h), 2 * h, 2 * h, fc=col, ec=edge, lw=ew))
    elif sym and sym.startswith("triangle-"):
        corner = {"ne": (1, 1), "sw": (-1, -1), "se": (1, -1), "nw": (-1, 1)}[sym.split("-")[1]]
        sx, sy = corner
        pts = [(cx + sx * h, cy + sy * h), (cx - sx * h, cy + sy * h), (cx + sx * h, cy - sy * h)]
        ax.add_patch(Polygon(pts, closed=True, fc=col, ec=edge, lw=ew))
    elif sym == "star":
        ax.add_patch(Polygon([(cx + x, cy + y) for x, y in _star_pts(h * 1.15)], closed=True,
                             fc=col, ec=edge, lw=max(ew, 0.5)))
    else:
        ax.add_patch(Rectangle((cx - h, cy - h), 2 * h, 2 * h, fc=col, ec=edge, lw=ew))


def _summary_lines(items, width, size):
    """Counts box lines: [(label, value, rest)] on one line where it fits width (mm),
    else label / indented value on two lines (as the page does).  -> [[(text, bold), ...]]"""
    indent = " " * 6
    out = []
    for lbl, val, rest in items:
        one = _tw(lbl + " ", size) + _tw(val, size, True) + _tw(rest, size)
        if one <= width:
            out.append([(lbl + " ", False), (val, True), (rest, False)])
        else:
            out.append([(lbl, False)])
            out.append([(indent, False), (val, True), (rest, False)])
    return out


# --------------------------------------------------------------------------- the page

def region_pdf(fig, extent, title, subtitle="", info=""):
    """A3 PDF (bytes) of fig (from segre_chart.build_figure) over extent =
    (n0, n1, z0, z1), the region's N and Z limits."""
    # DejaVu Sans (ships with matplotlib) everywhere: the label sizes are fitted with
    # its widths; fonts embedded as TrueType (text stays selectable / searchable)
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        return _region_pdf(fig, extent, title, subtitle, info)


def _region_pdf(fig, extent, title, subtitle, info):
    C = (fig.layout.meta or {}).get("cells") or {}
    n0, n1, z0, z1 = extent
    nx, nz = (n1 - n0 + 1) + 2 * PAD, (z1 - z0 + 1) + 2 * PAD

    legend = _legend_items(fig)
    summary = (fig.layout.meta or {}).get("summary")
    cbar = next((t for t in fig.data if t.name == "colourbar"), None)

    # legend strip width: the legend's natural width, at least wide enough for the
    # counts box's two-line form / the colour bar's tick labels
    sym_col = FONT / PT_PER_MM * 3.2
    leg_w = (sym_col + max([_tw(n, FONT) for _, _, n in legend] or [0]) + 6) if legend else 0
    need = leg_w
    if summary:
        need = max(need, 6 + max(max(_tw(l, FONT), _tw(" " * 6, FONT) + _tw(v, FONT, True) + _tw(r, FONT))
                                 for l, v, r in summary))
    if cbar is not None:
        cb = cbar.marker.colorbar
        need = max(need, 14 + max([_tw(str(t), FONT) for t in (cb.ticktext or [])] or [0]))
    strip_w = min(STRIP_MAX, max(STRIP_MIN, need))

    # orientation: whichever gives the bigger squares
    s, (pw, ph), (bx, by_, bw, bh) = max((_layout(nx, nz, strip_w, ls) for ls in (True, False)),
                                         key=lambda r: r[0])
    # the plot box filled with whole squares of side s: extra N / Z shown round the
    # region (centred on it), box shrunk to whole columns / rows, kept top-right
    ncols, nrows = int(bw / s + 1e-6), int(bh / s + 1e-6)
    bx, by_ = bx + bw - ncols * s, by_ + bh - nrows * s
    bw, bh = ncols * s, nrows * s
    first_n = int(round((n0 + n1) / 2 - (ncols - 1) / 2))
    first_z = int(round((z0 + z1) / 2 - (nrows - 1) / 2))
    xr = (first_n - 0.5, first_n - 0.5 + ncols)
    yr = (first_z - 0.5, first_z - 0.5 + nrows)
    s_pt = s * PT_PER_MM

    mfig = plt.figure(figsize=(pw * MM, ph * MM))
    # page axes in mm (title, legend strip)
    page = mfig.add_axes([0, 0, 1, 1])
    page.set_xlim(0, pw)
    page.set_ylim(0, ph)
    page.axis("off")

    # ---- title
    ty = ph - PAGE_MARGIN
    page.text(PAGE_MARGIN, ty, title, ha="left", va="top", fontsize=15, fontweight="bold", color=TEXT)
    if subtitle:
        page.text(pw - PAGE_MARGIN, ty, subtitle, ha="right", va="top", fontsize=9, color=GREY)
    if info:
        page.text(PAGE_MARGIN, ty - 8.2, info, ha="left", va="top", fontsize=7.5, color=GREY)
    page.plot([PAGE_MARGIN, pw - PAGE_MARGIN], [ph - PAGE_MARGIN - TITLE_H + 2.5] * 2,
              color=ACCENT, lw=1.2)

    # ---- chart
    ax = mfig.add_axes([bx / pw, by_ / ph, bw / pw, bh / ph])
    ax.set_xlim(*xr)
    ax.set_ylim(*yr)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("#ffffff")
    for sp in ax.spines.values():
        sp.set_color("#444444")
        sp.set_linewidth(0.6)
    ax.tick_params(direction="out", length=3, width=0.6, labelsize=8, colors="#333333")
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    ax.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(1))
    ax.yaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(1))
    ax.tick_params(which="minor", length=1.5, width=0.4)
    ax.set_xlabel(fig.layout.xaxis.title.text or "N", fontsize=10, color=TEXT, labelpad=3)
    ax.set_ylabel(fig.layout.yaxis.title.text or "Z", fontsize=10, color=TEXT, labelpad=3)

    lo_n, hi_n, lo_z, hi_z = xr[0] - 1, xr[1] + 1, yr[0] - 1, yr[1] + 1
    inside = lambda n, z: lo_n <= n <= hi_n and lo_z <= z <= hi_z      # noqa: E731
    H, k = C.get("half", 0.47), C.get("k", 0.38)
    ns, zs, ci, pal = C.get("n", []), C.get("z", []), C.get("ci", []), C.get("pal", [])
    idx = [i for i in range(len(ns)) if inside(ns[i], zs[i])]

    # squares
    ax.add_collection(PolyCollection(
        [[(ns[i] - H, zs[i] - H), (ns[i] + H, zs[i] - H), (ns[i] + H, zs[i] + H), (ns[i] - H, zs[i] + H)]
         for i in idx], facecolors=[pal[ci[i]] for i in idx], edgecolors="none", zorder=1))
    # corner triangles: stable (top right), isomer identified (bottom left), searched (bottom right)
    for key, colour, sx, sy in (("stable", "#000000", 1, 1), ("iso", "#8e44ad", -1, -1),
                                ("srch", "#d62728", 1, -1)):
        L = C.get(key) or []
        tris = []
        for j in range(0, len(L), 2):
            n, z = L[j], L[j + 1]
            if not inside(n, z):
                continue
            cx, cz = n + sx * H, z + sy * H
            tris.append([(cx, cz), (cx - sx * k, cz), (cx, cz - sy * k)])
        if tris:
            ax.add_collection(PolyCollection(tris, facecolors=colour, edgecolors="none", zorder=2))
    # stars: an isomer not seen before
    L = C.get("star") or []
    if L:
        R = C.get("starR", 0.15)
        c0 = -H + R + 0.03
        pts = _star_pts(R)
        stars = [[(L[j] + c0 + x, L[j + 1] + c0 + y) for x, y in pts]
                 for j in range(0, len(L), 2) if inside(L[j], L[j + 1])]
        if stars:
            ax.add_collection(PolyCollection(stars, facecolors="#ffd21f", edgecolors="#000000",
                                             linewidths=0.4, zorder=3))

    # labels, one font size each for the whole page, sized so no label runs into a
    # corner mark: A + symbol (top left) clear of the stable corner (top right), the
    # charge states (bottom right) clear of the isomer corner / star (bottom left)
    inset = C.get("inset", 0.05)
    labs, lc, tpal = C.get("lab", []), C.get("lc", []), C.get("tpal", ["#000000", "#ffffff"])
    Q = C.get("q") or {"n": [], "z": [], "t": [], "c": []}
    side = 2 * H
    gap = 0.04                                      # squares, between a label and a corner mark
    corners = any(C.get(key) for key in ("stable", "iso", "srch", "star"))   # Identified ions only
    # width left beside a corner mark at the text's height (the whole square without marks)
    free = side - 2 * inset - ((k - 0.08) + gap if corners else 0.06)
    widest = max([_w1(labs[i]) for i in idx] or [1])
    fs = min(0.26 * s_pt, free * s_pt / widest)
    q_idx = [i for i in range(len(Q["n"])) if inside(Q["n"][i], Q["z"][i])]
    fq = fs
    if q_idx:
        qwide = max(_w1(line) for i in q_idx for line in str(Q["t"][i]).split("\n"))
        qlines = max(len(str(Q["t"][i]).split("\n")) for i in q_idx)
        # charge lines clear of the corner, and with the A + symbol label within the height
        fq = min(fs, free * s_pt / qwide, (0.9 * side * s_pt - 1.2 * fs) / (1.2 * qlines))
    print(f"[segre print] squares {s:.1f} mm, labels {fs:.1f} pt, charge states {fq:.1f} pt")
    for i in idx:
        ax.text(ns[i] - H + inset, zs[i] + H - inset, labs[i],
                ha="left", va="top", fontsize=fs, color=tpal[lc[i]], zorder=4,
                clip_on=True)
    for i in q_idx:
        ax.text(Q["n"][i] + H - inset, Q["z"][i] - H + inset,
                str(Q["t"][i]), ha="right", va="bottom", ma="right", fontsize=fq,
                linespacing=1.15, color=Q["c"][i], zorder=4, clip_on=True)

    # overlay lines (casings, region outline, limit lines, magic numbers) and markers
    # (reference ion star), in the figure's order; not the selection circle / hover / legend dummies
    for t in fig.data:
        if t.name in ("selection", "hover", "colourbar") or t.type != "scatter":
            continue
        xs, ys = list(t.x or []), list(t.y or [])
        if not xs or all(v is None for v in xs):
            continue
        if t.mode == "lines":
            segs, cur = [], []
            for x, y in zip(xs, ys):
                if x is None or y is None:
                    if len(cur) > 1:
                        segs.append(cur)
                    cur = []
                else:
                    cur.append((x, y))
            if len(cur) > 1:
                segs.append(cur)
            lw = (t.line.width or 2) * PX
            ax.add_collection(LineCollection(segs, colors=t.line.color, linewidths=lw,
                                             linestyles=_dash(t.line.dash, lw), capstyle="projecting",
                                             joinstyle="miter", zorder=5))
        elif t.mode == "markers" and t.marker.symbol == "star":
            for x, y in zip(xs, ys):
                ax.add_patch(Polygon([(x + px_, y + py_) for px_, py_ in _star_pts(0.42)], closed=True,
                                     fc=t.marker.color, ec=(t.marker.line.color or "#000000"),
                                     lw=(t.marker.line.width or 1) * PX, zorder=6))

    # ---- legend strip (left of the chart, top aligned with it)
    lx = PAGE_MARGIN
    top = by_ + bh
    y = top
    row_h = FONT / PT_PER_MM * 2.1
    if legend:
        box_h = len(legend) * row_h + 3
        page.add_patch(Rectangle((lx, y - box_h), strip_w, box_h, fc="#ffffff", ec="#999999", lw=0.6))
        cy = y - 1.5 - row_h / 2
        for kind, spec, name in legend:
            _draw_legend_symbol(page, kind, spec, lx + 3 + sym_col / 2 - 1, cy, FONT / PT_PER_MM * 1.25)
            page.text(lx + 3 + sym_col + 1, cy, name, ha="left", va="center", fontsize=FONT, color=TEXT)
            cy -= row_h
        y -= box_h + 2.5
    if summary:
        lines = _summary_lines(summary, strip_w - 6, FONT)
        lh = FONT / PT_PER_MM * 1.45
        box_h = len(lines) * lh + 4
        page.add_patch(Rectangle((lx, y - box_h), strip_w, box_h, fc="#ffffff", ec="#999999", lw=0.6))
        cy = y - 2 - lh / 2
        for parts in lines:
            x = lx + 3
            for text, bold in parts:
                if text:
                    page.text(x, cy, text.replace(" ", " "), ha="left", va="center", fontsize=FONT,
                              color=TEXT, fontweight="bold" if bold else "normal")
                    x += _tw(text, FONT, bold)
            cy -= lh
        y -= box_h + 2.5
    if cbar is not None:
        m = cbar.marker
        cb = m.colorbar
        cmin, cmax = m.cmin, m.cmax
        scale = [list(p) for p in m.colorscale]
        title_txt = cb.title.text if cb.title and cb.title.text else ""
        if title_txt:
            page.text(lx, y - 1, title_txt, ha="left", va="top", fontsize=FONT + 1, fontweight="bold",
                      color=TEXT)
            y -= FONT / PT_PER_MM * 1.8 + 1
        bar_h = min(150.0, y - by_)
        bar_w = 8.0
        n_steps = 400
        img = np.array([_scale_colour(scale, t) for t in np.linspace(0, 1, n_steps)])[::-1, None, :]
        page.imshow(img, extent=(lx, lx + bar_w, y - bar_h, y), aspect="auto", interpolation="nearest",
                    zorder=2)
        page.add_patch(Rectangle((lx, y - bar_h), bar_w, bar_h, fc="none", ec="#999999", lw=0.6, zorder=3))
        for v, lbl in zip(cb.tickvals or [], cb.ticktext or []):
            ty_ = y - bar_h + bar_h * (v - cmin) / (cmax - cmin)
            page.plot([lx + bar_w, lx + bar_w + 1.2], [ty_, ty_], color="#555555", lw=0.6)
            page.text(lx + bar_w + 2, ty_, str(lbl), ha="left", va="center", fontsize=FONT, color=TEXT)
        page.set_xlim(0, pw)
        page.set_ylim(0, ph)

    buf = io.BytesIO()
    mfig.savefig(buf, format="pdf", metadata={"Title": title, "Creator": "Asphodel Segrè Chart",
                                              "CreationDate": datetime.datetime.now()})
    plt.close(mfig)
    return buf.getvalue()
