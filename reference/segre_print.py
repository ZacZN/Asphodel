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
REF_R = 0.18                     # squares: outer radius of the reference ion's star
REF_CORNER = 0.03 + 2 * REF_R    # squares: room it takes from the bottom-left corner (as a corner mark)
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

    # labels, each as big as the room in its own square allows (Zac, 4 Dec):
    # A + symbol at the top left, clear of a stable corner (top right) if the square
    # has one; charge states at the bottom right, clear of an isomer corner / star
    # (bottom left), or lifted above a "searched" corner (bottom right); the two
    # together within the square's height
    inset = max(C.get("inset", 0.05), 0.08)         # squares: also clear of overlay lines on the edge
    labs, lc, tpal = C.get("lab", []), C.get("lc", []), C.get("tpal", ["#000000", "#ffffff"])
    Q = C.get("q") or {"n": [], "z": [], "t": [], "c": []}
    side = 2 * H
    gap = 0.05                                      # squares, between text and a corner mark
    LS = 1.15                                       # line pitch / font size
    A_MAX = 0.32                                    # A + symbol label: at most this many squares high (font)

    def pairs(key):
        L = C.get(key) or []
        return {(L[j], L[j + 1]) for j in range(0, len(L), 2)}
    st_set, iso_set, srch_set = pairs("stable"), pairs("iso") | pairs("star"), pairs("srch")
    # the reference ion's star (★, overlay marker): bottom-left of its square when that
    # corner is free (the charge states then keep clear of it like of a corner mark),
    # else in the middle (the labels then stay above / below it)
    ref_set = {(int(round(x)), int(round(y))) for t in fig.data
               if t.type == "scatter" and t.mode == "markers" and t.marker.symbol == "star"
               and t.name not in ("selection", "hover")
               for x, y in zip(t.x or [], t.y or []) if x is not None and y is not None}
    ref_corner = ref_set - iso_set
    ref_mid = ref_set & iso_set
    full = side - 2 * inset                         # text width with no corner mark in the way
    # every way of placing the two labels: the A + symbol label at the top, from the
    # square's top down to just below a stable corner (the room beside the triangle
    # grows as the text moves away from the corner); the charge states at the bottom
    # right, from the bottom up to just above an isomer corner / star (bottom left) or a
    # "searched" corner (bottom right), rewrapped 1, 2, 3 ... per line; the A + symbol
    # size also tried smaller to leave the charges more height.  Kept: the biggest text
    # (geometric mean of the two sizes; charges never bigger than the A + symbol label)
    def steps(on, kk=None):
        kk = k if kk is None else kk
        return [inset + (kk + gap - inset) * f for f in (0, 0.25, 0.5, 0.75, 1)] if on else [inset]

    def a_width(n, z, top):
        return full - (max(0.0, k - top + gap - inset) if (n, z) in st_set else 0.0)

    def q_edges(n, z, bottom):
        kk = REF_CORNER if (n, z) in ref_corner else k
        left = max(inset, kk - bottom + gap) if (n, z) in iso_set | ref_corner else inset
        right = max(inset, k - bottom + gap) if (n, z) in srch_set else inset
        return left, right

    def wraps(charges):
        out = []
        for per in range(1, len(charges) + 1):
            lines = [" ".join(charges[j:j + per]) for j in range(0, len(charges), per)]
            if lines not in out:
                out.append(lines)
        return out

    def place(n, z, lab, charges):
        wa = max(_w1(lab), 0.1)
        tops = steps((n, z) in st_set)
        # height each label may reach from its edge (to the reference star, else the whole square)
        reach = side / 2 - REF_R - gap if (n, z) in ref_mid else side
        if not charges:
            fa, top = max((min(A_MAX * s_pt, a_width(n, z, t) * s_pt / wa,
                               (min(side - inset, reach) - t) * s_pt / LS), t) for t in tops)
            return fa, top, 0, 0, inset, None
        bottoms = steps((n, z) in iso_set or (n, z) in srch_set or (n, z) in ref_corner,
                        REF_CORNER if (n, z) in ref_corner else k)
        best = None
        for top in tops:
            fa_max = min(A_MAX * s_pt, a_width(n, z, top) * s_pt / wa, (reach - top) * s_pt / LS)
            if fa_max <= 0:
                continue
            for bottom in bottoms:
                left, right = q_edges(n, z, bottom)
                w_q = side - left - right
                for lines in wraps(charges):
                    wq = max(_w1(t) for t in lines)
                    for scale in (1.0, 0.92, 0.85, 0.78, 0.7, 0.6):
                        fa = fa_max * scale
                        room = min(side - top - bottom - LS * fa / s_pt - gap, reach - bottom)
                        fq = min(fa, w_q * s_pt / wq, room * s_pt / (LS * len(lines)))
                        if fq <= 0:
                            continue
                        score = (fa * fq) ** 0.5
                        if best is None or score > best[0] + 1e-9:
                            best = (score, fa, top, fq, bottom, right, lines)
        if best is None:                            # no room for the charges at all
            fa, top = max((min(A_MAX * s_pt, a_width(n, z, t) * s_pt / wa,
                               (min(side - inset, reach) - t) * s_pt / LS), t) for t in tops)
            return fa, top, 0, 0, inset, None
        return best[1:]

    def charge_list(t):
        return " ".join(str(t).split("\n")).split()   # "72+ 73+\n74+" -> ["72+", "73+", "74+"]

    qmap = {(Q["n"][i], Q["z"][i]): (charge_list(Q["t"][i]), Q["c"][i]) for i in range(len(Q["n"]))}
    sizes_a, sizes_q = [], []
    for i in idx:
        n, z = ns[i], zs[i]
        charges, qc = qmap.get((n, z), ([], None))
        fa, top, fq, bottom, right, lines = place(n, z, labs[i], charges)
        sizes_a.append(fa)
        ax.text(n - H + inset, z + H - top, labs[i],
                ha="left", va="top", fontsize=fa, color=tpal[lc[i]], zorder=4, clip_on=True)
        if lines:
            sizes_q.append(fq)
            ax.text(n + H - right, z - H + bottom, "\n".join(lines), ha="right", va="bottom", ma="right",
                    fontsize=fq, linespacing=LS, color=qc, zorder=4, clip_on=True)
    rng = lambda v: f"{min(v):.1f}–{max(v):.1f} pt" if v else "none"   # noqa: E731
    print(f"[segre print] squares {s:.1f} mm, labels {rng(sizes_a)}, charge states {rng(sizes_q)}")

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
                if (int(round(x)), int(round(y))) in ref_corner:      # bottom-left of the square
                    x, y = x - H + 0.03 + REF_R, y - H + 0.03 + REF_R
                ax.add_patch(Polygon([(x + px_, y + py_) for px_, py_ in _star_pts(REF_R)], closed=True,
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
