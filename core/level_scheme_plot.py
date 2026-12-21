"""Level scheme of an isomer's decay path, drawn on a matplotlib axes, with
every value coloured by how well it is known:

    black  known
    orange tentative / assumed in ENSDF (brackets, e.g. (7/2+), [M2])
    grey   unknown ("?")

Data: the rows of core/icc_subshells.csv for the isomer (the same ones the
ion conversion and hyperfine calculations use), NUBASE2020 half-lives, and
the ion's electrons (1s binding cut, hyperfine state followed or not).

    draw_level_scheme(ax, "m201Au78+", fmt=..., labels={...})
"""
import re

from . import decay_modes as dm
from . import hyperfine as hf

KNOWN, TENT, UNKNOWN = "#222222", "#f57d15", "#9a9a9a"
X_END = 0.74                 # level lines end here (axes fraction); labels to the right


def _jpi_math(text):
    """'(7/2+)' -> '$(7/2^{+})$'; '' -> '?'."""
    t = str(text or "").strip()
    if not t:
        return "?"
    t = re.sub(r"(\d+(?:/2)?)\s*([+-])", r"\1^{\2}", t)
    return f"${t}$"


def _jpi(text):
    """(shown text, colour)."""
    p = hf.parse_jpi(text)
    if p is None:
        return (f"$J^\\pi$ {str(text).strip()} ?" if str(text or "").strip() else "$J^\\pi$ ?",
                UNKNOWN)
    return _jpi_math(text), (TENT if p[2] else KNOWN)


def _mult(row):
    m = str(row.get("multipolarity") or "").strip()
    mults = hf.parse_mult(m)
    if not m or mults is None:
        return (f"multipolarity {m or ''} ?".replace("  ", " "), UNKNOWN), None
    tent = any(c in m for c in "[]()")
    note = " (assumed)" if "[" in m else (" (tentative)" if "(" in m else "")
    return (m + note, TENT if tent else KNOWN), mults


def _g(x):
    """3 significant figures without exponent where reasonable: 1100, 0.243, 2.1e-05."""
    if x == 0:
        return "0"
    if 1e-3 <= abs(x) < 1e5:
        from math import floor, log10
        d = max(0, 2 - int(floor(log10(abs(x)))))
        return f"{round(x, d):.{d}f}"
    return f"{x:.2e}"


def _ve(v, e):
    """Value ± uncertainty, uncertainty to 2 significant figures, value to match."""
    from math import floor, log10
    d = max(0, 1 - int(floor(log10(abs(e))))) if e else 2
    return f"{v:.{d}f} ± {e:.{d}f}"


def _time(v, e):
    """Half-life with a sensible unit: 730 ± 630 µs, 26.0 ± 0.8 min."""
    for unit, f in (("y", 3.15576e7), ("d", 86400.0), ("h", 3600.0), ("min", 60.0), ("s", 1.0),
                    ("ms", 1e-3), ("µs", 1e-6), ("ns", 1e-9), ("ps", 1e-12)):
        if v >= f or unit == "ps":
            return f"{_ve(v / f, e / f)} {unit}" if e else f"{_g(v / f)} {unit}"


def _num(x):
    v = dm._f(x)
    return None if v is None else v


def _transition_lines(row, z, electrons, followed):
    """[(text, colour)] describing one transition."""
    out = []
    e = str(row.get("transition_keV") or "").strip()
    out.append((f"{e} keV" if e else "E ?", KNOWN if e else UNKNOWN))
    (mtxt, mcol), mults = _mult(row)
    out.append((mtxt, mcol))
    if mults and len(mults) == 2:
        d = str(row.get("mixing_ratio") or "").strip()
        out.append((f"$\\delta$ = {d}" if d else "$\\delta$ ?", KNOWN if d else UNKNOWN))
    ri, ti = _num(row.get("gamma_ri")), _num(row.get("gamma_ti"))
    if ri is not None:
        out.append((f"$I_\\gamma$ = {ri:g}", KNOWN))
    elif ti is not None:
        out.append((f"$I_\\mathrm{{tot}}$ = {ti:g} ($I_\\gamma$ from α)", TENT))
    else:
        out.append(("$I_\\gamma$ ?", UNKNOWN))
    a_tot = _num(row.get("alpha_total"))
    if a_tot is not None:
        out.append((f"$\\alpha$ = {_g(a_tot)} (BrIcc)", KNOWN))
    elif _num(row.get("cc_ensdf")) is not None:
        out.append((f"$\\alpha$ = {_g(_num(row.get('cc_ensdf')))} (ENSDF, no subshells)", TENT))
    else:
        out.append(("$\\alpha$ ? (no BrIcc value)", UNKNOWN))
    out += _ion_lines(row, z, electrons, mults, followed)
    return out


def _ion_lines(row, z, electrons, mults, followed):
    e_g = _num(row.get("transition_keV"))
    sh = dm._shells(row.get("shells"))
    out = []
    if electrons is None:
        return out
    if electrons == 0:
        out.append(("ion: bare, no conversion", KNOWN))
    elif e_g is None:
        out.append(("ion: conversion ?", UNKNOWN))
    else:
        open_, shut, k = [], [], 0
        for name, n, _cap in dm.occupancy(electrons):
            k += n
            b = dm._ion_binding_kev(z, k)
            (shut if (b is not None and e_g <= b) else open_).append((name, b))
        if not open_:
            name, b = shut[0]
            out.append(("ion: no conversion", KNOWN))
            out.append((f"($E$ < {name} binding {b:.1f} keV)", KNOWN))
        else:
            names = ", ".join(n for n, _ in open_)
            miss = [n for n, _ in open_ if n not in sh]
            if not sh:
                out.append((f"ion: {names} open, $\\alpha_\\mathrm{{ion}}$ ?", UNKNOWN))
            elif miss:
                out.append((f"ion: {names} open, no BrIcc value for {', '.join(miss)}", TENT))
            else:
                out.append((f"ion: conversion from {names}", KNOWN))
    if electrons == 1:
        if followed is None:
            pass
        elif followed:
            out.append(("hyperfine state followed", KNOWN))
        else:
            out.append(("hyperfine: statistical fallback", TENT))
    return out


def scheme_data(ion):
    """Levels and transitions of the isomer's decay path, or (None, reason)."""
    p = dm.parse_ion(ion)
    if not p:
        return None, f"'{ion}' is not an ion name"
    rows = dm._dedupe(dm._icc_data().get(p["nuclide"], []))
    if not rows:
        return None, f"no level data for {p['nuclide']} in core/icc_subshells.csv"
    levels = {}
    for r in rows:
        for e_key, j_key in (("from_keV", "from_jpi"), ("to_keV", "to_jpi")):
            e = _num(r.get(e_key))
            if e is None:
                continue
            key = round(e, 1)
            lv = levels.setdefault(key, {"E": e, "text": str(r.get(e_key)).strip(), "jpi": ""})
            if not lv["jpi"] and str(r.get(j_key) or "").strip():
                lv["jpi"] = str(r.get(j_key)).strip()
    # hyperfine state followed down the cascade (H-like only): a step is followed when its
    # start level is and its spins + multipolarity are usable (as core/decay_modes does)
    followed = {}
    if p["electrons"] == 1:
        lv_ok = {}
        iso = [r for r in rows if (r.get("step") or "isomer").strip() != "cascade"]
        if iso:
            lv_ok[round(_num(iso[0].get("from_keV")) or 0, 1)] = True
        for k, r in sorted(enumerate(rows), key=lambda kr: -(_num(kr[1].get("from_keV")) or 0)):
            fk, tk = round(_num(r.get("from_keV")) or 0, 1), round(_num(r.get("to_keV")) or 0, 1)
            jf, jt = hf.parse_jpi(r.get("from_jpi")), hf.parse_jpi(r.get("to_jpi"))
            mults, _ = hf.multipole_shares(r.get("multipolarity"), r.get("mixing_ratio"),
                                           r.get("k_pure"))
            ok = bool(lv_ok.get(fk)) and jf is not None and jt is not None and mults is not None
            followed[k] = ok
            lv_ok[tk] = lv_ok.get(tk, True) and ok
    return {"p": p, "rows": rows, "levels": levels, "followed": followed}, ""


def draw_level_scheme(ax, ion, fmt=lambda s: s, labels=None, fontsize=8.5):
    """Draw the decay path of `ion` (e.g. 'm201Au78+') on `ax`.  labels: optional
    {level energy (keV, rounded to 0.1): extra text}, e.g. the box names."""
    ax.set_axis_off()
    data, why = scheme_data(ion)
    if data is None:
        ax.text(0.5, 0.5, f"No level scheme: {why}", ha="center", va="center",
                fontsize=fontsize + 1, color=UNKNOWN, transform=ax.transAxes)
        return
    p, rows, levels = data["p"], data["rows"], data["levels"]
    order = sorted(levels)                         # energies, low to high
    y_of = {e: i for i, e in enumerate(order)}     # evenly spaced (41 keV next to 553 keV)
    n = len(order)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.75, n - 0.35)
    lh = fontsize * 1.35                           # points per text line

    def segs(x, y, lines, ha="left", va_shift=0.0):
        for i, (t, c) in enumerate(lines):
            ax.annotate(t, (x, y), xytext=(0, va_shift - i * lh), textcoords="offset points",
                        ha=ha, va="center", fontsize=fontsize, color=c)

    # half-lives: isomer (NUBASE atom) and ground state
    gs_nuc = re.sub(r"^[mnpqrx]", "", p["nuclide"])

    def t_half(nuc):
        h = dm.half_life(nuc)
        if not h:
            return ("$T_{1/2}$ ?", UNKNOWN)
        if h["status"] == "stable":
            return ("stable", KNOWN)
        if h["status"] != "value" or h["value_s"] is None:
            return (f"$T_{{1/2}}$ {h['text']}", UNKNOWN)
        txt = _time(h["value_s"], h.get("err_s"))
        col = TENT if (h.get("relation") not in ("=", None) or h.get("systematics")) else KNOWN
        return (f"$T_{{1/2}}$ (atom) = {txt}", col)

    top = max(order)
    for e in order:
        y = y_of[e]
        lv = levels[e]
        is_iso, is_gs = e == top, abs(e) < 0.05
        ax.plot([0.03, X_END], [y, y], color=KNOWN, lw=2.4 if (is_iso or is_gs) else 1.4,
                solid_capstyle="butt")
        jt, jc = _jpi(lv["jpi"])
        ax.annotate(f"{lv['text']} keV", (0.03, y), xytext=(0, 3), textcoords="offset points",
                    ha="left", va="bottom", fontsize=fontsize + 0.5, color=KNOWN)
        ax.annotate(jt, (0.03, y), xytext=(0, -3), textcoords="offset points",
                    ha="left", va="top", fontsize=fontsize + 0.5, color=jc)
        right = []
        if is_iso:
            right = [(fmt(f"{p['nuclide']}{p['q']}+"), KNOWN), t_half(p["nuclide"])]
        elif is_gs:
            right = [(fmt(f"{gs_nuc}{p['q']}+"), KNOWN), t_half(gs_nuc)]
        extra = (labels or {}).get(round(e, 1))
        if extra:
            right = [(extra, KNOWN)] + right if not right else \
                [(f"{right[0][0]} ({extra})", right[0][1])] + right[1:]
        for i, (t, c) in enumerate(right):
            ax.annotate(t, (X_END, y), xytext=(6, (len(right) - 1) * lh / 2 - i * lh),
                        textcoords="offset points", ha="left", va="center",
                        fontsize=fontsize + 0.5, color=c)

    # transitions: one column each (from the top level down, left to right); the label
    # sits right of its arrow, in the gap just below the level the transition starts from
    trs = sorted(enumerate(rows), key=lambda kr: (-(_num(kr[1].get("from_keV")) or 0),
                                                  _num(kr[1].get("to_keV")) or 0))
    m = len(trs)
    col = (X_END - 0.12) / max(1, m)
    for c, (k, r) in enumerate(trs):
        x = 0.12 + c * col
        ef, et = _num(r.get("from_keV")), _num(r.get("to_keV"))
        if ef is None or et is None:
            continue
        yf, yt = y_of[round(ef, 1)], y_of[round(et, 1)]
        ax.annotate("", xy=(x, yt + 0.03), xytext=(x, yf - 0.03),
                    arrowprops=dict(arrowstyle="-|>", color=KNOWN, lw=1.4, mutation_scale=12))
        lines = _transition_lines(r, p["Z"], p["electrons"], data["followed"].get(k))
        segs(x + 0.012, yf - 0.5, lines, va_shift=(len(lines) - 1) * lh / 2)

    # legend
    for i, (t, c) in enumerate([("known", KNOWN), ("tentative / assumed (ENSDF brackets)", TENT),
                                ("unknown (?)", UNKNOWN)]):
        ax.annotate(f"■ {t}", (0.03, -0.55), xytext=(i * 0 + [0, 55, 255][i], 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=fontsize, color=c)
