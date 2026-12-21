"""Half-life comparison window for a standard decay fit (decay_fit.py).

Opened by the "Compare with Known" button in the fit window. Plots the fitted
c.o.m. half-life next to the known value of the ion named in the fit title,
each with its ±1σ error bar and a shaded ±1σ band, so the overlap is easy to see.

Known value: NUBASE2020 (core/nubase_reader.half_life; neutral-atom values,
# = estimate from systematics, limits drawn as arrows), or a value typed into
the boxes under the plot, which replaces NUBASE until it is cleared.

Next to the atom's value: the half-life predicted for this ion (its charge
state), from NUBASE2020 with the internal conversion scaled to the ion's
electrons (core/decay_modes.py: BrIcc subshell coefficients; uncertainty by
Monte Carlo, asymmetric 68 % interval).  Always from NUBASE, also when a
manual known value is typed in.
"""
import re

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox

from core import nubase_reader

ACCENT = "#f57d15"
PALE = "#fff4ec"
GRID = "#dddddd"
KNOWN = "#444444"
KNOWN_BAND = "#888888"
ION = "#111111"
ION_BAND = "#555555"
XLIM = (-0.5, 2.95)                  # columns: This Fit 0, atom 1, this ion 2

_DISPLAY_UNITS = [("y", nubase_reader.HALF_LIFE_UNITS_S["y"]), ("d", 86400.0), ("h", 3600.0),
                  ("min", 60.0), ("s", 1.0), ("ms", 1e-3), ("µs", 1e-6), ("ns", 1e-9)]
HINT = ("In s or with a unit (150 ms, 2.6 min, 3 h); a bare ± uses the value's unit. "
        "Enter applies; empty boxes = NUBASE2020.")
_MANUAL_RE = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([A-Za-zµ]*)\s*$")


def display_unit(value_s):
    """(name, seconds) of the unit that shows value_s as a number >= 1."""
    for name, scale in _DISPLAY_UNITS:
        if abs(value_s) >= scale:
            return name, scale
    return _DISPLAY_UNITS[-1]


def parse_manual(text, default_unit="s"):
    """'150 ms', '2.6 min', '3h', '12' (s) -> (seconds, unit) or None if empty.
    Raises ValueError for text that is not a number with an optional unit."""
    text = (text or "").strip()
    if not text:
        return None
    m = _MANUAL_RE.match(text)
    if not m:
        raise ValueError(f"'{text}' is not a number with an optional unit")
    num, unit = m.groups()
    unit = unit or default_unit
    if unit not in nubase_reader.HALF_LIFE_UNITS_S:
        raise ValueError(f"unknown unit '{unit}' (use ns, us, ms, s, min, h, d, y, ...)")
    return float(num) * nubase_reader.HALF_LIFE_UNITS_S[unit], unit


def _fmt(v, e, unit, scale):
    s = f"{v / scale:.4g}"
    if e:
        s += f" ± {e / scale:.2g}"
    return f"{s} {unit}"


def nubase_known(ion):
    """The known half-life of ion from NUBASE as the dict draw() takes."""
    hl = nubase_reader.half_life(ion)
    if hl is None:
        return {"source": "NUBASE2020", "note": f"{ion} is not in NUBASE2020", "value_s": None}
    k = dict(hl, source="NUBASE2020")
    if hl["status"] != "value":
        k["note"] = f"NUBASE2020: {hl['status']}" + (f" ({hl['text']})" if hl["text"] else "")
        k["value_s"] = None
    return k


def ion_known(ion):
    """The half-life predicted for this ion (charge state) as a dict:
    value_s, lo_s, hi_s (68 % interval), text, note; or {"value_s": None,
    "note": why} when it cannot be worked out."""
    try:
        from core import decay_modes
        t = decay_modes.decay_table(ion)
    except Exception as exc:
        return {"value_s": None, "note": f"ion value not available: {exc}"}
    u = t.get("t_half_ion_unc")
    if not u:
        why = t.get("t_half_ion_reason") or "the ion's half-life could not be worked out"
        return {"value_s": None, "q": t["q"], "note": f"No ion value: {why}"}
    parts = ", ".join(f"{k} {100 * f:.0f} %" for k, f in u["parts"])
    return {"value_s": u["value"], "lo_s": u["lo"], "hi_s": u["hi"], "q": t["q"],
            "electrons": t["electrons"], "label": t.get("t_half_ion_note", ""),
            "hyperfine": t.get("t_half_ion_hf") or [],
            "note": (f"This ion ({t['q']}+): NUBASE2020 with internal conversion scaled to its "
                     f"{t['electrons']} electron{'s' if t['electrons'] != 1 else ''} (BrIcc); "
                     f"68 % interval, Monte Carlo; uncertainty from {parts or 'none'}")}


def _describe(known):
    """One line for the notes under the plot."""
    if known["source"] == "manual":
        return "Known value: manual entry (replaces NUBASE2020; clear the boxes to go back)"
    kind = ("estimate from systematics (#)" if known.get("systematics")
            else {"=": "measured", "~": "approximate", ">": "lower limit",
                  "<": "upper limit"}.get(known.get("relation"), ""))
    return (f"Known value: NUBASE2020 '{known.get('text', '')}' ({kind}; neutral atom, the ion's "
            "charge state can change it)")


def draw(ax, fit, known, unit_override=None, ion=None):
    """Draw fit {value_s, err_s}, known (see nubase_known) and the ion's
    predicted value (see ion_known; None = left out) on ax."""
    ax.clear()
    v, e = fit["value_s"], fit["err_s"] or 0.0
    kv, ke = known.get("value_s"), known.get("err_s") or 0.0
    rel = known.get("relation", "=")
    unit, scale = unit_override or display_unit(v)

    # y range from everything drawn
    ys = [v - e, v + e]
    if kv is not None:
        ys += [kv - ke, kv + ke]
    extra = known.get("extra")
    if extra:
        ys.append(extra["value_s"])
    iv = (ion or {}).get("value_s")
    if iv is not None:
        ys += [ion["lo_s"], ion["hi_s"]]
    for h in (ion or {}).get("hyperfine") or []:
        ys += [h["lo"], h["hi"]]
    lo, hi = min(ys), max(ys)
    log = lo > 0 and hi / lo > 30
    if log:
        ax.set_yscale("log")
        ylim = (lo / 3.0, hi * 3.0)
    else:
        pad = 0.25 * (hi - lo) if hi > lo else 0.2 * abs(hi or 1.0)
        ylim = (max(lo - pad, 0.0), hi + pad)    # half-lives are positive

    def Y(x):                                   # seconds -> display unit
        return x / scale

    # this fit
    ax.axhspan(Y(v - e), Y(v + e), color=ACCENT, alpha=0.18, lw=0, label="This Fit ±1σ")
    ax.axhline(Y(v), color=ACCENT, lw=1, ls="--", alpha=0.7)
    ax.errorbar([0], [Y(v)], yerr=[Y(e)], fmt="o", color=ACCENT, ms=10, capsize=10,
                elinewidth=2.5, capthick=2.5, zorder=5)
    ax.text(0.08, Y(v), _fmt(v, e, unit, scale), va="center", fontsize=13)

    known_label = "Manual" if known["source"] == "manual" else "NUBASE2020"
    if kv is not None:
        if rel == "=" and ke:
            ax.axhspan(Y(kv - ke), Y(kv + ke), facecolor=KNOWN_BAND, alpha=0.18, lw=0,
                       label=f"{known_label} ±1σ")
            ax.axhspan(Y(kv - ke), Y(kv + ke), facecolor="none", edgecolor=KNOWN_BAND,
                       hatch="///", lw=0, alpha=0.5)
        if rel in "=~":
            ax.axhline(Y(kv), color=KNOWN, lw=1, ls="--", alpha=0.6)
            ax.errorbar([1], [Y(kv)], yerr=[Y(ke)] if ke else None, fmt="s",
                        color=KNOWN, ms=10, capsize=10, elinewidth=2.5, capthick=2.5,
                        mfc="white" if (known.get("systematics") or rel == "~") else KNOWN,
                        zorder=5)
            txt = ("≈ " if rel == "~" else "") + _fmt(kv, ke, unit, scale)
            if known.get("systematics"):
                txt += "  (systematics)"
            elif not ke:
                txt += "  (no uncertainty given)"
            ax.text(1.08, Y(kv), txt, va="center", fontsize=13)
        else:
            _limit(ax, 1, Y(kv), rel, f"{rel} {_fmt(kv, 0, *display_unit(kv))}", ylim, Y,
                   label=f"{known_label} limit")
    if extra:
        _limit(ax, 1.3, Y(extra["value_s"]), extra["relation"],
               f"{extra['relation']} {_fmt(extra['value_s'], 0, *display_unit(extra['value_s']))}"
               " (measured)",
               ylim, Y)
    if kv is None and not extra:
        ax.text(1, 0.5, (known.get("note") or "no known value").replace(" (", "\n("),
                ha="center", va="center", fontsize=12, color="#777", style="italic",
                transform=ax.get_xaxis_transform())

    # this ion (charge state): NUBASE scaled for its electrons
    ion_tick = "This Ion"
    if ion is not None:
        ion_tick = f"This Ion ({ion['q']}+)" if ion.get("q") else "This Ion"
        if iv is not None:
            lo_i, hi_i = ion["lo_s"], ion["hi_s"]
            ax.axhspan(Y(lo_i), Y(hi_i), facecolor=ION_BAND, alpha=0.12, lw=0,
                       label="This Ion 68 %")
            ax.axhspan(Y(lo_i), Y(hi_i), facecolor="none", edgecolor=ION_BAND,
                       hatch="\\\\", lw=0, alpha=0.45)
            ax.axhline(Y(iv), color=ION, lw=1, ls=":", alpha=0.7)
            ax.errorbar([2], [Y(iv)], yerr=[[Y(iv - lo_i)], [Y(hi_i - iv)]], fmt="D",
                        color=ION, ms=9, capsize=10, elinewidth=2.5, capthick=2.5, zorder=5)
            up, dn = hi_i - iv, iv - lo_i
            if abs(up - dn) <= 0.1 * max(up, dn, 1e-300):
                txt = _fmt(iv, max(up, dn), unit, scale)
            else:
                txt = f"{iv / scale:.4g} +{up / scale:.2g} −{dn / scale:.2g} {unit}"
            ax.text(2.08, Y(iv), txt, va="center", fontsize=13)
            # H-like: the same for a single hyperfine state (core/hyperfine.py)
            for j, h in enumerate(ion.get("hyperfine") or []):
                x = 2.85 + 0.3 * j
                ax.errorbar([x], [Y(h["value"])], yerr=[[Y(h["value"] - h["lo"])],
                                                        [Y(h["hi"] - h["value"])]],
                            fmt="Dh"[j % 2], color=KNOWN_BAND, mfc="white", ms=8, capsize=6,
                            elinewidth=1.5, zorder=5, label=f"Hyperfine {h['label']}")
                ax.text(x, Y(h["hi"]), f"{h['text']}\n{h['label']}", ha="center", va="bottom",
                        fontsize=9, color="#555")
        else:
            ax.text(2, 0.5, "No ion value\n(see the note below)",
                    ha="center", va="center", fontsize=12, color="#777", style="italic",
                    transform=ax.get_xaxis_transform())

    ax.set_ylim(Y(ylim[0]), Y(ylim[1]))
    n_hf = len((ion or {}).get("hyperfine") or []) if iv is not None else 0
    ax.set_xlim(XLIM[0], XLIM[1] + (0.3 * n_hf + 0.25 if n_hf else 0))
    ticks = [0, 1] + ([2] if ion is not None else [])
    labels = ["This Fit", known_label + (" Atom" if known_label == "NUBASE2020" else "")
              + (" (Systematics)" if known.get("systematics") else "")]
    if ion is not None:
        labels.append(ion_tick)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=14)
    ax.set_ylabel(f"$t_{{1/2}}$ (c.o.m.) [{unit}]", fontsize=15)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=11,
              frameon=False)


def _limit(ax, x, y, rel, text, ylim, Y, label=None):
    """A limit: a bar at the bound with an arrow pointing to the allowed side,
    and the allowed side lightly shaded."""
    up = rel == ">"
    lo, hi = (y, Y(ylim[1])) if up else (Y(ylim[0]), y)
    width = XLIM[1] - XLIM[0]
    ax.axhspan(lo, hi, xmin=(x - 0.15 - XLIM[0]) / width, xmax=(x + 0.15 - XLIM[0]) / width,
               facecolor=KNOWN_BAND, alpha=0.15, lw=0, label=label)
    ax.plot([x - 0.1, x + 0.1], [y, y], color=KNOWN, lw=3, zorder=5)
    ax.annotate("", xy=(x, y), xytext=(0, 55 if up else -55), textcoords="offset points",
                arrowprops=dict(arrowstyle="<|-", color=KNOWN, lw=2.5, mutation_scale=22))
    ax.text(x + 0.12, y, text, va="center", fontsize=12)


def open_compare_window(record, ion, format_title=None):
    """Open the comparison window for a standard decay fit record."""
    hl = record.get("result", {}).get("half_lives", {}).get("decay", {})
    fig = plt.figure(figsize=(11, 7.5))
    try:
        fig.canvas.manager.set_window_title(f"Half-Life Comparison · {ion}")
    except AttributeError:
        pass
    ax = fig.add_axes([0.13, 0.30, 0.82, 0.60])
    title = f"{ion}: Fitted vs Known Half-Life (c.o.m.)"
    ax.set_title(format_title(title) if format_title else title, fontsize=18, pad=34)
    notes = fig.text(0.13, 0.205, "", fontsize=10, color="#555", va="top", wrap=True)
    status = fig.text(0.13, 0.025, HINT, fontsize=10, color="#777")

    if hl.get("com_s") is None:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No c.o.m. half-life: this fit was run without γ.\n"
                "Set γ in the Decay Fit tab and run the fit again.",
                ha="center", va="center", fontsize=14, color="#777", transform=ax.transAxes)
        status.set_text("")
        fig.show()
        return fig

    fit = {"value_s": hl["com_s"], "err_s": hl.get("com_err_s")}
    unit = display_unit(fit["value_s"])
    nub = nubase_known(ion)
    ion_val = ion_known(ion)

    fig.text(0.13, 0.095, "Known $t_{1/2}$ (c.o.m.):", fontsize=13, va="center")
    tb_val = TextBox(fig.add_axes([0.37, 0.07, 0.16, 0.05]), "", initial="")
    fig.text(0.545, 0.095, "±", fontsize=15, va="center")
    tb_err = TextBox(fig.add_axes([0.57, 0.07, 0.13, 0.05]), "", initial="")
    btn = Button(fig.add_axes([0.73, 0.07, 0.22, 0.05]), "Use NUBASE2020",
                 color=PALE, hovercolor=ACCENT)
    for w in (tb_val, tb_err):
        w.text_disp.set_fontsize(13)
    btn.label.set_fontsize(12)

    def refresh(_=None):
        try:
            val = parse_manual(tb_val.text)
            err = parse_manual(tb_err.text, val[1] if val else "s") if val else None
        except ValueError as exc:
            status.set_text(f"✗ {exc}")
            status.set_color("#c0392b")
            fig.canvas.draw_idle()
            return
        if val is not None and val[0] <= 0:
            status.set_text("✗ the half-life must be positive")
            status.set_color("#c0392b")
            fig.canvas.draw_idle()
            return
        known = nub if val is None else {
            "source": "manual", "value_s": val[0], "err_s": abs(err[0]) if err else None,
            "relation": "=", "systematics": False, "extra": None}
        status.set_text(HINT)
        status.set_color("#777")
        draw(ax, fit, known, unit, ion=ion_val)
        ax.set_title(format_title(title) if format_title else title, fontsize=18, pad=34)
        first = (_describe(known) if (known["source"] == "manual"
                                      or known.get("value_s") is not None
                                      or known.get("extra"))
                 else known.get("note", ""))
        notes.set_text(first + "\n" + (ion_val.get("note") or ""))
        fig.canvas.draw_idle()

    def use_nubase(_e):
        tb_val.set_val("")
        tb_err.set_val("")
        refresh()

    tb_val.on_submit(refresh)
    tb_err.on_submit(refresh)
    btn.on_clicked(use_nubase)
    fig._compare_widgets = (tb_val, tb_err, btn)      # keep references (else they stop responding)
    refresh()

    known_txt = (nub.get("text") or nub.get("note") or "none")
    ion_txt = (f"{ion_val['value_s']:.4g} s (68 %: {ion_val['lo_s']:.4g} – {ion_val['hi_s']:.4g} s)"
               if ion_val.get("value_s") is not None else ion_val.get("note", "none"))
    print(f"Half-life comparison ({ion}): fit t½ (c.o.m.) = "
          f"{_fmt(fit['value_s'], fit['err_s'], *unit)}; NUBASE2020: {known_txt}; "
          f"this ion: {ion_txt}")
    fig.show()
    return fig
