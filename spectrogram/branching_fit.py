#!/usr/bin/env python3
"""
Branching fit: the decay of a parent line and the growth of each of its
daughter lines, every one fitted on its own (nothing shared between them),
to check the branching ratios of the decay channels.

    python branching_fit.py FILE --parent FMIN FMAX ION
                                 --daughter FMIN FMAX ION [--daughter ...]
                                 [--tmin T] [--tmax T] [--time-avg N] [--gamma G]
                                 [--title-full TEXT] [--baseline JSON --baseline-window A B]

Started from the spectrogram page's Decay Fit popout, "Branching Fit" tab.

Each box's power is integrated over its frequency window in every time frame
(as in decay_fit.py), over the common time range, with u = t − t_start:

    parent      I_P(u) = A_P·e^(−u/τ_P) + C_P
    daughter i  I_i(u) = C_i + A_i·(1 − e^(−u/τ_i))

each with its own free A, τ, C (two-pass fit with the error model of
decay_fit.py).  A daughter fed by this parent grows with the parent's TOTAL
decay constant, whatever its branch, so every τ_i should equal τ_P: the plot
compares them.  The branch is in the amplitude:

    raw ratio      A_i / A_P
    branching      b_i = (A_i / q_i²) / (A_P / q_P²)

(Schottky power per ion ∝ q²; f_rev² and detector-response differences
between lines a few kHz apart are negligible).  Both are shown, with the
value expected for this ion from the decay table (core/decay_modes.py).  The
b_i are not forced to add up to 1: their sum is reported.
Daughters that decay themselves are not modelled (pure growth).
"""

import os
import sys
import argparse
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.optimize import curve_fit

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(1, os.path.dirname(_HERE))

from core import baseline, logcapture, paths          # noqa: E402

if __name__ == "__main__":
    logcapture.start("decay_fit")

import decay_fit as df                                   # noqa: E402

ACCENT = "#f57d15"
PALE = "#fff4ec"
GREY = "#444444"
PARENT_C = "#1f6fb2"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("file")
    p.add_argument("--parent", nargs=3, required=True, metavar=("FMIN", "FMAX", "ION"),
                   help="parent box frequency window (Hz) and ion name ('-' if none)")
    p.add_argument("--daughter", nargs=3, action="append", required=True,
                   metavar=("FMIN", "FMAX", "ION"),
                   help="a daughter box (repeat for each channel); ion '-' if none")
    p.add_argument("--tmin", type=float, default=None)
    p.add_argument("--tmax", type=float, default=None)
    p.add_argument("--time-avg", type=int, default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--title-full", type=str, default=None)
    p.add_argument("--baseline", type=str, default=None)
    p.add_argument("--baseline-window", type=float, nargs=2, default=None)
    a = p.parse_args(argv)
    a.skip = [0, 0]
    a.baseline_params = None
    if a.baseline is not None:
        if a.baseline_window is None:
            sys.exit("Error: --baseline needs --baseline-window FMIN FMAX.")
        a.baseline_params = baseline.parse_params(json.loads(a.baseline))
    return a


# ---------------------------------------------------------------------------
# Fitting (each box on its own)
# ---------------------------------------------------------------------------

def _decay(u, A, tau, C):
    return A * np.exp(-u / tau) + C


def _growth(u, A, tau, C):
    return C + A * (1.0 - np.exp(-u / tau))


def fit_box(u, y, kind):
    """Two-pass fit (unweighted, then weighted with σ = a·f + b from the
    residuals, as decay_fit.py).  Several starting τ; lowest χ² kept.
    Returns dict A, tau, C (+ errors), chi2, ndf, sigma, model, error_model."""
    model = _decay if kind == "decay" else _growth
    span = max(u[-1] - u[0], 1e-9)
    n = len(u)
    if n < 4:
        raise df.FitError(f"only {n} time points in the fit range")
    k = max(1, n // 10)
    y0, y1 = float(np.mean(y[:k])), float(np.mean(y[-k:]))
    if kind == "decay":
        guess = lambda tau: [max(y0 - y1, 1e-30), tau, y1]
        bounds = ([0, 1e-9, -np.inf], [np.inf, np.inf, np.inf])
    else:
        guess = lambda tau: [y1 - y0, tau, y0]
        bounds = ([-np.inf, 1e-9, -np.inf], [np.inf, np.inf, np.inf])
    best = None
    for tau0 in (span / 10, span / 3, span, 3 * span):
        try:
            p1, _ = curve_fit(model, u, y, p0=guess(tau0), bounds=bounds, maxfev=20_000)
            sigma, ea, eb, ekind = df.estimate_error_model(u, y, p1, model)
            p2, cov = curve_fit(model, u, y, p0=p1, sigma=sigma, absolute_sigma=True,
                                bounds=bounds, maxfev=20_000)
        except (RuntimeError, ValueError):
            continue
        chi2 = float(np.sum(((y - model(u, *p2)) / sigma) ** 2))
        if best is None or chi2 < best["chi2"]:
            perr = np.sqrt(np.clip(np.diag(cov), 0, None))
            best = {"A": p2[0], "tau": p2[1], "C": p2[2], "dA": perr[0], "dtau": perr[1],
                    "dC": perr[2], "chi2": chi2, "ndf": n - 3, "sigma": sigma,
                    "model": model, "popt": p2,
                    "error_model": f"σ = {ea:.3g}·I + {eb:.3g}" if ekind == "linear"
                                   else f"σ = {eb:.3g} (constant)"}
    if best is None:
        raise df.FitError(f"the {kind} fit did not converge")
    return best


def _charge(ion):
    try:
        from core import decay_modes
        p = decay_modes.parse_ion(ion)
        return p["q"] if p else None
    except Exception:
        return None


def expected_branches(parent_ion, daughter_ions):
    """{daughter ion: (expected % for this ion or None, how)} from the decay
    table of the parent (all channels leading to that ion, summed)."""
    out = {d: (None, "") for d in daughter_ions}
    if not parent_ion:
        return out, ""
    try:
        from core import decay_modes
        t = decay_modes.decay_table(parent_ion)
    except Exception as exc:
        return out, f"no expected values: {exc}"
    for d in daughter_ions:
        rows = [r for r in t["rows"] if r.get("daughter") and r["daughter"] == d]
        if not rows:
            out[d] = (None, "not a decay channel of the parent in the table")
            continue
        probs = [r["prob"] for r in rows]
        chans = " + ".join(r["channel"] for r in rows)
        if any(p is None for p in probs):
            out[d] = (None, f"{chans}: branch unknown")
        else:
            out[d] = (float(sum(probs)), chans)
    return out, ""


# ---------------------------------------------------------------------------

def run(args):
    n_avg = args.time_avg if (args.time_avg and args.time_avg > 1) else 1
    freq, time, power = df.load_data(args)
    boxes = [("Parent", float(args.parent[0]), float(args.parent[1]), args.parent[2])]
    for i, d in enumerate(args.daughter, 1):
        boxes.append((f"D{i}", float(d[0]), float(d[1]), d[2]))
    boxes = [(n, min(a, b), max(a, b), "" if ion in ("-", "") else ion.strip())
             for n, a, b, ion in boxes]

    fits = []
    for name, f0, f1, ion in boxes:
        t, I, nb = df._window_intensity(freq, power, time, f0, f1, n_avg, args.skip)
        m = np.ones(len(t), bool)
        if args.tmin is not None:
            m &= t >= args.tmin
        if args.tmax is not None:
            m &= t <= args.tmax
        t, I = t[m], I[m]
        if len(t) < 4:
            raise df.FitError(f"{name}: only {len(t)} time frames in the fit range")
        fits.append({"name": name, "f0": f0, "f1": f1, "ion": ion, "t": t, "I": I, "bins": nb})
    t_start = fits[0]["t"][0]
    for f in fits:
        f["u"] = f["t"] - t_start
        f["fit"] = fit_box(f["u"], f["I"], "decay" if f["name"] == "Parent" else "growth")
        f["q"] = _charge(f["ion"]) if f["ion"] else None

    par = fits[0]
    exp, exp_note = expected_branches(par["ion"], [f["ion"] for f in fits[1:] if f["ion"]])
    g = args.gamma
    ln2 = np.log(2)
    rows = []
    for f in fits:
        r = f["fit"]
        hl, dhl = r["tau"] * ln2, r["dtau"] * ln2
        row = {"box": f["name"], "ion": f["ion"], "q": f["q"],
               "window_hz": [f["f0"], f["f1"]], "A": r["A"], "dA": r["dA"], "tau_s": r["tau"],
               "dtau_s": r["dtau"], "C": r["C"], "dC": r["dC"],
               "halflife_lab_s": hl, "halflife_lab_err_s": dhl,
               "halflife_com_s": hl / g if g else None,
               "halflife_com_err_s": dhl / g if g else None,
               "chi2": r["chi2"], "ndf": r["ndf"], "error_model": r["error_model"]}
        if f is not par:
            A, dA, Ap, dAp = r["A"], r["dA"], par["fit"]["A"], par["fit"]["dA"]
            raw = A / Ap if Ap else np.nan
            draw = abs(raw) * np.hypot(dA / A if A else 0, dAp / Ap if Ap else 0)
            row["ratio_raw"], row["ratio_raw_err"] = raw, draw
            if f["q"] and par["q"]:
                fac = (par["q"] / f["q"]) ** 2
                row["branch"], row["branch_err"] = raw * fac, draw * fac
            else:
                row["branch"] = row["branch_err"] = None
            # growth rate vs the parent's decay rate
            dt = r["tau"] - par["fit"]["tau"]
            st = np.hypot(r["dtau"], par["fit"]["dtau"])
            row["tau_diff_sigma"] = dt / st if st > 0 else None
            e = exp.get(f["ion"], (None, ""))
            row["expected_pct"], row["expected_how"] = e
        rows.append(row)
    return fits, rows, exp_note


def _pct(x, dx=None):
    if x is None or not np.isfinite(x):
        return "–"
    s = f"{100 * x:.3g}"
    if dx is not None and np.isfinite(dx) and dx > 0:
        s += f" ± {100 * dx:.2g}"
    return s + " %"


def report(rows, gamma):
    print("\nBranching fit (each box fitted on its own):")
    for r in rows:
        hl = df.format_time(r["halflife_lab_s"], r["halflife_lab_err_s"])
        com = (f", c.o.m. {df.format_time(r['halflife_com_s'], r['halflife_com_err_s'])}"
               if gamma else "")
        print(f"  {r['box']:<7} {r['ion'] or '(no ion)':<12} t½ lab {hl}{com}; "
              f"A = {df.format_value(r['A'], r['dA'])}; χ²/ndf = {r['chi2']:.1f}/{r['ndf']}")
        if r["box"] != "Parent":
            ts = r.get("tau_diff_sigma")
            print(f"          growth τ vs parent τ: {ts:+.1f} σ" if ts is not None else "")
            ex = r.get("expected_pct")
            print(f"          A/A_P = {_pct(r['ratio_raw'], r['ratio_raw_err'])}; "
                  f"q²-corrected b = {_pct(r['branch'], r['branch_err'])}; "
                  f"expected {f'{ex:.3g} %' if ex is not None else '–'}")
    d = [r for r in rows if r["box"] != "Parent"]
    sb = [r["branch"] for r in d if r.get("branch") is not None]
    if sb:
        e = np.sqrt(sum((r["branch_err"] or 0) ** 2 for r in d if r.get("branch") is not None))
        print(f"  Σ b (q²-corrected) = {_pct(sum(sb), e)}")


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot(args, fits, rows, exp_note):
    fmt = df.format_title_mathtext
    nb = len(fits)
    ncol = min(3, nb)
    nrow_top = int(np.ceil(nb / ncol))
    fig = plt.figure(figsize=(5.2 * ncol + 1, 3.6 * nrow_top + 4.6))
    try:
        fig.canvas.manager.set_window_title("Branching Fit")
    except AttributeError:
        pass
    gs = GridSpec(nrow_top + 1, 2 * ncol, figure=fig,
                  height_ratios=[1] * nrow_top + [1.25], hspace=0.55, wspace=0.6,
                  top=0.88, bottom=0.08, left=0.06, right=0.98)
    title = args.title_full or (f"Branching Fit: {fits[0]['ion'] or 'parent'} → " +
                                ", ".join(f["ion"] or f["name"] for f in fits[1:]))
    fig.suptitle(fmt(title), fontsize=17, y=0.975)
    g = args.gamma
    for k, (f, r) in enumerate(zip(fits, rows)):
        ax = fig.add_subplot(gs[k // ncol, 2 * (k % ncol): 2 * (k % ncol) + 2])
        fit = f["fit"]
        col = PARENT_C if f["name"] == "Parent" else ACCENT
        ax.errorbar(f["t"], f["I"], yerr=fit["sigma"], fmt="o", ms=3, color="black",
                    ecolor="#888", elinewidth=0.8, capsize=0)
        uu = np.linspace(f["u"][0], f["u"][-1], 400)
        ax.plot(uu + (f["t"][0] - f["u"][0]), fit["model"](uu, *fit["popt"]), color=col, lw=2)
        lbl = f["name"] + (f": {f['ion']}" if f["ion"] else "")
        ax.set_title(fmt(lbl), fontsize=12, color=col)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Integrated Power (arb. units)")
        ax.grid(color="#dddddd")
        hl = df.format_time(r["halflife_lab_s"], r["halflife_lab_err_s"])
        txt = [f"$t_{{1/2}}$ (lab) = {hl}"]
        if g:
            txt.append(f"$t_{{1/2}}$ (c.o.m.) = "
                       f"{df.format_time(r['halflife_com_s'], r['halflife_com_err_s'])}")
        txt.append(f"A = {df.format_value(r['A'], r['dA'])}")
        txt.append(f"$\\chi^2$/ndf = {r['chi2']:.1f}/{r['ndf']}")
        if f["name"] != "Parent" and r.get("tau_diff_sigma") is not None:
            txt.append(f"τ vs parent: {r['tau_diff_sigma']:+.1f}σ")
        ax.text(0.98, 0.97 if f["name"] == "Parent" else 0.05,
                "\n".join(txt), transform=ax.transAxes, fontsize=9,
                ha="right", va="top" if f["name"] == "Parent" else "bottom",
                bbox=dict(boxstyle="round", facecolor="white", edgecolor="#bbbbbb", alpha=0.9))

    # summary 1: half-lives (decay of the parent, growth of each daughter)
    ax1 = fig.add_subplot(gs[nrow_top, :ncol])
    key, err = ("halflife_com_s", "halflife_com_err_s") if g else ("halflife_lab_s",
                                                                    "halflife_lab_err_s")
    xs = np.arange(len(rows))
    vals = np.array([r[key] for r in rows])
    errs = np.array([r[err] for r in rows])
    unit, scale = ("min", 60.0) if np.nanmax(vals) >= 60 else ("s", 1.0)
    p0, dp0 = vals[0] / scale, errs[0] / scale
    ax1.axhspan(p0 - dp0, p0 + dp0, color=PARENT_C, alpha=0.12, lw=0, label="Parent ±1σ")
    ax1.axhline(p0, color=PARENT_C, lw=1, ls="--", alpha=0.7)
    for x, v, e, r in zip(xs, vals / scale, errs / scale, rows):
        c = PARENT_C if r["box"] == "Parent" else ACCENT
        ax1.errorbar([x], [v], yerr=[e], fmt="o" if r["box"] == "Parent" else "s", color=c,
                     ms=8, capsize=6, elinewidth=2)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([fmt(r["box"] + ("\n" + r["ion"] if r["ion"] else "")) for r in rows],
                        fontsize=9)
    ax1.set_ylabel(f"$t_{{1/2}}$ ({'c.o.m.' if g else 'lab'}) [{unit}]")
    ax1.set_title("Parent Decay vs Daughter Growth Half-Lives", fontsize=12)
    ax1.grid(axis="y", color="#dddddd")
    ax1.legend(fontsize=9, loc="best")

    # summary 2: branching ratios
    ax2 = fig.add_subplot(gs[nrow_top, ncol:])
    d = rows[1:]
    xs = np.arange(len(d))
    for x, r in zip(xs, d):
        if np.isfinite(r["ratio_raw"]):
            ax2.errorbar([x - 0.15], [100 * r["ratio_raw"]], yerr=[100 * r["ratio_raw_err"]],
                         fmt="o", mfc="white", color=ACCENT, ms=8, capsize=5, elinewidth=1.5,
                         label="A/A_P (raw)" if x == 0 else None)
        if r.get("branch") is not None:
            ax2.errorbar([x], [100 * r["branch"]], yerr=[100 * r["branch_err"]], fmt="o",
                         color=ACCENT, ms=8, capsize=5, elinewidth=2,
                         label="b (q²-corrected)" if x == 0 else None)
        if r.get("expected_pct") is not None:
            ax2.plot([x + 0.15], [r["expected_pct"]], "s", color=GREY, ms=8,
                     label="Expected (this ion)" if x == 0 else None)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([fmt(r["box"] + ("\n" + r["ion"] if r["ion"] else "")) for r in d],
                        fontsize=9)
    ax2.set_ylabel("Branch (%)")
    ax2.set_xlim(-0.6, len(d) - 0.4)
    ax2.axhline(0, color="#bbbbbb", lw=1)
    ax2.grid(axis="y", color="#dddddd")
    sb = [r["branch"] for r in d if r.get("branch") is not None]
    s_txt = ""
    if sb:
        e = np.sqrt(sum((r["branch_err"] or 0) ** 2 for r in d if r.get("branch") is not None))
        s_txt = f"Σ b = {_pct(sum(sb), e)}"
    ax2.set_title("Branching Ratios" + (f"   ({s_txt})" if s_txt else ""), fontsize=12)
    h, l = ax2.get_legend_handles_labels()
    if h:
        ax2.legend(h, l, fontsize=9, loc="best")
    notes = ["Each box fitted on its own: parent A·e^(−u/τ) + C, daughters C + A·(1 − e^(−u/τ)), "
             "u = t − t_start. b = (A/q²)/(A_P/q_P²); not forced to add up to 1."]
    if exp_note:
        notes.append(exp_note)
    miss = [r["box"] for r in d if r.get("branch") is None]
    if miss:
        notes.append("No q²-corrected value for " + ", ".join(miss) +
                     " (ion name missing on that box or on the parent).")
    fig.text(0.06, 0.012, "  ".join(notes), fontsize=8.5, color="#555", wrap=True)
    return fig


def make_record(args, rows):
    return {
        "format": df.FIT_RECORD_FORMAT, "version": df.FIT_RECORD_VERSION, "saved": None,
        "experiment": paths.experiment(), "file": os.path.abspath(args.file),
        "label": args.title_full or "", "mode": "branching",
        "model": "parent A·exp(-u/τ)+C; daughters C+A·(1-exp(-u/τ)); each fitted on its own",
        "settings": {"tmin_s": args.tmin, "tmax_s": args.tmax, "time_avg": args.time_avg,
                     "gamma": args.gamma,
                     "baseline": ({"method": baseline.METHOD, "params": args.baseline_params,
                                   "window_hz": list(args.baseline_window)}
                                  if args.baseline is not None else None)},
        "boxes": [{k: (None if (isinstance(v, float) and not np.isfinite(v)) else v)
                   for k, v in r.items()} for r in rows],
    }


def main():
    args = parse_args()
    if not os.path.isfile(args.file):
        sys.exit(f"Error: file not found — {args.file}")
    try:
        fits, rows, exp_note = run(args)
    except (df.FitError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    report(rows, args.gamma)
    fig = plot(args, fits, rows, exp_note)
    df.add_save_button(fig, make_record(args, rows))
    df.show_window()


if __name__ == "__main__":
    main()
