#!/usr/bin/env python3
"""
Branching fit: the decay of a parent line and the growth of each of its
daughter lines, every one fitted on its own (nothing shared between them),
to check the branching ratios of the decay channels.

    python branching_fit.py FILE --parent FMIN FMAX ION
                                 --daughter FMIN FMAX ION [--daughter ...]
                                 [--daughter-halflife S|auto|- ...]
                                 [--tmin T] [--tmax T] [--time-avg N] [--gamma G]
                                 [--title-full TEXT] [--baseline JSON --baseline-window A B]

Started from the spectrogram page's Decay Fit popout, "Branching Fit" tab.

Each box's power is integrated over its frequency window in every time frame
(as in decay_fit.py), over the common time range, with u = t − t_start:

    parent      I_P(u) = A_P·e^(−u/τ_P) + C_P
    daughter i  I_i(u) = B_i + D0_i·e^(−λ_i u)
                         + A_i·λ/(λ − λ_i)·(e^(−λ_i u) − e^(−λ u)),   λ = 1/τ_i

with λ_i the daughter's own decay constant in the lab, fixed from its known
half-life (rest frame × γ): B is a flat background, D0 the daughter ions
already there at the start (they decay too).  A keeps the meaning of the
flat model C + A·(1 − e^(−u/τ)), which is used when the daughter does not
decay (stable or T½ box cleared).  The daughter half-life is by default the
value for this ion (charge-state internal conversion, decay tables) when
known, else NUBASE2020 for the atom; the fit is also repeated with every
known value (atom and ion) for comparison.  Its uncertainty is put in A and
τ by refitting at the ends of its 68 % range.  Every fit has its own free
A, τ (two-pass fit with the error model of decay_fit.py).  A daughter fed by this parent grows with the parent's TOTAL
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
import re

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
    p.add_argument("--daughter-halflife", action="append", default=None, metavar="S",
                   help="the daughter's own half-life (rest frame, s), one per --daughter in "
                        "the same order: a number, 'auto' (ion value if known, else NUBASE "
                        "atom) or '-' (the daughter does not decay). Default: auto")
    p.add_argument("--width-scan", type=float, nargs=2, default=None, metavar=("STEP_HZ", "N"),
                   help="also refit while widening each box's outer edge (the edge away from "
                        "the other boxes) by 1..N × STEP_HZ, one box at a time; plotted in a "
                        "second window (A and b against the extra width)")
    p.add_argument("--hf-p", type=float, default=None, metavar="P",
                   help="H-like parent: share of alpha_K in the leading electron wave of "
                        "magnetic transitions for the hyperfine expected values (0..1; "
                        "default core/hyperfine.MAGNETIC_P = 1)")
    p.add_argument("--tmin", type=float, default=None)
    p.add_argument("--tmax", type=float, default=None)
    p.add_argument("--time-avg", type=int, default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--title-full", type=str, default=None)
    p.add_argument("--baseline", type=str, default=None)
    p.add_argument("--baseline-window", type=float, nargs=2, default=None)
    p.add_argument("--compare-baseline", type=str, default=None, metavar="JSON",
                   help="BrPLS parameters: also fit with the other background treatment "
                        "(with and without baseline subtraction; after subtraction both with "
                        "the daughters' flat background B free and fixed at 0), shown next "
                        "to the main fit.  Needs --baseline-window")
    a = p.parse_args(argv)
    a.skip = [0, 0]
    dh = a.daughter_halflife or []
    if len(dh) > len(a.daughter):
        sys.exit("Error: more --daughter-halflife than --daughter.")
    a.daughter_halflife = list(dh) + ["auto"] * (len(a.daughter) - len(dh))
    if a.width_scan is not None:
        step, n = a.width_scan
        if not step > 0 or not (1 <= n <= 50) or n != int(n):
            sys.exit("Error: --width-scan needs STEP_HZ > 0 and N = 1 … 50.")
        a.width_scan = (float(step), int(n))
    a.baseline_params = None
    if a.baseline is not None:
        if a.baseline_window is None:
            sys.exit("Error: --baseline needs --baseline-window FMIN FMAX.")
        a.baseline_params = baseline.parse_params(json.loads(a.baseline))
    a.compare_params = None
    if a.compare_baseline is not None:
        if a.baseline_window is None:
            sys.exit("Error: --compare-baseline needs --baseline-window FMIN FMAX.")
        a.compare_params = (a.baseline_params if a.baseline_params is not None
                            else baseline.parse_params(json.loads(a.compare_baseline)))
    return a


# ---------------------------------------------------------------------------
# Fitting (each box on its own)
# ---------------------------------------------------------------------------

def _decay(u, A, tau, C):
    return A * np.exp(-u / tau) + C


def _growth(u, A, tau, C):
    return C + A * (1.0 - np.exp(-u / tau))


def growth_model(lam_d):
    """Growth of a daughter that decays itself (λ_D, lab frame, 1/s):

        B + D0·e^(−λ_D u) + A·λ_P/(λ_P − λ_D)·(e^(−λ_D u) − e^(−λ_P u)),  λ_P = 1/τ

    B: flat background; D0: daughter ions already there at u = 0 (they decay);
    A: the same growth amplitude as in C + A(1 − e^(−u/τ)) (the two agree for
    λ_D = 0), so A/A_P still measures the branch.  λ_D = 0 gives the flat
    model (B and D0 cannot be told apart, so one constant C)."""
    if not lam_d:
        return _growth

    def model(u, A, tau, B, D0):
        lp = 1.0 / tau
        d = lp - lam_d
        ed, ep = np.exp(-lam_d * u), np.exp(-lp * u)
        if abs(d) > 1e-9 * lp:
            g = lp / d * (ed - ep)
        else:                                   # λ_P = λ_D
            g = lp * u * ep
        return B + D0 * ed + A * g
    return model


def fit_box(u, y, kind, lam_d=0.0, start=None, fix_b=False):
    """Two-pass fit (unweighted, then weighted with σ = a·f + b from the
    residuals, as decay_fit.py).  Several starting τ; lowest χ² kept.
    kind "decay" (parent) or "growth" (daughter; lam_d = its own decay
    constant in the lab, 0 for none).  fix_b: daughter's flat background
    fixed at 0 (after baseline subtraction).  start: one set of starting
    values instead of the grid (used for the refits at T½ ± σ).
    Returns dict A, tau, C, B, D0 (+ errors), chi2, ndf, sigma, model, popt,
    error_model."""
    span = max(u[-1] - u[0], 1e-9)
    n = len(u)
    k = max(1, n // 10)
    y0, y1 = float(np.mean(y[:k])), float(np.mean(y[-k:]))
    taus = (span / 10, span / 3, span, 3 * span)
    inf = np.inf
    if kind == "decay":
        names, model = ["A", "tau", "C"], _decay
        starts = [[max(y0 - y1, 1e-30), t, y1] for t in taus]
        bounds = ([0, 1e-9, -inf], [inf, inf, inf])
    elif lam_d and not fix_b:
        names, model = ["A", "tau", "B", "D0"], growth_model(lam_d)
        starts = [[y1 - y0, t, f * y0, (1 - f) * y0] for t in taus for f in (0.0, 0.5, 0.9)]
        bounds = ([-inf, 1e-9, -inf, 0], [inf, inf, inf, inf])
    elif lam_d:
        full = growth_model(lam_d)
        names = ["A", "tau", "D0"]

        def model(u, A, tau, D0):
            return full(u, A, tau, 0.0, D0)
        starts = [[y1 - y0, t, max(y0, 0)] for t in taus]
        bounds = ([-inf, 1e-9, 0], [inf, inf, inf])
    elif not fix_b:
        names, model = ["A", "tau", "C"], _growth
        starts = [[y1 - y0, t, y0] for t in taus]
        bounds = ([-inf, 1e-9, -inf], [inf, inf, inf])
    else:
        names = ["A", "tau"]

        def model(u, A, tau):
            return _growth(u, A, tau, 0.0)
        starts = [[y1 - y0, t] for t in taus]
        bounds = ([-inf, 1e-9], [inf, inf])
    npar = len(names)
    if n < npar + 1:
        raise df.FitError(f"only {n} time points in the fit range")
    if start is not None:
        starts = [np.clip(start, [b + 1e-12 if np.isfinite(b) else b for b in bounds[0]],
                          bounds[1])]
    best = None
    for p0 in starts:
        try:
            p1, _ = curve_fit(model, u, y, p0=p0, bounds=bounds, maxfev=20_000)
            sigma, ea, eb, ekind = df.estimate_error_model(u, y, p1, model)
            p2, cov = curve_fit(model, u, y, p0=p1, sigma=sigma, absolute_sigma=True,
                                bounds=bounds, maxfev=20_000)
        except (RuntimeError, ValueError):
            continue
        chi2 = float(np.sum(((y - model(u, *p2)) / sigma) ** 2))
        if best is None or chi2 < best["chi2"]:
            perr = np.sqrt(np.clip(np.diag(cov), 0, None))
            best = {"chi2": chi2, "ndf": n - npar, "sigma": sigma, "model": model,
                    "popt": p2, "lam_d": lam_d, "fix_b": fix_b,
                    "error_model": f"σ = {ea:.3g}·I + {eb:.3g}" if ekind == "linear"
                                   else f"σ = {eb:.3g} (constant)"}
            for i, nm in enumerate(names):
                best[nm], best["d" + nm] = p2[i], perr[i]
            if kind == "growth":
                if "B" in names:                         # B + D0 together = C
                    best["C"] = p2[2] + p2[3]
                    best["dC"] = float(np.sqrt(max(cov[2, 2] + cov[3, 3] + 2 * cov[2, 3], 0)))
                elif "D0" in names:                      # B fixed at 0
                    best.update(B=0.0, dB=0.0, C=best["D0"], dC=best["dD0"])
                elif "C" not in names:                   # flat model, C fixed at 0
                    best.update(C=0.0, dC=0.0)
    if best is None:
        raise df.FitError(f"the {kind} fit did not converge")
    return best


# ---------------------------------------------------------------------------
# The daughter's own half-life
# ---------------------------------------------------------------------------

_SRC_LABEL = {"atom": "NUBASE atom", "ion": "this ion", "manual": "typed in", "none": "none"}


def daughter_halflives(ion, setting):
    """Which half-lives to fit a daughter's growth with.

    setting: the --daughter-halflife value (number in s, 'auto' or '-').
    Returns (main, variants, notes): main is the one the plots use; variants
    are every known value (atom, ion) plus main if it is typed in.  Each is a
    dict source, value_s (rest frame; None = no decay), lo_s, hi_s, text."""
    notes = []
    known = {"atom": {"usable": False, "note": "no ion name"},
             "ion": {"usable": False, "note": "no ion name"}}
    if ion:
        try:
            from core import decay_modes
            known = decay_modes.known_halflives(ion)
        except Exception as exc:                       # noqa: BLE001
            notes.append(f"{ion}: known half-lives not available ({exc})")

    def entry(src):
        k = known[src]
        v = k["value_s"]
        if v is not None and not np.isfinite(v):         # stable
            return {"source": src, "value_s": None, "lo_s": None, "hi_s": None,
                    "text": "stable"}
        lo, hi = k.get("lo_s"), k.get("hi_s")
        text = k.get("text", "")
        if src == "atom" and v:
            text = df.format_time(v, (hi - lo) / 2 if lo is not None and hi is not None else None)
        return {"source": src, "value_s": v, "lo_s": lo, "hi_s": hi, "text": text}

    variants = [entry(s) for s in ("atom", "ion") if known[s].get("usable")]
    for s in ("atom", "ion"):
        if not known[s].get("usable") and ion:
            why = str(known[s].get("note") or "").split(";")[0]
            if s == "ion" and known["atom"].get("usable"):
                notes.append(f"{ion}: half-life not corrected for the charge state, because {why}.")
            else:
                what = "charge-state (ion)" if s == "ion" else "NUBASE atom"
                notes.append(f"{ion}: no {what} half-life ({why})")
        elif known[s].get("note") and s == "atom" and known[s]["note"] != "stable":
            notes.append(f"{ion}: NUBASE half-life {known[s]['note']}")
    setting = str(setting).strip().lower()
    if setting in ("-", "", "none"):
        main = {"source": "none", "value_s": None, "lo_s": None, "hi_s": None, "text": ""}
    elif setting == "auto":
        main = (next((v for v in variants if v["source"] == "ion"), None)
                or next((v for v in variants if v["source"] == "atom"), None)
                or {"source": "none", "value_s": None, "lo_s": None, "hi_s": None, "text": ""})
    else:
        val = float(setting)
        if not val > 0:
            raise ValueError(f"daughter half-life must be > 0 s (got {setting})")
        main = next((v for v in variants if v["value_s"]
                     and abs(v["value_s"] - val) <= 1e-4 * val), None)
        if main is None:
            main = {"source": "manual", "value_s": val, "lo_s": None, "hi_s": None,
                    "text": df.format_time(val, None)}
            variants.append(main)
    if not variants or all(v["value_s"] is None for v in variants):
        variants = [v for v in variants if v is main] or [main]
    return main, variants, notes


def _lam_lab(thalf_rest, gamma):
    if thalf_rest is None:
        return 0.0
    if not gamma:
        raise df.FitError("γ is needed to turn the daughter's half-life into the lab frame "
                          "(fill in γ, or clear the daughter T½ boxes)")
    return np.log(2) / (thalf_rest * gamma)


def fit_daughter(u, y, hl, gamma, fix_b=False):
    """Growth fit with the daughter half-life hl (an entry of
    daughter_halflives) fixed, plus the shift of A and τ when that half-life
    is moved to the ends of its 68 % range (its uncertainty)."""
    fit = fit_box(u, y, "growth", _lam_lab(hl["value_s"], gamma), fix_b=fix_b)
    fit["thalf_d"] = hl
    fit["dA_th"] = fit["dtau_th"] = 0.0
    if hl["value_s"] is not None and hl.get("lo_s") is not None and hl.get("hi_s") is not None:
        ends = []
        for t in (hl["lo_s"], hl["hi_s"]):
            try:
                ends.append(fit_box(u, y, "growth", _lam_lab(t, gamma), start=fit["popt"],
                                    fix_b=fix_b))
            except df.FitError:
                pass
        if len(ends) == 2:
            fit["dA_th"] = abs(ends[1]["A"] - ends[0]["A"]) / 2
            fit["dtau_th"] = abs(ends[1]["tau"] - ends[0]["tau"]) / 2
    return fit


def _charge(ion):
    try:
        from core import decay_modes
        p = decay_modes.parse_ion(ion)
        return p["q"] if p else None
    except Exception:
        return None


def expected_branches(parent_ion, daughter_ions, p_mag=None, hf_out=None):
    """{daughter ion: (expected % for this ion or None, how)} from the decay
    table of the parent (all channels leading to that ion, summed).
    hf_out: if a dict, filled with {daughter ion: [{label, pct}]}, the same
    for an H-like parent in a single hyperfine state (core/hyperfine.py), and
    "_notes": [text]."""
    out = {d: (None, "") for d in daughter_ions}
    if not parent_ion:
        return out, ""
    try:
        from core import decay_modes
        t = decay_modes.decay_table(parent_ion, p_mag)
    except Exception as exc:
        return out, f"no expected values: {exc}"
    if hf_out is not None:
        hfo = t.get("hyperfine") or {}
        if hfo.get("available"):
            for d in daughter_ions:
                rows = [r for r in t["rows"] if r.get("daughter") and r["daughter"] == d]
                sums = {}
                for r in rows:
                    for x in r.get("prob_hf") or []:
                        sums[x["label"]] = sums.get(x["label"], 0.0) + x["prob"]
                if rows and all(r.get("prob_hf") for r in rows):
                    hf_out[d] = [{"label": k, "pct": v} for k, v in sums.items()]
            hf_out["_notes"] = (["Hyperfine expected values (filled grey diamond / hexagon): the "
                                 "H-like parent in a single hyperfine state (core/hyperfine.py)."]
                                + ([f"Magnetic moment: {hfo['moment']['text']}."]
                                   if hfo.get("moment") else [])
                                + [n[:1].upper() + n[1:] + "." for n in hfo.get("notes") or []])
        elif hfo:
            hf_out["_notes"] = [f"Hyperfine values not calculated: {hfo.get('reason')}."]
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
    boxes = [("Parent", float(args.parent[0]), float(args.parent[1]), args.parent[2], None)]
    for i, (d, th) in enumerate(zip(args.daughter, args.daughter_halflife), 1):
        boxes.append((f"D{i}", float(d[0]), float(d[1]), d[2], th))
    boxes = [(n, min(a, b), max(a, b), "" if ion in ("-", "") else ion.strip(), th)
             for n, a, b, ion, th in boxes]

    def integrate(freq, power, name, f0, f1):
        t, I, nb = df._window_intensity(freq, power, time, f0, f1, n_avg, args.skip)
        m = np.ones(len(t), bool)
        if args.tmin is not None:
            m &= t >= args.tmin
        if args.tmax is not None:
            m &= t <= args.tmax
        t, I = t[m], I[m]
        if len(t) < 4:
            raise df.FitError(f"{name}: only {len(t)} time frames in the fit range")
        return t, I, nb

    fits = []
    for name, f0, f1, ion, th in boxes:
        t, I, nb = integrate(freq, power, name, f0, f1)
        fits.append({"name": name, "f0": f0, "f1": f1, "ion": ion, "t": t, "I": I, "bins": nb,
                     "th_setting": th})
    t_start = fits[0]["t"][0]
    hl_notes = []
    for f in fits:
        f["u"] = f["t"] - t_start
        f["q"] = _charge(f["ion"]) if f["ion"] else None
        if f["name"] == "Parent":
            f["fit"] = fit_box(f["u"], f["I"], "decay")
            continue
        main, variants, notes = daughter_halflives(f["ion"], f["th_setting"])
        hl_notes += notes
        f["fit"] = fit_daughter(f["u"], f["I"], main, args.gamma)
        f["variants"] = []
        for v in variants:
            if v is main:
                f["variants"].append(f["fit"])
                continue
            try:
                f["variants"].append(fit_daughter(f["u"], f["I"], v, args.gamma))
            except df.FitError as exc:
                hl_notes.append(f"{f['name']}: fit with the {_SRC_LABEL[v['source']]} "
                                f"half-life failed ({exc})")

    bg = compare_backgrounds(args, fits, integrate, time) if args.compare_params else []
    if args.width_scan:
        fits[0]["scan"] = width_scan(args, fits, integrate, freq, power)

    par = fits[0]
    hf_exp = {}
    exp, exp_note = expected_branches(par["ion"], [f["ion"] for f in fits[1:] if f["ion"]],
                                      getattr(args, "hf_p", None), hf_exp)
    g = args.gamma
    ln2 = np.log(2)
    rows = []
    for f in fits:
        r = f["fit"]
        dtau = float(np.hypot(r["dtau"], r.get("dtau_th", 0.0)))
        hl, dhl = r["tau"] * ln2, dtau * ln2
        row = {"box": f["name"], "ion": f["ion"], "q": f["q"],
               "window_hz": [f["f0"], f["f1"]], "A": r["A"],
               "dA": float(np.hypot(r["dA"], r.get("dA_th", 0.0))), "tau_s": r["tau"],
               "dtau_s": dtau, "C": r["C"], "dC": r["dC"],
               "halflife_lab_s": hl, "halflife_lab_err_s": dhl,
               "halflife_com_s": hl / g if g else None,
               "halflife_com_err_s": dhl / g if g else None,
               "chi2": r["chi2"], "ndf": r["ndf"], "error_model": r["error_model"]}
        if f is not par:
            row.update(_daughter_numbers(r, par, f))
            th = r["thalf_d"]
            row["daughter_halflife"] = {"source": th["source"], "rest_s": th["value_s"],
                                        "lo_s": th["lo_s"], "hi_s": th["hi_s"],
                                        "text": th["text"]}
            if "B" in r:
                row.update(B=r["B"], dB=r["dB"], D0=r["D0"], dD0=r["dD0"])
            row["dA_from_daughter_halflife"] = r["dA_th"]
            row["variants"] = []
            for v in f["variants"]:
                vv = _daughter_numbers(v, par, f)
                vv.update(source=v["thalf_d"]["source"], rest_s=v["thalf_d"]["value_s"],
                          text=v["thalf_d"]["text"], main=v is r,
                          halflife_lab_s=v["tau"] * ln2,
                          halflife_lab_err_s=float(np.hypot(v["dtau"], v["dtau_th"])) * ln2,
                          chi2=v["chi2"], ndf=v["ndf"])
                row["variants"].append(vv)
            e = exp.get(f["ion"], (None, ""))
            row["expected_pct"], row["expected_how"] = e
            if hf_exp.get(f["ion"]):
                row["expected_hf"] = hf_exp[f["ion"]]
        if bg:
            row["backgrounds"] = [b["rows"][len(rows)] for b in bg]
        rows.append(row)
    if hl_notes:
        exp_note = "  ".join(([exp_note] if exp_note else []) + hl_notes)
    if hf_exp.get("_notes"):
        exp_note = "  ".join(([exp_note] if exp_note else []) + hf_exp["_notes"])
    return fits, rows, exp_note


def width_scan(args, fits, integrate, freq, power):
    """Refit each box with its outer edge moved out by k × step (k = 0 … N),
    the other boxes as they are.  Outer edge: for a daughter the edge away
    from the parent; for the parent the edge away from the daughters (both
    edges if there are daughters on both sides).  Daughters keep their main
    half-life (no refits at T½ ± σ).  Returns {"step", "n", "boxes": [{name,
    ion, edges, extra_hz, A, dA, branch: {Dk: (values, errors)}, overlap_hz}]}."""
    step, n = args.width_scan
    par = fits[0]
    pc = (par["f0"] + par["f1"]) / 2
    dsides = {np.sign((f["f0"] + f["f1"]) / 2 - pc) for f in fits[1:]}
    fmin, fmax = float(np.min(freq)), float(np.max(freq))
    t0 = par["t"][0]
    out = {"step": step, "n": n, "boxes": []}
    for i, f in enumerate(fits):
        if f is par:
            edges = ("lo", "hi") if len(dsides) > 1 else (("lo",) if 1 in dsides else ("hi",))
        else:
            edges = ("hi",) if (f["f0"] + f["f1"]) / 2 > pc else ("lo",)
        others = [(g["f0"], g["f1"]) for g in fits if g is not f]
        item = {"name": f["name"], "ion": f["ion"], "edges": list(edges), "extra_hz": [],
                "A": [], "dA": [], "branch": {g["name"]: ([], []) for g in fits[1:]},
                "overlap_hz": None, "notes": []}
        for k in range(n + 1):
            e = k * step
            f0 = f["f0"] - (e if "lo" in edges else 0)
            f1 = f["f1"] + (e if "hi" in edges else 0)
            if f0 < fmin or f1 > fmax:
                item["notes"].append(f"stopped at +{(k - 1) * step:g} Hz: end of the file's "
                                     "frequency range")
                break
            if item["overlap_hz"] is None and any(f0 < b1 and f1 > b0 for b0, b1 in others):
                item["overlap_hz"] = e
            try:
                if k == 0:
                    fit = f["fit"]
                else:
                    t, I, _ = integrate(freq, power, f["name"], f0, f1)
                    u = t - t0
                    fit = (fit_box(u, I, "decay") if f is par else
                           fit_box(u, I, "growth", f["fit"]["lam_d"]))
                    fit.setdefault("dA_th", 0.0)
                    fit.setdefault("dtau_th", 0.0)
            except df.FitError as exc:
                item["notes"].append(f"+{e:g} Hz: {exc}")
                continue
            item["extra_hz"].append(e)
            item["A"].append(fit["A"])
            item["dA"].append(float(np.hypot(fit["dA"], fit.get("dA_th", 0.0))))
            pfit = fit if f is par else par["fit"]
            for g in fits[1:]:
                gfit = fit if g is f else g["fit"]
                num = _daughter_numbers(gfit, {"fit": pfit, "q": par["q"]}, g)
                key = "branch" if num["branch"] is not None else "ratio_raw"
                item["branch"][g["name"]][0].append(num[key])
                item["branch"][g["name"]][1].append(num[key + "_err"])
        out["boxes"].append(item)
    return out


def plot_width_scan(args, fits, scan):
    """Second window: A and b against the extra width of each box."""
    fmt = df.format_title_mathtext
    nb = len(scan["boxes"])
    fig, axs = plt.subplots(2, nb, figsize=(4.6 * nb + 1, 7.6), squeeze=False)
    try:
        fig.canvas.manager.set_window_title("Box Width Scan")
    except AttributeError:
        pass
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.08, right=0.98, hspace=0.45, wspace=0.35)
    fig.suptitle("Box Width Scan: each box widened on its own (outer edge)", fontsize=15, y=0.97)
    q_ok = bool(fits[0]["q"]) and all(f["q"] for f in fits[1:])
    for j, b in enumerate(scan["boxes"]):
        col = PARENT_C if b["name"] == "Parent" else ACCENT
        x = np.array(b["extra_hz"])
        A, dA = np.array(b["A"]), np.array(b["dA"])
        a0 = A[0] if len(A) else np.nan
        ax = axs[0][j]
        ax.errorbar(x, 100 * A / a0, yerr=100 * dA / abs(a0), fmt="o-", color=col, ms=5,
                    capsize=3, lw=1.2)
        ax.axhline(100, color="#bbbbbb", lw=1)
        edge = {"lo": "lower", "hi": "upper"}
        ax.set_title(fmt(f"{b['name']}" + (f": {b['ion']}" if b["ion"] else "")) +
                     f"\n({' and '.join(edge[e] for e in b['edges'])} edge moved)",
                     fontsize=11, color=col)
        ax.set_xlabel("Extra width (Hz)")
        ax.set_ylabel("A / A(drawn box) (%)")
        ax.grid(color="#dddddd")
        ax2 = axs[1][j]
        own = [(dn, ve) for dn, ve in b["branch"].items()
               if b["name"] == "Parent" or dn == b["name"]]
        for k, (dn, (v, e)) in enumerate(own):
            if not v:
                continue
            ax2.errorbar(x[:len(v)], 100 * np.array(v), yerr=100 * np.array(e), fmt="s-",
                         ms=5, capsize=3, lw=1.2, color=ACCENT if k == 0 else GREY,
                         label=dn)
        ax2.set_xlabel("Extra width (Hz)")
        ax2.set_ylabel(("b (q²-corrected)" if q_ok else "A/A_P (raw)") + " (%)")
        ax2.grid(color="#dddddd")
        if len(own) > 1:
            ax2.legend(fontsize=8, loc="best")
        for a in (ax, ax2):
            if b["overlap_hz"] is not None:
                a.axvline(b["overlap_hz"], color="#d62728", lw=1, ls="--")
        if b["overlap_hz"] is not None:
            ax.text(b["overlap_hz"], ax.get_ylim()[1], " overlaps\n another box",
                    color="#d62728", fontsize=8, va="top")
    notes = ["Each box is widened on its own, the others as drawn: a daughter on the side away "
             "from the parent, the parent on the side away from the daughters. A rising then "
             "flat A means the drawn box cut off part of the line; the flat level is the full "
             "line. Daughters keep their half-life as in the main fit."]
    for b in scan["boxes"]:
        notes += [f"{b['name']}: {n}" for n in b["notes"]]
    fig.text(0.08, 0.015, "  ".join(notes), fontsize=8.5, color="#555", wrap=True)
    return fig


BG_LABEL = {"raw": "no baseline subtraction", "bl": "BrPLS baseline, B free",
            "bl0": "BrPLS baseline, B = 0"}
BG_MARK = {"raw": "o", "bl": "s", "bl0": "P"}


def compare_backgrounds(args, fits, integrate, time):
    """The same boxes fitted with each background treatment: without baseline
    subtraction, and with the BrPLS baseline (page settings, over the page's
    window) with the daughters' flat background B free and fixed at 0.  The
    main fit is one of these (subtracted with B free if the page has Baseline
    on, else raw); every treatment is returned, main included, each with one
    summary row per box (daughters with the main daughter half-life)."""
    ln2 = np.log(2)
    raw_f, _t, raw_p = df.load(args.file)
    lo, hi = args.baseline_window
    bl_f, bl_p = df.slice_freq(raw_f, raw_p, lo, hi)
    bl_p = baseline.remove_cached(args.file, bl_f, bl_p, (lo, hi), args.compare_params)
    main_key = "bl" if args.baseline is not None else "raw"
    out = []
    for key, (fr, pw, fix_b) in (("raw", (raw_f, raw_p, False)), ("bl", (bl_f, bl_p, False)),
                                 ("bl0", (bl_f, bl_p, True))):
        item = {"key": key, "label": BG_LABEL[key], "main": key == main_key, "rows": []}
        try:
            data = []
            for f in fits:
                if key == main_key:
                    data.append({"fit": f["fit"]} | {k: f[k] for k in ("t", "u", "I")})
                    continue
                t, I, _ = integrate(fr, pw, f["name"], f["f0"], f["f1"])
                u = t - fits[0]["t"][0]
                fit = (fit_box(u, I, "decay") if f["name"] == "Parent" else
                       fit_daughter(u, I, f["fit"]["thalf_d"], args.gamma, fix_b=fix_b))
                data.append({"fit": fit, "t": t, "u": u, "I": I})
        except df.FitError as exc:
            item["error"] = str(exc)
            item["rows"] = [{"key": key, "label": BG_LABEL[key], "main": item["main"],
                             "error": str(exc)} for _ in fits]
            out.append(item)
            continue
        par = {"fit": data[0]["fit"], "q": fits[0]["q"]}
        for f, d in zip(fits, data):
            r = d["fit"]
            dtau = float(np.hypot(r["dtau"], r.get("dtau_th", 0.0)))
            row = {"key": key, "label": BG_LABEL[key], "main": item["main"],
                   "A": r["A"], "dA": float(np.hypot(r["dA"], r.get("dA_th", 0.0))),
                   "C": r["C"], "dC": r["dC"],
                   "halflife_lab_s": r["tau"] * ln2, "halflife_lab_err_s": dtau * ln2,
                   "chi2": r["chi2"], "ndf": r["ndf"], "I0": float(d["I"][0])}
            if "B" in r:
                row.update(B=r["B"], dB=r["dB"], D0=r["D0"], dD0=r["dD0"])
            if f["name"] != "Parent":
                row.update(_daughter_numbers(r, par, f))
            item["rows"].append(row)
        out.append(item)
    return out


def _daughter_numbers(r, par, f):
    """A/A_P, q²-corrected branch and τ vs the parent for one daughter fit
    (A's uncertainty includes the part from the daughter half-life)."""
    out = {}
    A, Ap, dAp = r["A"], par["fit"]["A"], par["fit"]["dA"]
    dA = float(np.hypot(r["dA"], r.get("dA_th", 0.0)))
    raw = A / Ap if Ap else np.nan
    draw = abs(raw) * np.hypot(dA / A if A else 0, dAp / Ap if Ap else 0)
    out["ratio_raw"], out["ratio_raw_err"] = raw, draw
    if f["q"] and par["q"]:
        fac = (par["q"] / f["q"]) ** 2
        out["branch"], out["branch_err"] = raw * fac, draw * fac
    else:
        out["branch"] = out["branch_err"] = None
    # growth rate vs the parent's decay rate
    dt = r["tau"] - par["fit"]["tau"]
    st = np.hypot(np.hypot(r["dtau"], r.get("dtau_th", 0.0)), par["fit"]["dtau"])
    out["tau_diff_sigma"] = dt / st if st > 0 else None
    return out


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
            th = r.get("daughter_halflife") or {}
            print(f"          daughter T½ (rest, fixed): "
                  f"{th.get('text') or '– (no daughter decay)'} [{_SRC_LABEL[th.get('source', 'none')]}]")
            if "B" in r:
                print(f"          B (flat) = {df.format_value(r['B'], r['dB'])}; "
                      f"D0 (at start, decaying) = {df.format_value(r['D0'], r['dD0'])}")
            ex = r.get("expected_pct")
            print(f"          A/A_P = {_pct(r['ratio_raw'], r['ratio_raw_err'])}; "
                  f"q²-corrected b = {_pct(r['branch'], r['branch_err'])}; "
                  f"expected {f'{ex:.3g} %' if ex is not None else '–'}"
                  + "".join(f"; hyperfine {x['label']}: {x['pct']:.3g} %"
                            for x in r.get("expected_hf") or []))
            if len(r.get("variants", [])) > 1:
                print("          with each known daughter T½:")
                for v in r["variants"]:
                    print(f"            {_SRC_LABEL[v['source']]:<12} {v['text'] or '–':<16} "
                          f"growth t½ lab {df.format_time(v['halflife_lab_s'], v['halflife_lab_err_s'])}; "
                          f"A/A_P {_pct(v['ratio_raw'], v['ratio_raw_err'])}; "
                          f"b {_pct(v['branch'], v['branch_err'])}; "
                          f"χ²/ndf {v['chi2']:.1f}/{v['ndf']}" + ("  ← plotted" if v["main"] else ""))
        if r.get("backgrounds"):
            print("          with each background treatment:")
            for b in r["backgrounds"]:
                if b.get("error"):
                    print(f"            {b['label']:<26} fit failed: {b['error']}")
                    continue
                bits = [f"t½ lab {df.format_time(b['halflife_lab_s'], b['halflife_lab_err_s'])}",
                        f"A = {df.format_value(b['A'], b['dA'])}"]
                if "B" in b:
                    bits.append(f"B = {df.format_value(b['B'], b['dB'])}" if b["dB"] else "B = 0")
                    bits.append(f"D0 = {df.format_value(b['D0'], b['dD0'])}")
                else:
                    bits.append(f"C = {df.format_value(b['C'], b['dC'])}" if b["dC"] else "C = 0")
                if r["box"] != "Parent":
                    bits += [f"A/A_P {_pct(b['ratio_raw'], b['ratio_raw_err'])}",
                             f"b {_pct(b['branch'], b['branch_err'])}",
                             f"τ vs parent {b['tau_diff_sigma']:+.1f}σ"
                             if b.get("tau_diff_sigma") is not None else ""]
                bits.append(f"χ²/ndf {b['chi2']:.1f}/{b['ndf']}")
                print(f"            {b['label']:<26} " + "; ".join(x for x in bits if x)
                      + ("  ← plotted" if b["main"] else ""))
    d = [r for r in rows if r["box"] != "Parent"]
    sb = [r["branch"] for r in d if r.get("branch") is not None]
    if sb:
        e = np.sqrt(sum((r["branch_err"] or 0) ** 2 for r in d if r.get("branch") is not None))
        print(f"  Σ b (q²-corrected) = {_pct(sum(sb), e)}")


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def _data_points(ax):
    """Display-coordinate boxes (x0, y0, x1, y1) of everything drawn in data
    coordinates on ax: markers, error bars and caps (axhline etc. left out)."""
    import matplotlib.collections as mcoll
    out = []
    for ln in ax.get_lines():
        if ln.get_transform() != ax.transData or not ln.get_visible():
            continue
        xy = ax.transData.transform(np.column_stack(ln.get_data()).astype(float))
        pad = (ln.get_markersize() or 0) * fig_dpi(ax) / 72.0 / 2 + 2
        for x, y in xy:
            if np.isfinite(x) and np.isfinite(y):
                out.append((x - pad, y - pad, x + pad, y + pad))
    for c in ax.collections:
        if isinstance(c, mcoll.LineCollection) and c.get_visible():
            for seg in c.get_segments():
                if len(seg):
                    xy = ax.transData.transform(np.asarray(seg, float))
                    out.append((xy[:, 0].min() - 2, xy[:, 1].min(), xy[:, 0].max() + 2,
                                xy[:, 1].max()))
    return out


def fig_dpi(ax):
    return ax.figure.dpi


def place_legend(fig, ax, handles, labels, **kw):
    """Put the legend where it covers no data point or error bar: try each
    corner and side; if every place is taken, raise the top of the y range
    (in small steps) until an upper position is free.  Done again whenever
    the window is resized, since the legend keeps its size in points while
    the data spread out with the axes."""
    locs = ["upper right", "upper left", "lower right", "lower left", "center right",
            "center left", "upper center", "lower center"]
    base = ax.get_ylim()

    def free(loc, renderer):
        leg = ax.legend(handles, labels, loc=loc, **kw)
        bb = leg.get_window_extent(renderer)
        for x0, y0, x1, y1 in _data_points(ax):
            if x1 >= bb.x0 and x0 <= bb.x1 and y1 >= bb.y0 and y0 <= bb.y1:
                return False
        return True

    def place(_evt=None):
        renderer = fig.canvas.get_renderer()
        ax.set_ylim(*base)
        for loc in locs:
            if free(loc, renderer):
                break
        else:
            lo, hi = base
            for k in range(1, 41):          # make room above the data, 5 % at a time
                ax.set_ylim(lo, hi + 0.05 * k * (hi - lo))
                if any(free(loc, renderer) for loc in ("upper right", "upper left",
                                                       "upper center")):
                    break
            else:
                ax.set_ylim(*base)
                ax.legend(handles, labels, loc="best", **kw)
        if _evt is not None:
            fig.canvas.draw_idle()

    place()
    fig.canvas.mpl_connect("resize_event", place)
    fig._place_legend_again = place


# legend labels of the Branching Ratios panel (matplotlib mathtext)
LAB_RAW = r"Measured Amplitude Ratio $A_\mathrm{daughter}\,/\,A_\mathrm{parent}$"
LAB_BRANCH = (r"Measured Branch $(A_\mathrm{daughter}/q_\mathrm{daughter}^2)\,/\,"
              r"(A_\mathrm{parent}/q_\mathrm{parent}^2)$")


def plot(args, fits, rows, exp_note):
    fmt = df.format_title_mathtext
    nb = len(fits)
    ncol = min(3, nb)
    nrow_top = int(np.ceil(nb / ncol))
    fig = plt.figure(figsize=(5.2 * ncol + 1, 3.6 * nrow_top + 5.2))
    try:
        fig.canvas.manager.set_window_title("Branching Fit")
    except AttributeError:
        pass
    gs = GridSpec(nrow_top + 1, 2 * ncol, figure=fig,
                  height_ratios=[1] * nrow_top + [1.25], hspace=0.55, wspace=0.6,
                  top=0.88, bottom=0.12, left=0.06, right=0.98)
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
        if f["name"] != "Parent":
            th = r.get("daughter_halflife") or {}
            txt.append(f"daughter $t_{{1/2}}$ (fixed) = {th['text']} [{_SRC_LABEL[th['source']]}]"
                       if th.get("rest_s") else "daughter decay: not included")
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
        alt = [b for b in r.get("backgrounds", []) if not b["main"] and not b.get("error")]
        for j, b in enumerate(alt):
            k = (g if g else 1.0) * scale
            lab = b["label"]
            ax1.errorbar([x + 0.12 + 0.1 * j], [b["halflife_lab_s"] / k],
                         yerr=[b["halflife_lab_err_s"] / k], fmt=BG_MARK[b["key"]], mfc="white",
                         color=GREY, ms=6, capsize=3, elinewidth=1,
                         label=lab if lab not in ax1.get_legend_handles_labels()[1] else None)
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
                         label=LAB_RAW if x == 0 else None)
        if r.get("branch") is not None:
            ax2.errorbar([x], [100 * r["branch"]], yerr=[100 * r["branch_err"]], fmt="o",
                         color=ACCENT, ms=8, capsize=5, elinewidth=2,
                         label=LAB_BRANCH if x == 0 else None)
        alt = [v for v in r.get("variants", []) if not v["main"] and v.get("branch") is not None]
        for j, v in enumerate(alt):
            mk = {"atom": "D", "ion": "^", "manual": "v"}.get(v["source"], "x")
            lab = f"b, {_SRC_LABEL[v['source']]} daughter T½"
            ax2.errorbar([x + 0.07 + 0.06 * j], [100 * v["branch"]], yerr=[100 * v["branch_err"]],
                         fmt=mk, mfc="white", color=GREY, ms=6, capsize=3, elinewidth=1,
                         label=lab if lab not in ax2.get_legend_handles_labels()[1] else None)
        balt = [b for b in r.get("backgrounds", []) if not b["main"] and not b.get("error")
                and b.get("branch") is not None]
        for j, b in enumerate(balt):
            lab = f"b, {b['label']}"
            ax2.errorbar([x - 0.32 + 0.07 * j], [100 * b["branch"]], yerr=[100 * b["branch_err"]],
                         fmt=BG_MARK[b["key"]], mfc="white", color=GREY, ms=6, capsize=3,
                         elinewidth=1,
                         label=lab if lab not in ax2.get_legend_handles_labels()[1] else None)
        if r.get("expected_pct") is not None:
            ax2.plot([x + 0.22], [r["expected_pct"]], "s", color=GREY, ms=8,
                     label="Expected, Statistical (BrIcc × Occupancy)" if x == 0 else None)
        for j, hx in enumerate(r.get("expected_hf") or []):
            lab = f"Expected, Hyperfine {hx['label']}"
            ax2.plot([x + 0.32 + 0.08 * j], [hx["pct"]], "Dh"[j % 2], color=GREY, ms=7,
                     label=lab if lab not in ax2.get_legend_handles_labels()[1] else None)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([fmt(r["box"] + ("\n" + r["ion"] if r["ion"] else "")) for r in d],
                        fontsize=9)
    ax2.set_ylabel("Branch (%)")
    ax2.set_xlim(-0.7, len(d) - 0.4)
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
        place_legend(fig, ax2, h, l, fontsize=9)
    # Shown in the "Fit Notes" popout (button under the plots), not on the figure.
    # Mathtext segments contain no spaces, so the word wrap never splits one.
    notes = [r"Each box fitted on its own: parent $A\,e^{-u/\tau}+C$; daughters "
             r"$B+D_0\,e^{-\lambda_\mathrm{D}u}+A\,\lambda_\mathrm{P}/(\lambda_\mathrm{P}"
             r"-\lambda_\mathrm{D})\,(e^{-\lambda_\mathrm{D}u}-e^{-u/\tau})$ with the daughter's "
             r"own $\lambda_\mathrm{D}$ fixed (rest-frame $T_{1/2}\times\gamma$; its uncertainty is "
             r"in $A$ and $\tau$), or $C+A\,(1-e^{-u/\tau})$ when it does not decay; "
             r"$u=t-t_\mathrm{start}$.  "
             r"$b=(A/q^2)/(A_\mathrm{P}/q_\mathrm{P}^2)$; not forced to add up to 1."]
    if rows and rows[0].get("backgrounds"):
        mk = next(b["label"] for b in rows[0]["backgrounds"] if b["main"])
        notes.append(f"Filled points / curves: {mk}. Grey hollow points: the same fits with the "
                     "other background treatments (BrPLS with the page's settings over the "
                     "loaded frequency range; daughter half-life as plotted). Numbers in Output.")
    if exp_note:
        notes.append(fmt(exp_note))            # ions as ²⁰¹Au⁷⁸⁺; escapes any literal $
    miss = [r["box"] for r in d if r.get("branch") is None]
    if miss:
        notes.append(fmt("No q²-corrected value for " + ", ".join(miss) +
                         " (ion name missing on that box or on the parent)."))
    add_notes_button(fig, notes, [0.06, 0.012, 0.09, 0.04], ion=fits[0]["ion"])
    return fig


def add_notes_button(fig, notes, rect, title="Branching Fit", ion=None):
    """'Fit Notes' button under the plots: opens the model / expected-value notes
    in their own window instead of printing them on the figure."""
    from matplotlib.widgets import Button
    ax_btn = fig.add_axes(rect)
    try:
        ax_btn.set_in_layout(False)
    except AttributeError:
        pass
    btn = Button(ax_btn, "Fit Notes", color="#fff4ec", hovercolor="#f57d15")
    btn.label.set_fontsize(12)
    windows = []

    def on_click(_event):
        try:
            windows.append(show_notes_window(notes, title, ion=ion))
        except Exception as exc:
            print(f"Could not open the fit notes: {exc}")

    btn.on_clicked(on_click)
    fig._notes_button = btn                       # keep a reference (else it stops responding)
    fig._notes_windows = windows
    return btn


NOTES_SCHEME_IN = 8.1          # level-scheme width (inches) when the window is wide enough


def show_notes_window(notes, title="Branching Fit", fontsize=10, ion=None):
    """A window with the notes: one paragraph per group of sentences (separated by two
    spaces in the note strings), word-wrapped by rendered width so mathtext lines fill
    the space.  With `ion` (the parent, e.g. m201Au78+), the isomer's level scheme is
    drawn on the left, each value coloured known / tentative / unknown
    (core/level_scheme_plot.py).

    Laid out again on every resize: the scheme keeps its width (shrinking only in a
    narrow window), and the notes start right of the scheme's drawn extent (its text
    included) and are re-wrapped to the width that is left, so the two never overlap."""
    scheme_h = 0.0
    if ion:
        try:
            from core import level_scheme_plot as lsp
            data, _why = lsp.scheme_data(ion)
            n_levels = len(data["levels"]) if data else 0
            scheme_h = 1.4 + 1.8 * max(1, n_levels - 1) if data else 1.5
        except Exception as exc:                       # noqa: BLE001
            print(f"Level scheme not drawn: {exc}")
            ion = None
    paras = [p.strip() for n in notes for p in re.split(r"\s{2,}", n) if p.strip()] \
        or ["(no notes)"]
    width_in = NOTES_SCHEME_IN + 9.5 if ion else 11.0
    fig = plt.figure(figsize=(width_in, 4))
    try:
        fig.canvas.manager.set_window_title(f"Fit Notes · {title}")
    except AttributeError:
        pass
    txt = fig.text(0, 1, "", va="top", ha="left", fontsize=fontsize, color="#333",
                   linespacing=1.55)
    probe = fig.text(0, 0, "", fontsize=fontsize, visible=False)
    ax = None
    if ion:
        ax = fig.add_axes([0.01, 0.05, 0.45, 0.9])
        try:
            lsp.draw_level_scheme(ax, ion, fmt=df.format_title_mathtext)
        except Exception as exc:                       # noqa: BLE001
            ax.set_axis_off()
            ax.text(0.5, 0.5, f"Level scheme not drawn: {exc}", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9, color="#9a9a9a", wrap=True)
        ax.set_title("Decay Path", fontsize=12, loc="left")

    def wrap(max_px, renderer):
        probe.set_visible(True)
        lines = []
        for p in paras:
            cur = ""
            for w in p.split(" "):                 # mathtext segments contain no spaces
                cand = f"{cur} {w}" if cur else w
                probe.set_text(cand)
                if cur and probe.get_window_extent(renderer).width > max_px:
                    lines.append(cur)
                    cur = w
                else:
                    cur = cand
            lines += [cur, ""]
        probe.set_visible(False)
        return lines[:-1]

    def layout(_event=None):
        renderer = fig.canvas.get_renderer()
        W, H, dpi = fig.bbox.width, fig.bbox.height, fig.dpi
        if W < 50 or H < 50:
            return
        pad = 0.25 * dpi
        x0 = 0.25 * dpi
        if ax is not None:
            w = min(NOTES_SCHEME_IN * dpi, 0.6 * W)
            ax.set_position([0.1 * dpi / W, 0.2 * dpi / H, w / W, 1 - 0.45 * dpi / H])
            x0 = ax.get_tightbbox(renderer).x1 + pad     # right edge of everything drawn
        max_px = max(150.0, W - x0 - pad)
        txt.set_text("\n".join(wrap(max_px, renderer)))
        txt.set_position((x0 / W, 1 - 0.3 * dpi / H))
        if _event is not None:
            fig.canvas.draw_idle()

    # first layout at the design size, then set the height the text and scheme need
    layout()
    n_lines = txt.get_text().count("\n") + 1
    fig.set_size_inches(width_in, max(0.6 + 0.25 * n_lines, scheme_h))
    layout()
    fig.canvas.mpl_connect("resize_event", layout)
    fig._notes_layout = layout                    # keep a reference with the figure
    fig.show()
    return fig


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def make_record(args, rows):
    return {
        "format": df.FIT_RECORD_FORMAT, "version": df.FIT_RECORD_VERSION, "saved": None,
        "experiment": paths.experiment(), "file": os.path.abspath(args.file),
        "label": args.title_full or "", "mode": "branching",
        "model": ("parent A·exp(-u/τ)+C; daughters B+D0·exp(-λ_D u)+A·λ_P/(λ_P-λ_D)·"
                  "(exp(-λ_D u)-exp(-u/τ)), λ_D fixed from the daughter half-life (C+A·(1-exp(-u/τ)) "
                  "if none); each fitted on its own"),
        "settings": {"tmin_s": args.tmin, "tmax_s": args.tmax, "time_avg": args.time_avg,
                     "gamma": args.gamma, "daughter_halflife_settings": args.daughter_halflife,
                     "compare_baseline": ({"method": baseline.METHOD, "params": args.compare_params,
                                           "window_hz": list(args.baseline_window)}
                                          if args.compare_params else None),
                     "baseline": ({"method": baseline.METHOD, "params": args.baseline_params,
                                   "window_hz": list(args.baseline_window)}
                                  if args.baseline is not None else None)},
        "boxes": [_clean(r) for r in rows],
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
    rec = make_record(args, rows)
    if fits[0].get("scan"):
        report_width_scan(fits[0]["scan"])
        rec["width_scan"] = _clean(fits[0]["scan"])
        plot_width_scan(args, fits, fits[0]["scan"])
    df.add_save_button(fig, rec)
    df.show_window()


def report_width_scan(scan):
    print(f"\nBox width scan (outer edge, steps of {scan['step']:g} Hz):")
    for b in scan["boxes"]:
        print(f"  {b['name']} ({' + '.join(b['edges'])} edge):")
        for k, e in enumerate(b["extra_hz"]):
            bs = "; ".join(f"{dn} {_pct(v[k], er[k])}" for dn, (v, er) in b["branch"].items()
                           if k < len(v))
            ov = "  (overlaps another box)" if b["overlap_hz"] is not None and e >= b["overlap_hz"] else ""
            print(f"    +{e:>7g} Hz: A = {df.format_value(b['A'][k], b['dA'][k])}; {bs}{ov}")
        for n in b["notes"]:
            print(f"    {n}")


if __name__ == "__main__":
    main()
