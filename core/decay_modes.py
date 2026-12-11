"""decay_modes.py: where an ion in the ring can decay to.

For an ion (e.g. "m186Hf72+") the NUBASE2020 decay modes are split into the
channels that end up in different places of the spectrum, each with the
daughter ion (nuclide, state and charge):

    NUBASE mode  channel                 daughter       charge
    IT           gamma emission          same nuclide   q
                 internal conversion     same nuclide   q + 1   (needs a bound electron)
    B-           beta- (continuum)       Z + 1          q + 1
                 beta- (bound state)     Z + 1          q       (electron into an empty orbit)
    B+           EC                      Z - 1          q       (needs a bound electron)
                 beta+                   Z - 1          q - 1
    A            alpha                   Z - 2, A - 4   q - 2
    (others: beta-delayed particles, p, n, clusters; charge = q + beta charge - particle charge)

Which daughter state (ground state / isomer) each branch ends in, and the
EC / beta+ and gamma / conversion shares, come from core/decay_data.csv
(pre-filled from ENSDF by core/build_decay_data.py; neutral-atom values).
How the charge state changes the half-life and the shares is not done yet.
"""

import csv
import os
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from .nubase_reader import (AMU_KEV, ELECTRON_MASS_U, get_base_dataframe, removed_binding_ev)

_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(_HERE, "decay_data.csv")

_ION_RE = re.compile(r"^\s*([a-z]?)(\d{1,3})([A-Z][a-z]?)(\d{1,3})\+\s*$")


# ===========================================================================
# NUBASE
# ===========================================================================

@lru_cache(maxsize=1)
def nubase_table():
    """NUBASE as a DataFrame indexed by nuclide name ('186Hf', 'm186Hf'), with
    Z, A, sym, flag, ex (E_x keV), BR, T text and the atomic mass."""
    d = get_base_dataframe()
    el = d["Element"].astype(str).str.strip()
    d = d[d["ZZZi"].notna() & d["AAA"].notna()].copy()
    d["Z"] = d["ZZZi"].astype(int)
    d["A"] = d["AAA"].astype(int)
    d["sym"] = el.loc[d.index].str.replace(r"^\d+", "", regex=True)
    d["flag"] = d["Isomer_Flag"].fillna("").astype(str).str.strip()
    d["name"] = d["flag"] + d["A"].astype(str) + d["sym"]
    d = d[~d["name"].duplicated()]
    return d.set_index("name", drop=False)


@lru_cache(maxsize=1)
def _symbol_z():
    t = nubase_table()
    return dict(zip(t["sym"], t["Z"]))


def parse_ion(name):
    """'m186Hf72+' -> dict(flag='m', A=186, sym='Hf', Z=72, q=72, nuclide='m186Hf'), or None."""
    m = _ION_RE.match(str(name or ""))
    if not m:
        return None
    flag, a, sym, q = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
    z = _symbol_z().get(sym)
    if z is None:
        return None
    return {"flag": flag, "A": a, "sym": sym, "Z": z, "q": q,
            "nuclide": f"{flag}{a}{sym}", "electrons": z - q}


def nuclide_name(z, a, flag=""):
    """(Z, A, flag) -> 'm186Hf', or None if Z is unknown."""
    sym = {v: k for k, v in _symbol_z().items()}.get(int(z))
    return f"{flag}{int(a)}{sym}" if sym else None


def ion_name(nuclide, q):
    return f"{nuclide}{int(q)}+"


def _t_text(row):
    parts = [str(row.get(k) or "").strip() for k in ("T", "T_unit")]
    parts = [p for p in parts if p and p.lower() != "nan"]
    return " ".join(parts)


# ===========================================================================
# NUBASE BR field
# ===========================================================================

_TOKEN_RE = re.compile(r"^\s*([^=<>~ ?]+)\s*([=<>~]{0,2})\s*([0-9.]*(?:[eE][-+]?\d+)?)?\s*(#?)"
                       r"\s*([0-9.]*)\s*(\??)")


def parse_br(br):
    """NUBASE decay-mode field -> [{mode, rel, value (%), unc, text}] ('IS='
    abundances left out).  value None when not given ('?')."""
    out = []
    for tok in str(br if isinstance(br, str) else "").split(";"):
        tok = tok.strip()
        if not tok:
            continue
        m = _TOKEN_RE.match(tok)
        if not m or m.group(1) == "IS":
            continue
        mode, rel, val, sharp, unc = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        try:
            v = float(val) if val else None
        except ValueError:
            v = None
        out.append({"mode": mode, "rel": rel or ("=" if v is not None else "?"), "value": v,
                    "unc": unc or "", "systematics": bool(sharp), "text": tok})
    return out


def br_text(b):
    """'B-=97.5 5' -> '97.5 %', '?' -> 'unknown', '>50' -> '> 50 %'."""
    if b["value"] is None:
        return "unknown"
    v = f"{b['value']:g}" + ("#" if b["systematics"] else "")
    rel = b["rel"].replace("=", "")
    return f"{rel + ' ' if rel else ''}{v} %"


# ===========================================================================
# Channels
# ===========================================================================

# NUBASE mode -> [(channel label, dZ, dA, dq, needs, split key)].
#   needs: "electron" (a bound electron must be present), None
#   split key: how the mode's share is divided between its channels
_CHANNELS = {
    "IT": [("γ emission", 0, 0, 0, None, "gamma"),
           ("Internal conversion", 0, 0, 1, "electron", "ic")],
    "B-": [("β⁻ (continuum)", 1, 0, 1, None, "cont"),
           ("β⁻ (bound state)", 1, 0, 0, None, "bound")],
    "B+": [("EC", -1, 0, 0, "electron", "ec"),
           ("β⁺", -1, 0, -1, None, "bplus")],
    "EC": [("EC", -1, 0, 0, "electron", None)],
    "e+": [("β⁺", -1, 0, -1, None, None)],
    "A": [("α", -2, -4, -2, None, None)],
    "2B-": [("2β⁻", 2, 0, 2, None, None)],
    "2B+": [("2β⁺ / 2EC", -2, 0, -2, None, None)],
    "SF": [], "B-SF": [], "B+SF": [],
}
_PARTICLES = {"n": (0, 1), "p": (1, 1), "d": (1, 2), "t": (1, 3), "A": (2, 4)}
_PNAME = {"n": "n", "p": "p", "d": "d", "t": "t", "A": "α"}
# which ENSDF mode in decay_data.csv gives the daughter states of a NUBASE mode
_DATA_MODE = {"IT": "IT", "B-": "B-", "B+": "B+", "EC": "B+", "e+": "B+", "A": "A"}
MODE_NAMES = {"IT": "IT", "B-": "β⁻", "B+": "β⁺ + EC", "EC": "EC", "e+": "β⁺", "A": "α",
              "SF": "spontaneous fission", "2B-": "2β⁻", "2B+": "2β⁺"}
# sub-branches NUBASE lists next to their main mode (their % is part of it)
_PART_OF = {"e+": "B+", "EC": "B+"}


def _channels_for(mode):
    """Channel list for any NUBASE mode token, or [] when it has no single
    daughter (fission, '24Ne+26Ne')."""
    if mode in _CHANNELS:
        return _CHANNELS[mode]
    m = re.fullmatch(r"(B[-+])(\d?)([npdtA])", mode)          # beta-delayed particles
    if m:
        beta, n, part = m.group(1), int(m.group(2) or 1), m.group(3)
        dz_p, da_p = _PARTICLES[part]
        bz = 1 if beta == "B-" else -1
        dz, da = bz - n * dz_p, -n * da_p
        beta_name = "β⁻" if bz > 0 else "β⁺/EC"
        count = str(n) if n > 1 else ""
        return [(f"{beta_name}-delayed {count}{_PNAME[part]}", dz, da, bz - n * dz_p, None, None)]
    m = re.fullmatch(r"B\+pA", mode)
    if m:
        return [("β⁺/EC-delayed p α", -4, -5, -4, None, None)]
    m = re.fullmatch(r"(\d?)([npd])", mode)                     # particle emission
    if m:
        n, part = int(m.group(1) or 1), m.group(2)
        dz_p, da_p = _PARTICLES[part]
        return [(f"{n if n > 1 else ''}{part} emission", -n * dz_p, -n * da_p, -n * dz_p,
                 None, None)]
    m = re.fullmatch(r"(\d+)([A-Z][a-z]?)", mode)              # cluster: 14C, 24Ne
    if m:
        zc = _symbol_z().get(m.group(2))
        if zc is not None:
            return [(f"{mode} emission", -zc, -int(m.group(1)), -zc, None, None)]
    return []


@lru_cache(maxsize=1)
def _decay_data():
    """{(parent, mode): [rows]} from decay_data.csv; {} if the file is missing."""
    out = {}
    if not os.path.exists(DATA_FILE):
        return out
    with open(DATA_FILE, encoding="utf-8") as fh:
        for r in csv.DictReader(l for l in fh if not l.startswith("#")):
            out.setdefault((r["parent"], r["mode"]), []).append(r)
    return out


def reload_data():
    _decay_data.cache_clear()


def data_file_status():
    """Short text on the data file (for the tables): built date, or missing."""
    if not os.path.exists(DATA_FILE):
        return ("core/decay_data.csv is missing: daughter states, EC/β⁺ and γ/IC shares unknown "
                "(run python -m core.build_decay_data)")
    with open(DATA_FILE, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("# built"):
                return "Daughter states and shares: ENSDF (" + line[2:].strip() + ")"
            if not line.startswith("#"):
                break
    return "Daughter states and shares: core/decay_data.csv"


def _f(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _pct(x):
    if x is None:
        return ""
    if x >= 99.95:
        return "100 %"
    if x >= 0.1:
        return f"{x:.3g} %"
    return f"{x:.2g} %"


def decay_table(ion):
    """Decay channels of an ion ('m186Hf72+').

    Returns {ion, nuclide, Z, A, q, electrons, t_half, br (NUBASE text),
    rows, notes, data_status}.  Each row:
      mode, mode_name, mode_pct (text), channel, daughter (ion name or None),
      daughter_nuclide, daughter_state ('g', 'm', ...), daughter_ex (keV),
      possible (bool), reason (why not, or ''), prob (overall %, or None),
      prob_text, split_text, feed_text, note, source.
    Raises ValueError for names that are not NUBASE ions."""
    p = parse_ion(ion)
    if p is None:
        raise ValueError(f"'{ion}' is not an ion name like 186Hf72+ or m186Hf72+")
    tab = nubase_table()
    if p["nuclide"] not in tab.index:
        raise ValueError(f"{p['nuclide']} is not in NUBASE2020")
    row = tab.loc[p["nuclide"]]
    z, a, q, e = p["Z"], p["A"], p["q"], p["electrons"]
    if not 1 <= q <= z:
        raise ValueError(f"charge {q}+ is impossible for Z = {z}")
    modes = parse_br(row["BR"])
    by_mode = {b["mode"]: b for b in modes}
    data = _decay_data()
    out = {"ion": ion, "nuclide": p["nuclide"], "Z": z, "A": a, "q": q, "electrons": e,
           "t_half": _t_text(row), "br": str(row["BR"]) if isinstance(row["BR"], str) else "",
           "rows": [], "notes": [], "data_status": data_file_status()}
    t = str(row.get("T") or "").strip()
    if t.startswith("stbl"):
        out["notes"].append("Stable (as a neutral atom).")
    if not modes:
        out["notes"].append("NUBASE gives no decay modes.")
    shell = ("bare" if e == 0 else "H-like" if e == 1 else "He-like" if e == 2
             else "Li-like" if e == 3 else f"{e} electrons")

    for b in modes:
        mode = b["mode"]
        if mode in _PART_OF and _PART_OF[mode] in by_mode:
            continue                           # shown inside B+ as its EC / beta+ shares
        chans = _channels_for(mode)
        mode_pct = b["value"] if b["rel"] in ("=", "~") else None
        base = {"mode": mode, "mode_name": MODE_NAMES.get(mode, mode), "mode_pct": br_text(b)}
        if not chans:
            out["rows"].append({**base, "channel": MODE_NAMES.get(mode, mode), "daughter": None,
                                "daughter_nuclide": None, "daughter_state": None,
                                "daughter_ex": None, "possible": False,
                                "reason": "no single daughter", "prob": None,
                                "prob_text": br_text(b), "split_text": "", "feed_text": "",
                                "note": "", "source": "NUBASE2020"})
            continue
        drows = data.get((p["nuclide"], _DATA_MODE.get(mode, "")), [])
        for label, dz, da, dq, needs, split in chans:
            zd, ad, qd = z + dz, a + da, q + dq
            # daughter states: from decay_data.csv where the daughter nuclide matches
            states = []
            gs_name = nuclide_name(zd, ad)
            for r in drows:
                dn = r["daughter"]
                m = re.fullmatch(r"([a-z]?)(\d+)([A-Za-z]+)", dn or "")
                if m and int(m.group(2)) == ad and _symbol_z().get(m.group(3)) == zd:
                    states.append((m.group(1), _f(r["feed_pct"]), r))
            if not states:
                states = [("", None, None)]
            # share of the mode taken by this channel
            reason = ""
            if needs == "electron" and e == 0:
                reason = f"not possible: bare ion (no bound electron)"
            if qd < 1 or (zd > 0 and qd > zd):
                reason = reason or f"daughter charge {qd}+ impossible"
            for flag, feed, r in states:
                d_nuc = nuclide_name(zd, ad, flag) if zd > 0 else None
                note = ""
                share, split_text = _split(mode, split, e, by_mode, r, shell)
                if split == "bound":
                    note = ("needs an empty bound orbit: "
                            + ("K shell (bare)" if e == 0 else "K shell (one vacancy)" if e == 1
                               else "L or higher shells (K shell full)"))
                if split == "ic" and e > 0:
                    note = f"{shell}: fewer electrons than the neutral atom, so less conversion"
                if split == "ec" and e > 0:
                    note = f"{shell}: EC rate differs from the neutral atom"
                prob = None
                if mode_pct is not None and share is not None and not reason:
                    prob = mode_pct * share * ((feed / 100.0) if feed is not None else 1.0)
                    if feed is None and len(states) > 1:
                        prob = None
                elif reason:
                    prob = 0.0 if needs == "electron" else None
                ex = None
                if d_nuc in tab.index:
                    ex = _f(tab.loc[d_nuc, "E_x"]) if flag else 0.0
                src_row = (r.get("source") or "") if r is not None else ""
                exists = d_nuc in tab.index
                out["rows"].append({
                    **base, "channel": label,
                    "daughter": ion_name(d_nuc, qd) if (d_nuc and exists and not reason) else None,
                    "daughter_nuclide": d_nuc, "daughter_state": flag or "g",
                    "daughter_ex": ex, "charge": qd,
                    "possible": bool(d_nuc and exists and not reason),
                    "reason": reason or ("" if exists else f"{d_nuc} not in NUBASE"),
                    "prob": prob,
                    "prob_text": (_pct(prob) if prob is not None else
                                  "0 %" if reason and needs == "electron" else "unknown"),
                    "split_text": split_text,
                    "feed_text": (f"{_pct(feed)} of {MODE_NAMES.get(mode, mode)} ends in "
                                  f"{'the g.s.' if not flag else 'this isomer'}"
                                  if feed is not None else
                                  "daughter state not known: ground state assumed"
                                  if r is None else "feeding unknown"),
                    "note": "; ".join(x for x in (note, (r or {}).get("notes", "")) if x),
                    "source": "NUBASE2020" + (f" + {src_row}" if src_row else ""),
                })
    if any(r["mode"] in ("B-", "B+", "IT") for r in out["rows"]):
        out["notes"].append("Shares are neutral-atom values; the effect of the charge state "
                            "on half-lives and shares is not included yet.")
    return out


def _unc(value_text, unc_text):
    """NUBASE uncertainty in units of the last digits: ('48.7', '22') -> 2.2."""
    if not unc_text:
        return None
    dec = len(value_text.split(".")[1]) if "." in value_text else 0
    try:
        return float(unc_text) * 10 ** (-dec)
    except ValueError:
        return None


def _nubase_ec_split(by_mode):
    """NUBASE's own EC share of beta+ + EC in % (from its 'EC' and 'e+'
    entries) and its uncertainty, or None."""
    ec_b, bp_b = by_mode.get("EC"), by_mode.get("e+")
    if not (ec_b and bp_b) or ec_b["value"] is None or bp_b["value"] is None:
        return None
    tot = ec_b["value"] + bp_b["value"]
    if tot <= 0:
        return None
    m = re.search(r"[=~]\s*([0-9.]+)", ec_b["text"])
    unc = _unc(m.group(1), ec_b["unc"]) if m else None
    return 100 * ec_b["value"] / tot, (100 * unc / tot if unc else None)


def _split(mode, split, e, by_mode, r, shell):
    """(share of the mode taken by this channel, as 0..1 or None; text)."""
    if split is None:
        return 1.0, ""
    if split in ("gamma", "ic"):
        ic = _f((r or {}).get("ic_pct"))
        if e == 0:                          # no electrons: no conversion
            return (1.0, "bare: no conversion") if split == "gamma" else (0.0, "")
        if ic is None:
            return None, "γ / IC split unknown"
        s = ic / 100.0 if split == "ic" else 1.0 - ic / 100.0
        return s, f"{_pct(100 * s)} of IT (neutral atom)"
    if split in ("ec", "bplus"):
        # ENSDF (this daughter state's own feeding) first, NUBASE shown next to it
        ens_ec, ens_bp = _f((r or {}).get("ec_pct")), _f((r or {}).get("bplus_pct"))
        nub = _nubase_ec_split(by_mode)                   # (ec %, unc %) or None
        if e == 0:                          # no electrons: no EC
            return (1.0, "bare: no EC") if split == "bplus" else (0.0, "")
        name = "EC" if split == "ec" else "β⁺"
        parts, s = [], None
        if ens_ec is not None and ens_bp is not None and ens_ec + ens_bp > 0:
            v = 100 * (ens_ec if split == "ec" else ens_bp) / (ens_ec + ens_bp)
            s = v / 100.0
            parts.append(f"{_pct(v)} of β⁺ + EC (ENSDF, neutral atom)")
        if nub is not None:
            v = nub[0] if split == "ec" else 100.0 - nub[0]
            parts.append(f"NUBASE: {name} {v:.3g}" + (f" ± {nub[1]:.2g}" if nub[1] else "") + " %")
            if s is None:
                s = v / 100.0
                parts[-1] += " (used: no ENSDF split)"
            elif abs(100 * s - v) > 2 * (nub[1] or 0.5):
                parts.append("⚠ ENSDF and NUBASE disagree")
        if s is None:
            return None, "EC / β⁺ split unknown"
        return s, "; ".join(parts)
    if split in ("cont", "bound"):
        return None, "continuum / bound split not calculated yet"
    return 1.0, ""


# ===========================================================================
# Masses and frequencies of daughter ions
# ===========================================================================

def ion_rows(names):
    """DataFrame (index = ion name) with the columns the simulation and the
    hover labels use (m/q, m.e., T, E_x, BR, ...), for any ions: no Z/N or
    m/q limits.  Names that are not NUBASE ions are left out."""
    tab = nubase_table()
    recs = []
    for n in dict.fromkeys(names):
        p = parse_ion(n)
        if p is None or p["nuclide"] not in tab.index or not 1 <= p["q"] <= p["Z"]:
            continue
        r = tab.loc[p["nuclide"]].copy()
        s, s_unc = removed_binding_ev(p["Z"], p["q"])
        m_ion = r["atomic_mass_u"] - p["q"] * ELECTRON_MASS_U + s / 1000.0 / AMU_KEV
        if not np.isfinite(m_ion):
            continue
        r["ion"] = n
        r["electrons"] = p["electrons"]
        r["charge"] = p["q"]
        r["ion_mass_u"] = m_ion
        r["m/q"] = m_ion / p["q"]
        recs.append(r)
    if not recs:
        return pd.DataFrame(columns=["ion", "m/q"])
    df = pd.DataFrame(recs)
    df.index = df["ion"].astype(str)
    return df


def frequencies(names, ref_name, ref_rev_by_h, gamma_t, harmonics, correction_enabled=False,
                corr=(0.0, 0.0, 0.0), corr_by_h=None, ref_mq=None):
    """{ion: {h: f_sim}} for any ions, placed like the simulated lines
    (core/physics.py: from each harmonic's reference revolution frequency,
    then the 2nd-order correction, then × h).
    ref_rev_by_h: {h: reference revolution frequency (Hz)}."""
    from . import physics
    db = ion_rows(list(names) + [ref_name])
    if ref_mq is None:
        if ref_name not in db.index:
            raise ValueError(f"reference ion {ref_name} not found")
        ref_mq = float(db.loc[ref_name, "m/q"])
    db = db.loc[[n for n in dict.fromkeys(names) if n in db.index]]
    out = {n: {} for n in db.index}
    mq = db["m/q"].to_numpy(dtype=float)
    for h in harmonics:
        h = int(h)
        rev = (ref_rev_by_h or {}).get(h, (ref_rev_by_h or {}).get(str(h)))
        if rev is None:
            continue
        f = rev + physics.delta_f(rev, ref_mq, mq - ref_mq, gamma_t)
        if correction_enabled:
            f = physics.apply_correction(f, *physics._corr_for(h, corr_by_h, tuple(corr)))
        for n, v in zip(db.index, f * h):
            out[n][h] = float(v)
    return out


def hover_label(name):
    """Hover text for any ion (same style as the simulated lines)."""
    from .physics import build_hover_label
    db = ion_rows([name])
    return build_hover_label(name, db.iloc[0]) if len(db) else name
