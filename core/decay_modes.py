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

from .nubase_reader import (AMU_KEV, ELECTRON_MASS_U, get_base_dataframe, half_life,
                            removed_binding_ev)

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
           ("Internal conversion", 0, 0, 1, "electron", "ic"),
           ("Internal conversion ×2", 0, 0, 2, "electron", "ic2"),
           ("Pair conversion (e⁺e⁻)", 0, 0, 0, None, "pair")],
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
    _icc_data.cache_clear()
    _moments.cache_clear()


# ===========================================================================
# Internal conversion in an ion (BrIcc subshell coefficients x occupancy)
# ===========================================================================

ICC_FILE = os.path.join(_HERE, "icc_subshells.csv")
# subshells in the order an ion's electrons fill them (hydrogen-like order:
# right for the few-electron ions of the ring), with their capacities
_FILL = [("K", 2), ("L1", 2), ("L2", 2), ("L3", 4), ("M1", 2), ("M2", 2), ("M3", 4),
         ("M4", 4), ("M5", 6), ("N1", 2), ("N2", 2), ("N3", 4), ("N4", 4), ("N5", 6),
         ("N6", 6), ("N7", 8), ("O1", 2), ("O2", 2), ("O3", 4), ("O4", 4), ("O5", 6),
         ("O6", 6), ("O7", 8), ("P1", 2), ("P2", 2), ("P3", 4), ("Q1", 2)]
_NAME = {"K": "1s", "L1": "2s", "L2": "2p½", "L3": "2p³⁄₂", "M1": "3s", "M2": "3p½",
         "M3": "3p³⁄₂", "M4": "3d³⁄₂", "M5": "3d⁵⁄₂"}


@lru_cache(maxsize=1)
def _icc_data():
    """{parent: [rows]} from icc_subshells.csv; {} if missing."""
    out = {}
    if not os.path.exists(ICC_FILE):
        return out
    with open(ICC_FILE, encoding="utf-8") as fh:
        for r in csv.DictReader(l for l in fh if not l.startswith("#")):
            out.setdefault(r["parent"], []).append(r)
    return out


def occupancy(electrons):
    """[(subshell, electrons in it, capacity)] of an ion's ground state
    (filled in hydrogen-like order)."""
    out, left = [], int(electrons)
    for sh, cap in _FILL:
        if left <= 0:
            break
        n = min(cap, left)
        out.append((sh, n, cap))
        left -= n
    return out


def _ion_binding_kev(z, k):
    """Binding (keV) of the outermost electron of the ion of Z with k
    electrons (its ionization energy, NIST); used as the binding of the
    subshell that electron is in."""
    c = z - k
    s1, _ = removed_binding_ev(z, c + 1)
    s0, _ = removed_binding_ev(z, c)
    v = (s1 - s0) / 1000.0
    return v if np.isfinite(v) else None


def _shells(text):
    out = {}
    for part in str(text or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            x = _f(v)
            if x is not None:
                out[k.strip()] = x
    return out


def _dedupe(rows):
    """Rows of one parent without repeats (the same transition from two data sets)."""
    seen, out = set(), []
    for r in rows:
        k = ((r.get("step") or "isomer").strip(), (r.get("from_keV") or "").strip(),
             (r.get("transition_keV") or "").strip())
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def _alphas(r, z, electrons):
    """(alpha_atom, alpha_ion, alpha_pair) of one transition row for an ion
    with `electrons` electrons (None = the neutral atom: alpha_ion is then the
    atom's electron conversion).  alpha_ion None when unknown."""
    e_g = _f(r.get("transition_keV"))
    sh = _shells(r.get("shells"))
    a_atom = _f(r.get("alpha_total"))
    if a_atom is None:
        a_atom = _f(r.get("cc_ensdf"))
    if a_atom is None and sh:
        a_atom = sum(sh.values())
    a_pair = 0.0
    if e_g is not None and e_g > 1022.0 and sh and a_atom is not None:
        a_pair = max(0.0, a_atom - sum(sh.values()))
    if electrons is None:
        return a_atom, (None if a_atom is None else a_atom - a_pair), a_pair
    if electrons == 0:
        return a_atom, 0.0, a_pair
    if not sh or e_g is None:
        return a_atom, None, a_pair
    a_ion, k = 0.0, 0
    for name, n, cap in occupancy(electrons):
        k += n
        b = _ion_binding_kev(z, k)
        if b is not None and e_g <= b:
            continue
        a_ion += sh.get(name, 0.0) * n / cap
    return a_atom, a_ion, a_pair


def cascade_charges(nuclide, z, electrons):
    """Follow the isomer's decay down its gamma cascade (core/icc_subshells.csv,
    step "isomer" then "cascade") and count the conversions: each one takes
    an electron from the ion, which is assumed to settle into the ground
    configuration of the ion with one electron fewer before the next
    transition (atomic relaxation, fs, is much faster than the nuclear levels,
    ps and longer); Auger emission is not included.  At each level the
    transitions share the decays as RI·(1 + α + α_pair) for the electrons the
    ion has at that point.

    Returns None without cascade rows (old data file), else {"ion": {...},
    "atom": {...}, "steps", "notes"} with, per case, the shares of the IT
    decays: gamma (no conversion anywhere, isomeric step a gamma), pair (no
    electron conversion, isomeric step pair conversion), ic1 (exactly one
    electron converted, so the daughter is q+1), ic2 (two or more), and
    cascade_ic (the part of ic1 + ic2 from conversion below the isomer).
    "atom" uses the neutral-atom coefficients with no limit on electrons."""
    rows = _dedupe(_icc_data().get(nuclide, []))
    if not any((r.get("step") or "").strip() == "cascade" for r in rows) and \
            not any((r.get("from_keV") or "").strip() for r in rows):
        return None
    iso = [r for r in rows if (r.get("step") or "isomer").strip() != "cascade"]
    if not iso:
        return None
    top = _f(iso[0].get("from_keV"))
    by_level = {}
    for r in rows:
        lv = _f(r.get("from_keV"))
        if lv is not None:
            by_level.setdefault(round(lv, 1), []).append(r)
    notes = []

    def level_rows(e):
        if e is None:
            return []
        for k, v in by_level.items():
            if abs(k - e) <= max(1.0, 0.001 * e):
                return v
        return []

    def run(n_e):
        """{(electrons removed, isomeric step kind, any cascade conversion): p}."""
        memo = {}

        def walk(level_e, n, depth):
            key = (round(level_e, 1) if level_e is not None else None, n)
            if key in memo:
                return memo[key]
            trs = level_rows(level_e) if depth else iso
            if not trs or depth > 40:
                memo[key] = {0: 1.0}
                return memo[key]
            ws = []
            for r in trs:
                a_atom, a_ion, a_pair = _alphas(r, z, n)
                if a_ion is None:
                    a_ion = 0.0
                    notes.append(f"{r.get('transition_keV')} keV (cascade): no subshell "
                                 f"coefficients, taken as not converting")
                w = _f(r.get("gamma_ri"))
                if w is None and _f(r.get("gamma_ti")) is not None and a_atom is not None:
                    w = _f(r.get("gamma_ti")) / (1.0 + a_atom)
                if w is None:
                    w = 1.0 if len(trs) == 1 else 0.0
                ws.append((r, w * (1 + a_ion + a_pair), a_ion, a_pair))
            tot = sum(x[1] for x in ws)
            out = {}
            if tot <= 0:
                memo[key] = {0: 1.0}
                return memo[key]
            for r, w, a_ion, a_pair in ws:
                if w <= 0:
                    continue
                p = w / tot
                to = _f(r.get("to_keV"))
                # conversion: one electron fewer from here on
                p_c = a_ion / (1 + a_ion + a_pair)
                for removed, pc in (((1, p_c), (0, 1 - p_c))):
                    if pc <= 0:
                        continue
                    n2 = (n - removed) if n is not None else None
                    sub = walk(to, n2, depth + 1) if to is not None else {0: 1.0}
                    for k, q in sub.items():
                        out[k + removed] = out.get(k + removed, 0.0) + p * pc * q
            memo[key] = out
            return out

        # isomeric step split by kind, then the cascade below
        res = {"gamma": 0.0, "pair": 0.0, "ic1": 0.0, "ic2": 0.0, "cascade_ic": 0.0}
        ws = []
        for r in iso:
            a_atom, a_ion, a_pair = _alphas(r, z, n_e)
            if a_ion is None:
                return None
            w = _f(r.get("gamma_ri"))
            if w is None and _f(r.get("gamma_ti")) is not None and a_atom is not None:
                w = _f(r.get("gamma_ti")) / (1.0 + a_atom)
            if w is None:
                w = 1.0 if len(iso) == 1 else 0.0
            ws.append((r, w * (1 + a_ion + a_pair), a_ion, a_pair))
        tot = sum(x[1] for x in ws)
        if tot <= 0:
            return None
        for r, w, a_ion, a_pair in ws:
            p = w / tot
            to = _f(r.get("to_keV"))
            d = 1 + a_ion + a_pair
            for kind, pk, removed in (("gamma", 1 / d, 0), ("pair", a_pair / d, 0),
                                      ("ic", a_ion / d, 1)):
                if pk <= 0:
                    continue
                n2 = None if n_e is None else n_e - removed
                below = walk(to, n2, 1) if to is not None else {0: 1.0}
                for k, q in below.items():
                    tot_k = k + removed
                    share = p * pk * q
                    if tot_k == 0:
                        res[kind if kind != "ic" else "gamma"] += share
                    elif tot_k == 1:
                        res["ic1"] += share
                    else:
                        res["ic2"] += share
                    if k > 0:
                        res["cascade_ic"] += share
        return res

    ion = run(electrons)
    atom = run(None)
    if ion is None:
        return None
    steps = sorted({round(_f(r.get("from_keV")) or 0, 1) for r in rows if _f(r.get("from_keV"))},
                   reverse=True)
    if len(steps) > 1:
        notes.append("conversion followed down the γ cascade (levels "
                     + ", ".join(f"{x:g}" for x in steps) + " keV): each conversion removes an "
                     "electron; the ion relaxes to its ground configuration between transitions; "
                     "no Auger emission")
    return {"ion": ion, "atom": atom, "steps": steps, "notes": list(dict.fromkeys(notes))}


# ===========================================================================
# Hyperfine states of H-like ions (core/hyperfine.py)
# ===========================================================================

MOMENTS_FILE = os.path.join(_HERE, "nuclear_moments.csv")


@lru_cache(maxsize=1)
def _moments():
    """{nuclide: row} from nuclear_moments.csv (manual rows first)."""
    out = {}
    if not os.path.exists(MOMENTS_FILE):
        return out
    with open(MOMENTS_FILE, encoding="utf-8") as fh:
        rows = list(csv.DictReader(l for l in fh if not l.startswith("#")))
    for r in sorted(rows, key=lambda r: (r.get("source") or "").strip().lower() != "manual"):
        out.setdefault(r["nuclide"], r)
    return out


def magnetic_moment(nuclide):
    """{mu, signed, text, source} of a NUBASE state, or None.  ENSDF sometimes
    gives only |mu| (no sign): signed is then False."""
    r = _moments().get(nuclide)
    if not r:
        return None
    t = (r.get("mu_nm") or "").strip()
    mu = _f(t)
    if mu is None:
        return None
    unc = (r.get("mu_unc") or "").strip()
    return {"mu": mu, "signed": t[:1] in "+-", "source": r.get("source") or "",
            "text": f"{t}{'(' + unc + ')' if unc else ''} μN ({r.get('source') or '?'}"
                    f"{', ' + r['notes'] if r.get('notes') else ''})"}


def hyperfine_cascade(nuclide, z, electrons, p_mag=None):
    """The isomer's decay in an H-like ion (one 1s electron) from a single
    hyperfine state, followed down the gamma cascade (see core/hyperfine.py).

    Returns None for other charge states; else a dict:
      available (False: reason says why, e.g. data built before the spins),
      cases [{F, label, ion {gamma, pair, ic1, ic2, cascade_ic}, rate_ratio,
              factors {id(row): factor on the occupancy-scaled alpha},
              steps [text]}],
      moment, relax {dE_eV, tau_s, note}, p_mag, notes.
    One case when the sign of the isomer's moment is known, else one per F."""
    if electrons != 1:
        return None
    from . import hyperfine as hf
    p_mag = hf.MAGNETIC_P if p_mag is None else float(p_mag)
    out = {"available": False, "reason": "", "cases": [], "moment": None, "relax": None,
           "p_mag": p_mag, "notes": []}
    rows = _dedupe(_icc_data().get(nuclide, []))
    if not rows:
        out["reason"] = "no transition data"
        return out
    if not any("from_jpi" in r for r in rows):
        out["reason"] = ("level spins not in core/icc_subshells.csv yet: rebuild the data "
                         "(python -m core.build_decay_data)")
        return out
    iso = [r for r in rows if (r.get("step") or "isomer").strip() != "cascade"]
    if not iso:
        out["reason"] = "no transition leaves the isomer"
        return out
    jp0 = hf.parse_jpi(iso[0].get("from_jpi"))
    if jp0 is None:
        out["reason"] = f"isomer spin '{iso[0].get('from_jpi') or '?'}' unknown or ambiguous in ENSDF"
        return out
    i0 = jp0[0]
    notes = out["notes"]
    if jp0[2]:
        notes.append(f"isomer spin {iso[0].get('from_jpi')} tentative in ENSDF")
    mom = magnetic_moment(nuclide)
    out["moment"] = mom
    f_ground = hf.ground_f(i0, mom["mu"]) if (mom and mom["signed"]) else None
    if mom and mom["signed"]:
        dE = hf.hfs_splitting_ev(z, i0, mom["mu"])
        tau = hf.hfs_lifetime_s(z, i0, mom["mu"])
        if dE and tau:
            out["relax"] = {"dE_eV": dE, "tau_s": tau,
                            "note": (f"hyperfine splitting ≈ {dE:.2g} eV, upper state lives "
                                     f"≈ {tau:.2g} s (estimate scaled from ²⁰⁹Bi⁸²⁺)")}
            if tau > 0.1:
                notes.append(f"the upper hyperfine state lives ≈ {tau:.2g} s: the ions may not all "
                             f"be in the lower state yet, so the true value lies between this and "
                             f"the statistical one")
    by_level = {}
    for k, r in enumerate(rows):
        lv = _f(r.get("from_keV"))
        if lv is not None:
            by_level.setdefault(round(lv, 1), []).append((k, r))
    iso_k = [(k, r) for k, r in enumerate(rows) if (r.get("step") or "isomer").strip() != "cascade"]

    def level_rows(e):
        if e is None:
            return []
        for key, v in by_level.items():
            if abs(key - e) <= max(1.0, 0.001 * e):
                return v
        return []

    info = {}                                   # row index -> transition data, notes once

    def tdata(k, r):
        if k in info:
            return info[k]
        a_atom, a_one, a_pair = _alphas(r, z, 1)          # a_one: occupancy-scaled (alpha_K / 2)
        jf, jt = hf.parse_jpi(r.get("from_jpi")), hf.parse_jpi(r.get("to_jpi"))
        mults, mnote = hf.multipole_shares(r.get("multipolarity"), r.get("mixing_ratio"),
                                           r.get("k_pure"), _shells(r.get("shells")).get("K"))
        e_txt = f"{r.get('transition_keV')} keV {r.get('multipolarity') or ''}".strip()
        ok = jf is not None and jt is not None and mults is not None
        if mnote:
            notes.append(mnote)
        if not ok:
            why = ("spins unknown" if (jf is None or jt is None) else mnote)
            notes.append(f"{e_txt}: {why}; statistical (occupancy) value used and the hyperfine "
                         f"state not followed below it")
        for j in (jf, jt):
            if j is not None and j[2]:
                notes.append(f"{e_txt}: spin {r.get('from_jpi')} → {r.get('to_jpi')} "
                             f"includes tentative values")
        w = _f(r.get("gamma_ri"))
        if w is None and _f(r.get("gamma_ti")) is not None and a_atom is not None:
            w = _f(r.get("gamma_ti")) / (1.0 + a_atom)
        info[k] = {"a_atom": a_atom, "a_one": a_one or 0.0, "a_pair": a_pair, "w": w,
                   "ok": ok, "I": jf[0] if jf else None, "If": jt[0] if jt else None,
                   "mults": mults, "txt": e_txt, "to": _f(r.get("to_keV"))}
        return info[k]

    def factor(t, F):
        if F is None or not t["ok"]:
            return 1.0
        return sum(ks * hf.f_mult(t["I"], t["If"], kind, L, F, p_mag)
                   for kind, L, gs, ks in t["mults"])

    def next_pop(t, F):
        """{F' (None = not followed): p} after a non-converting step."""
        if F is None or not t["ok"]:
            return {None: 1.0}
        out_ = {}
        for F2 in hf.f_values(t["If"]):
            p = sum(gs * float(hf.recouple(t["I"], t["If"], L, F, F2))
                    for kind, L, gs, ks in t["mults"])
            if p > 0:
                out_[F2] = out_.get(F2, 0.0) + p
        return out_ or {None: 1.0}

    def weights(trs):
        ts = [(k, r, tdata(k, r)) for k, r in trs]
        ws = [t["w"] for _, _, t in ts]
        if len(ts) == 1 and ws[0] is None:
            ws = [1.0]
        return [(k, r, t, w or 0.0) for (k, r, t), w in zip(ts, ws)]

    memo = {}

    def walk(level_e, F, depth):
        """Probability that the ion stays at its charge below this level."""
        key = (round(level_e, 1) if level_e is not None else None, F)
        if key in memo:
            return memo[key]
        trs = level_rows(level_e)
        if not trs or depth > 40:
            return 1.0
        ws = weights(trs)
        tot = sum(w * (1 + t["a_one"] * factor(t, F) + t["a_pair"]) for _, _, t, w in ws)
        if tot <= 0:
            return 1.0
        stay = 0.0
        for k, r, t, w in ws:
            if w <= 0:
                continue
            a = t["a_one"] * factor(t, F)
            p_keep = w * (1 + t["a_pair"]) / tot           # gamma or pair: electron stays
            if t["to"] is None:
                stay += p_keep
                continue
            for F2, q in next_pop(t, F).items():
                stay += p_keep * q * walk(t["to"], F2, depth + 1)
        memo[key] = stay
        return stay

    def forbidden_check(t, F):
        """Note when the leading wave of a magnetic multipole cannot convert from F:
        the result then rests on the weaker wave alone (the share setting)."""
        for kind, L, gs, ks in t["mults"]:
            if kind != "M" or ks < 0.5:
                continue
            lead = float(hf.f_wave(t["I"], t["If"], L, hf.Fr(L) - hf.HALF, F))
            if lead == 0:
                notes.append(f"{t['txt']} from F = {F}: the leading electron wave cannot convert "
                             f"(angular momentum), so its conversion comes only from the weaker "
                             f"wave and depends on the leading-wave share setting")

    cases = [f_ground] if f_ground is not None else hf.f_values(i0)
    ws_iso = weights(iso_k)
    if any(t["a_atom"] is None for _, _, t, _ in ws_iso):
        out["reason"] = "conversion coefficient of an isomeric transition unknown"
        return out
    den_atom = sum(w * (1 + t["a_atom"]) for _, _, t, w in ws_iso)
    for F in cases:
        res = {"gamma": 0.0, "pair": 0.0, "ic1": 0.0, "ic2": 0.0, "cascade_ic": 0.0}
        tot = sum(w * (1 + t["a_one"] * factor(t, F) + t["a_pair"]) for _, _, t, w in ws_iso)
        steps, facs = [], {}
        for k, r, t, w in ws_iso:
            if w <= 0:
                continue
            fac = factor(t, F)
            facs[id(r)] = fac
            a = t["a_one"] * fac
            p = w / tot
            res["ic1"] += p * a
            for kind, pk in (("gamma", p * 1.0), ("pair", p * t["a_pair"])):
                if pk <= 0:
                    continue
                if t["to"] is None:
                    res[kind] += pk
                    continue
                below = sum(q * walk(t["to"], F2, 1) for F2, q in next_pop(t, F).items())
                res[kind] += pk * below
                res["ic1"] += pk * (1 - below)
                res["cascade_ic"] += pk * (1 - below)
            if t["ok"]:
                steps.append(f"{t['txt']}: factor {fac:.3g} on α_K/2")
                forbidden_check(t, F)
        # cascade factors from the dominant path, for the notes
        seen = set()

        def describe(level_e, pop, depth=0):
            for k, r in level_rows(level_e):
                t = tdata(k, r)
                if k in seen or not t["ok"] or depth > 10:
                    continue
                seen.add(k)
                fs = [(F2, q) for F2, q in pop.items() if F2 is not None and q > 1e-9]
                if fs:
                    eff = sum(q * factor(t, F2) for F2, q in fs) / sum(q for _, q in fs)
                    for F2, q in fs:
                        if q > 0.1:
                            forbidden_check(t, F2)
                    pops = ", ".join(f"F = {F2} {100 * q:.0f} %" for F2, q in fs)
                    steps.append(f"{t['txt']} (cascade; {pops}): mean factor {eff:.3g} on α_K/2")
                    nxt = {}
                    for F2, q in fs:
                        for F3, q3 in next_pop(t, F2).items():
                            nxt[F3] = nxt.get(F3, 0.0) + q * q3
                    if t["to"] is not None:
                        describe(t["to"], nxt, depth + 1)

        for k, r, t, w in ws_iso:
            if t["to"] is not None and t["ok"]:
                describe(t["to"], next_pop(t, F))
        if f_ground is not None:
            label = f"F = {F}"
        else:
            sign = ">" if (i0 > 0 and F == i0 - hf.HALF) else "<"
            label = f"F = {F} (if μ {sign} 0)" if i0 > 0 else f"F = {F}"
        out["cases"].append({"F": str(F), "label": label, "ion": res,
                             "rate_ratio": tot / den_atom if den_atom > 0 else None,
                             "factors": facs, "steps": steps})
    out["available"] = True
    if mom is None:
        notes.append(f"no magnetic moment known for {nuclide} (add one to core/nuclear_moments.csv): "
                     f"both hyperfine states shown")
    elif not mom["signed"]:
        notes.append(f"the sign of {nuclide}'s magnetic moment is not known ({mom['text']}): both "
                     f"hyperfine states shown")
    if p_mag < 1:
        notes.append(f"magnetic transitions: {100 * p_mag:.0f} % of α_K in the leading electron "
                     f"wave (j = L − ½)")
    notes.append("hyperfine values: leading-order partial waves (electron spin a spectator; "
                 "electric multipoles unchanged), multipole interference left out")
    out["notes"] = list(dict.fromkeys(notes))
    return out


def ion_conversion(nuclide, z, electrons):
    """Internal conversion of the isomeric transition(s) of `nuclide` in an
    ion with `electrons` bound electrons.

    alpha_ion of each transition = sum over the ion's occupied subshells of
    BrIcc's neutral-atom subshell coefficient x (electrons in it / capacity),
    leaving out subshells bound more strongly than the transition energy.
    The gamma rates are the same as in the atom, so with gamma intensities w:
      IT rate (ion) / IT rate (atom) = sum w (1 + alpha_ion) / sum w (1 + alpha_atom)
      conversion share (ion)         = sum w alpha_ion / sum w (1 + alpha_ion)

    Returns None when there are no transition data, else a dict:
    ic_ion, ic_atom (shares 0..1), rate_ratio (or None if not known),
    label, notes."""
    rows = [r for r in _icc_data().get(nuclide, [])
            if (r.get("step") or "isomer").strip() != "cascade"]
    rows = _dedupe(rows)
    if not rows:
        return None
    notes, items = [], []
    occ = occupancy(electrons)
    for r in rows:
        e_g = _f(r.get("transition_keV"))
        sh = _shells(r.get("shells"))
        a_atom = _f(r.get("alpha_total"))
        if a_atom is None:
            a_atom = _f(r.get("cc_ensdf"))
        if a_atom is None and sh:
            a_atom = sum(sh.values())
        # pair conversion (above 2 m_e c^2): in BrIcc's total but not in the
        # subshells, and needs no atomic electrons, so the ion keeps it
        a_pair = 0.0
        if e_g is not None and e_g > 1022.0 and sh and a_atom is not None:
            a_pair = max(0.0, a_atom - sum(sh.values()))
        if electrons == 0:
            a_ion = 0.0
        elif sh and e_g is not None:
            a_ion, k = 0.0, 0
            for name, n, cap in occ:
                k += n
                b = _ion_binding_kev(z, k)
                if b is not None and e_g <= b:
                    notes.append(f"{e_g:g} keV is below the {name} ({_NAME.get(name, name)}) "
                                 f"binding of {b:.1f} keV in this ion: no {name} conversion")
                    continue
                a_ion += sh.get(name, 0.0) * n / cap
        else:
            a_ion = None
        w = _f(r.get("gamma_ri"))
        if w is None and _f(r.get("gamma_ti")) is not None and a_atom is not None:
            w = _f(r.get("gamma_ti")) / (1.0 + a_atom)
        fracs = []                     # (subshell, electrons / capacity) used in the ion
        if electrons and sh and e_g is not None:
            k = 0
            for name, n, cap in occ:
                k += n
                b = _ion_binding_kev(z, k)
                if b is None or e_g > b:
                    fracs.append((name, n / cap))
        items.append({"E": e_g, "a_atom": a_atom, "a_ion": a_ion, "a_pair": a_pair, "w": w,
                      "row": r, "sh": sh, "fracs": fracs,
                      "note": r.get("notes") or ""})
    if len(items) == 1 and items[0]["w"] is None:
        items[0]["w"] = 1.0
    used = [it for it in items if it["w"] is not None and it["w"] > 0]
    for it in items:
        if it not in used:
            notes.append(f"no γ intensity for the {it['E']:g} keV transition: left out")
    if not used:
        return None
    for it in used:
        if it["note"]:
            notes.append(f"{it['E']:g} keV: {it['note']}")
    out = {"ic_ion": None, "ic_atom": None, "pair_ion": 0.0, "pair_atom": 0.0,
           "rate_ratio": None, "notes": notes, "label": "", "items": used,
           "electrons": electrons}
    # shares of the IT decays: gamma, electron conversion (q+1) and pair
    # conversion (e+e-, charge unchanged); the rates include all three
    out["pair_atom"] = out["pair_ion"] = 0.0
    if all(it["a_atom"] is not None for it in used):
        den = sum(it["w"] * (1 + it["a_atom"]) for it in used)
        out["pair_atom"] = sum(it["w"] * it["a_pair"] for it in used) / den
        out["ic_atom"] = sum(it["w"] * (it["a_atom"] - it["a_pair"]) for it in used) / den
        if all(it["a_ion"] is not None for it in used):
            den_i = sum(it["w"] * (1 + it["a_ion"] + it["a_pair"]) for it in used)
            out["ic_ion"] = sum(it["w"] * it["a_ion"] for it in used) / den_i
            out["pair_ion"] = sum(it["w"] * it["a_pair"] for it in used) / den_i
            out["rate_ratio"] = den_i / den
    try:
        out["cascade"] = cascade_charges(nuclide, z, electrons)
    except Exception as exc:                 # never lose the table over this
        out["cascade"] = None
        notes.append(f"cascade not followed: {exc}")
    if out["cascade"]:
        notes += out["cascade"]["notes"]
    if electrons == 0:
        out["label"] = "bare: no conversion"
    else:
        out["label"] = (f"BrIcc scaled to this ion's {electrons} electron"
                        f"{'s' if electrons > 1 else ''} "
                        f"({', '.join(f'{n} in {s}' for s, n, _ in occ)})")
        if out["ic_ion"] is None:
            notes.append("BrIcc subshell values missing for a transition: ion value unknown")
    if electrons > 28:
        notes.append("many electrons: subshell filling and neutral-atom coefficients are rough")
    return out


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


def decay_table(ion, p_mag=None):
    """Decay channels of an ion ('m186Hf72+').  p_mag: share of alpha_K in the
    leading electron wave of magnetic transitions for the H-like hyperfine
    values (None = core/hyperfine.MAGNETIC_P).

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

    itc = _ion_it(p["nuclide"], z, e, by_mode, data.get((p["nuclide"], "IT"), []))
    scale = None                       # this ion's mode %: neutral % -> ion %
    if itc and itc.get("rate_ratio") is not None and "IT" in by_mode:
        it_pct = by_mode["IT"]["value"] if by_mode["IT"]["rel"] in ("=", "~") else None
        if it_pct is None and len([b for b in modes if b["mode"] not in _PART_OF]) == 1:
            it_pct = 100.0
        if it_pct is not None:
            r_ = itc["rate_ratio"]
            tot_ion = it_pct * r_ + (100.0 - it_pct)        # in units of the atom's rate
            scale = {"IT": 100.0 * it_pct * r_ / tot_ion / it_pct if it_pct else 0.0,
                     "other": 100.0 / tot_ion}
            hl = half_life(p["nuclide"]) or {}
            if hl.get("value_s") and hl.get("relation") in ("=", "~") and tot_ion > 0:
                t_ion = hl["value_s"] * 100.0 / tot_ion
                out["t_half_ion"] = _t_fmt(t_ion)
            out["t_half_ion_note"] = itc["label"]
            if itc.get("items"):
                try:
                    unc = ion_halflife(p["nuclide"], itc, by_mode)
                except Exception as exc:        # never lose the table over this
                    unc = None
                    out["notes"].append(f"ion half-life uncertainty not calculated: {exc}")
                if unc:
                    out["t_half_ion"] = unc["text"]
                    out["t_half_ion_unc"] = unc
                    parts = ", ".join(f"{k} {100 * f:.0f} %" for k, f in unc["parts"])
                    out["t_half_ion_note"] += (f". Uncertainty (68 %, Monte Carlo, {MC_SAMPLES} "
                                               f"samples) from: {parts or 'none'}")
    out["it_conversion"] = {k: v for k, v in (itc or {}).items() if k != "items"} or None

    # H-like: the same from a single hyperfine state (core/hyperfine.py), side by side
    hf_cases = []
    if e == 1 and itc and itc.get("items"):
        try:
            hfc = hyperfine_cascade(p["nuclide"], z, e, p_mag)
        except Exception as exc:            # never lose the table over this
            hfc = {"available": False, "reason": f"not calculated: {exc}", "cases": [],
                   "notes": []}
        if hfc is not None:
            out["hyperfine"] = {k: v for k, v in hfc.items() if k != "cases"}
            out["hyperfine"]["cases"] = [{k: v for k, v in c.items() if k != "factors"}
                                         for c in hfc["cases"]]
            if not hfc["available"]:
                out["notes"].append("Hyperfine (H-like) values not calculated: " + hfc["reason"])
            for c in hfc["cases"]:
                hc = {"label": c["label"], "ion": c["ion"], "scale": None, "t": None}
                it_pct = None
                if "IT" in by_mode:
                    it_pct = by_mode["IT"]["value"] if by_mode["IT"]["rel"] in ("=", "~") else None
                    if it_pct is None and len([b for b in modes if b["mode"] not in _PART_OF]) == 1:
                        it_pct = 100.0
                r_ = c["rate_ratio"]
                if it_pct is not None and r_ is not None:
                    tot_ion = it_pct * r_ + (100.0 - it_pct)
                    hc["scale"] = {"IT": 100.0 * r_ / tot_ion if it_pct else 0.0,
                                   "other": 100.0 / tot_ion}
                    itc_hf = dict(itc, rate_ratio=r_,
                                  items=[dict(it, hf=c["factors"].get(id(it["row"]), 1.0))
                                         for it in itc["items"]])
                    try:
                        hc["t"] = ion_halflife(p["nuclide"], itc_hf, by_mode)
                    except Exception:
                        hc["t"] = None
                hf_cases.append(hc)
            out["t_half_ion_hf"] = [{"label": h["label"], "text": h["t"]["text"],
                                     "value": h["t"]["value"], "lo": h["t"]["lo"],
                                     "hi": h["t"]["hi"]} for h in hf_cases if h["t"]]
    if not out.get("t_half_ion_unc"):
        out["t_half_ion_reason"] = _no_ion_reason(p["nuclide"], out["br"], by_mode, itc)
        if "IT" in by_mode:
            out["notes"].append("No half-life for this ion: " + out["t_half_ion_reason"])

    for b in modes:
        mode = b["mode"]
        if mode in _PART_OF and _PART_OF[mode] in by_mode:
            continue                           # shown inside B+ as its EC / beta+ shares
        chans = _channels_for(mode)
        mode_pct = b["value"] if b["rel"] in ("=", "~") else None
        mode_pct0 = mode_pct
        pct_text = br_text(b)
        if scale is not None and mode_pct is not None:
            f_ = scale["IT"] if mode == "IT" else scale["other"]
            if abs(f_ - 1.0) > 1e-6:
                pct_text = f"{_pct(mode_pct * f_)} in this ion ({br_text(b)} neutral)"
            mode_pct = mode_pct * f_
        base = {"mode": mode, "mode_name": MODE_NAMES.get(mode, mode), "mode_pct": pct_text}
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
            if split == "pair" and not ((itc or {}).get("pair_atom") or 0) > 0:
                continue                       # below 1022 keV: no pair conversion
            if split == "ic2" and not ((((itc or {}).get("cascade") or {}).get("ion") or {})
                                       .get("ic2") or 0) > 1e-6:
                continue                       # needs two conversions (2+ electrons)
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
                share, split_text = _split(mode, split, e, by_mode, r, shell, itc)
                if split == "bound":
                    note = ("needs an empty bound orbit: "
                            + ("K shell (bare)" if e == 0 else "K shell (one vacancy)" if e == 1
                               else "L or higher shells (K shell full)"))
                if split in ("ic", "ic2") and e > 0:
                    note = f"{shell}: fewer electrons than the neutral atom, so less conversion"
                    if (itc or {}).get("cascade"):
                        note += "; includes conversion in the γ cascade below the isomer"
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
                prob_hf = []
                if hf_cases and prob is not None and mode_pct0 is not None and not reason:
                    key = {"gamma": "gamma", "ic": "ic1", "ic2": "ic2", "pair": "pair"}.get(split)
                    for h in hf_cases:
                        if h["scale"] is None:
                            continue
                        sh_ = (h["ion"][key] if (mode == "IT" and key) else share)
                        f_ = h["scale"]["IT"] if mode == "IT" else h["scale"]["other"]
                        if sh_ is None:
                            continue
                        ph = mode_pct0 * f_ * sh_ * ((feed / 100.0) if feed is not None else 1.0)
                        prob_hf.append({"label": h["label"], "prob": ph})
                    if prob_hf and (mode == "IT" or any(abs(x["prob"] - prob) > 0.005
                                                        for x in prob_hf)):
                        split_text = "; ".join(x for x in (split_text, "hyperfine " + ", ".join(
                            f"{x['label']}: {_pct(x['prob'])}" for x in prob_hf)) if x)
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
                    "split_text": split_text, "prob_hf": prob_hf,
                    "feed_text": (f"{_pct(feed)} of {MODE_NAMES.get(mode, mode)} ends in "
                                  f"{'the g.s.' if not flag else 'this isomer'}"
                                  if feed is not None else
                                  "daughter state not known: ground state assumed"
                                  if r is None else "feeding unknown"),
                    "note": "; ".join(x for x in (note, (r or {}).get("notes", "")) if x),
                    "source": "NUBASE2020" + (f" + {src_row}" if src_row else ""),
                })
    if out.get("t_half_ion_unc"):
        u = out["t_half_ion_unc"]
        parts = ", ".join(f"{k} {100 * f:.0f} %" for k, f in u["parts"])
        out["notes"].append(f"Ion half-life {u['text']} (68 % interval, Monte Carlo): "
                            f"uncertainty from {parts or 'none'}; includes "
                            f"{ION_ICC_MODEL_UNC:.0%} for scaling neutral-atom coefficients "
                            f"to the ion.")
        out["notes"] += u["notes"]
    hfo = out.get("hyperfine") or {}
    if hfo.get("available"):
        txt = ("Hyperfine (H-like, one 1s electron in a single hyperfine state, shown next to the "
               "statistical values): ")
        parts = []
        for c, h in zip(hfo["cases"], hf_cases):
            t_ = f", ion T½ {h['t']['text']}" if h.get("t") else ""
            parts.append(f"{c['label']}: {_pct(100 * c['ion']['gamma'])} without conversion{t_} "
                         f"[{'; '.join(c['steps'])}]")
        out["notes"].append(txt + " · ".join(parts))
        if hfo.get("moment"):
            out["notes"].append(f"Magnetic moment of {p['nuclide']}: {hfo['moment']['text']}")
        if hfo.get("relax"):
            out["notes"].append("Hyperfine relaxation: " + hfo["relax"]["note"])
        out["notes"] += hfo.get("notes") or []
    if itc:
        if itc.get("label"):
            out["notes"].append("IT conversion: " + itc["label"] +
                                ("" if e == 0 else " (BrIccFO, neutral-atom subshell coefficients)"))
        out["notes"] += list(dict.fromkeys(itc.get("notes") or []))
    if any(r["mode"] in ("B-", "B+") for r in out["rows"]):
        out["notes"].append("β and EC shares are neutral-atom values; for IT, conversion is "
                            "scaled to this ion's electrons where BrIcc data exist.")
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


# ---------------------------------------------------------------------------
# Uncertainty of the ion's half-life (Monte Carlo)
# ---------------------------------------------------------------------------

# Relative uncertainty given to the ion's conversion coefficient for the
# occupancy-scaling approximation itself (neutral-atom BrIcc coefficients
# scaled by the ion's electrons; the electrons' wavefunctions in a highly
# charged ion differ from the atom's).  "A few %" in the literature: 5 %
# chosen on 14 Dec 2026 as a conservative value.
ION_ICC_MODEL_UNC = 0.05
MC_SAMPLES = 10000
_MC_SOURCES = ("NUBASE T½", "IT branch", "BrIcc coefficients", "γ intensities",
               f"ion scaling ({ION_ICC_MODEL_UNC:.0%})")


def _unc(row, key):
    """Absolute uncertainty column -> float, (plus, minus) or None."""
    t = str((row or {}).get(key) or "").strip()
    if not t:
        return None
    m = re.fullmatch(r"\+([0-9.eE+-]+?)-([0-9.eE+-]+)", t)
    if m:
        a, b = _f(m.group(1)), _f(m.group(2))
        return (a, b) if a is not None and b is not None else None
    return _f(t)


def _draw(rng, value, unc, n, low=0.0, high=None):
    """n samples of a value with a (possibly asymmetric) 1-sigma uncertainty,
    kept within [low, high]."""
    if value is None:
        return None
    if unc is None or unc == 0:
        return np.full(n, float(value))
    z = rng.standard_normal(n)
    if isinstance(unc, tuple):
        x = value + np.where(z >= 0, unc[0], unc[1]) * z
    else:
        x = value + unc * z
    if low is not None:
        x = np.maximum(x, low)
    if high is not None:
        x = np.minimum(x, high)
    return x


def _shell_uncs(text):
    out = {}
    for part in str(text or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = _unc({"x": v}, "x")
    return out


def _it_samples(itc, rng, n, on):
    """Samples of the IT rate ratio ion/atom; `on` = set of sources varied."""
    items, e = itc["items"], itc["electrons"]
    model = (1.0 + ION_ICC_MODEL_UNC * rng.standard_normal(n)
             if _MC_SOURCES[4] in on else np.ones(n))
    model = np.maximum(model, 0.0)
    num = np.zeros(n)
    den = np.zeros(n)
    for it in items:
        r, sh = it["row"], it["sh"]
        vary_b = _MC_SOURCES[2] in on
        if sh:
            su = _shell_uncs(r.get("shells_unc"))
            draw = {k: (_draw(rng, v, su.get(k), n) if vary_b else np.full(n, v))
                    for k, v in sh.items()}
            delta = sum(draw[k] - sh[k] for k in sh)
            a_atom = it["a_atom"] + delta
            a_ion = (sum(draw.get(name, 0.0) * f for name, f in it["fracs"]) * model
                     * it.get("hf", 1.0) if e else np.zeros(n))
        else:                              # bare ion with only the total known
            unc = _unc(r, "alpha_total_unc") if r.get("alpha_total") else _unc(r, "cc_ensdf_unc")
            a_atom = _draw(rng, it["a_atom"], unc if vary_b else None, n)
            a_ion = np.zeros(n)
        w = it["w"]
        wu = _unc(r, "gamma_ri_unc") if _MC_SOURCES[3] in on else None
        if len(items) > 1 and r.get("gamma_ri"):
            w = _draw(rng, w, wu, n)
        else:
            w = np.full(n, float(w))
        num += w * (1.0 + a_ion + it["a_pair"])
        den += w * (1.0 + a_atom)
    return num / den


def ion_halflife(nuclide, itc, by_mode, seed=20261214):
    """The ion's half-life with its uncertainty (Monte Carlo, MC_SAMPLES).

    T(ion) = T(atom) * 100 / (IT% * r + 100 - IT%),  r = IT rate ion / atom.
    Varied: NUBASE half-life and IT %, BrIcc subshell coefficients (each one
    independently; their uncertainties include the transition-energy and
    mixing-ratio ones), gamma intensities (several transitions), and the
    ion-scaling approximation (ION_ICC_MODEL_UNC).

    Returns None if it cannot be worked out, else a dict: value (s, from the
    central inputs), lo, hi (16th / 84th percentiles, s), text, parts
    [(source, share of the variance)], notes."""
    if not itc or itc.get("rate_ratio") is None or "IT" not in by_mode:
        return None
    b = by_mode["IT"]
    it_pct = b["value"] if b["rel"] in ("=", "~") else None
    others = [m for m in by_mode if m not in _PART_OF and m != "IT"]
    if it_pct is None and not others:
        it_pct = 100.0
    if it_pct is None:
        return None
    m = re.search(r"[=~]\s*([0-9.]+)", b["text"])
    from .build_icc_data import abs_unc
    it_unc = abs_unc(m.group(1), b["unc"]) if (m and b["unc"]) else None
    hl = half_life(nuclide) or {}
    t0 = hl.get("value_s")
    if not t0:
        return None
    notes = []
    exact = hl.get("relation") == "="
    if not exact:
        notes.append(f"NUBASE half-life is {'approximate' if hl.get('relation') == '~' else 'a limit'}"
                     f" ({hl.get('text')}): its uncertainty is not included")
    if hl.get("systematics"):
        notes.append("NUBASE half-life is an estimate from systematics (#)")
    r0 = itc["rate_ratio"]
    value = t0 * 100.0 / (it_pct * r0 + 100.0 - it_pct)

    def run(on, rng):
        n = MC_SAMPLES
        t = _draw(rng, t0, hl.get("err_s") if (exact and _MC_SOURCES[0] in on) else None, n)
        p = _draw(rng, it_pct, it_unc if _MC_SOURCES[1] in on else None, n, 0.0, 100.0)
        r = _it_samples(itc, rng, n, on)
        return t * 100.0 / (p * r + 100.0 - p)

    rng = np.random.default_rng(seed)
    allx = run(set(_MC_SOURCES), rng)
    lo, hi = np.percentile(allx, [15.865, 84.135])
    parts = []
    var = {}
    for src in _MC_SOURCES:
        x = run({src}, np.random.default_rng(seed))
        var[src] = float(np.var(x))
    tot = sum(var.values())
    if tot > 0:
        parts = sorted(((k, v / tot) for k, v in var.items() if v / tot >= 0.005),
                       key=lambda kv: -kv[1])
    return {"value": value, "lo": float(lo), "hi": float(hi), "parts": parts,
            "text": _t_fmt_unc(value, float(lo), float(hi)), "notes": notes}


def _t_fmt_unc(v, lo, hi):
    """'1.44 ± 0.04 s' or '1.44 +0.05 −0.04 s' in a readable unit."""
    for unit, f in (("y", 365.2422 * 86400), ("d", 86400), ("h", 3600), ("min", 60), ("s", 1),
                    ("ms", 1e-3), ("µs", 1e-6), ("ns", 1e-9), ("ps", 1e-12)):
        if v >= f or unit == "ps":
            break
    up, dn = max(hi - v, 0.0) / f, max(v - lo, 0.0) / f
    x = v / f
    big = max(up, dn)
    if big <= 0:
        return f"{x:.3g} {unit}"
    # two significant digits on the uncertainty, value to the same decimal
    dec = max(0, 1 - int(np.floor(np.log10(big))))
    if abs(up - dn) <= 0.1 * big:
        return f"{x:.{dec}f} ± {big:.{dec}f} {unit}"
    return f"{x:.{dec}f} +{up:.{dec}f} −{dn:.{dec}f} {unit}"


_BR_MODES = {"B-": "β⁻", "B+": "β⁺", "A": "α", "EC": "EC", "IT": "IT", "SF": "SF"}


def _readable_br(br):
    """NUBASE decay-mode string 'B-=100;B-n=0.3' -> 'β⁻ 100 %, β⁻n 0.3 %'."""
    out = []
    for part in str(br or "").split(";"):
        m = re.match(r"\s*([A-Za-z+-]+?)\s*([=<>~?]+)\s*(.*)$", part)
        if not m:
            if part.strip():
                out.append(part.strip())
            continue
        mode, rel, val = m.groups()
        name = _BR_MODES.get(mode) or next((v + mode[len(k):] for k, v in _BR_MODES.items()
                                            if mode.startswith(k) and k in ("B-", "B+")), mode)
        rel = "" if rel == "=" else rel + " "
        out.append(f"{name} {rel}{val} %" if val else f"{name} {rel}".strip())
    return ", ".join(out) or "no decay modes"


def _no_ion_reason(nuclide, br, by_mode, itc):
    """Plain-language reason why the ion's half-life cannot be worked out."""
    if "IT" not in by_mode and nuclide[:1].isdigit():
        # Ground state: no isomeric transition, so no conversion to scale. No ";" here:
        # branching_fit.py shows only the text before the first one.
        return (f"{nuclide} is a ground state ({_readable_br(br)}), so it has no isomeric "
                f"transition and no internal conversion to scale to the charge state: the "
                f"NUBASE2020 atom half-life is used unchanged (charge-state effects on β decay, "
                f"e.g. bound-state β⁻, are not included yet)")
    if "IT" not in by_mode:
        return (f"NUBASE2020 gives {nuclide} no IT branch ({br or 'no decay modes'}); so far "
                f"only internal conversion is scaled to the ion's charge state")
    hl = half_life(nuclide)
    if hl is None:
        return f"{nuclide} is not in NUBASE2020"
    if hl["status"] != "value":
        return f"the NUBASE2020 half-life of {nuclide} is {hl['status']} ('{hl['text']}')"
    if itc is None:
        rows = _icc_data().get(nuclide)
        if not rows:
            return (f"ENSDF's adopted levels list no γ transitions leaving the {nuclide} isomer, "
                    f"so there are no conversion coefficients to scale")
        return ("none of the transitions leaving the isomer has a γ intensity in ENSDF, so they "
                "can't be weighted")
    if itc.get("rate_ratio") is None:
        bad = [f"{it['E']:g} keV ({it['note'] or 'no BrIcc subshell coefficients'})"
               for it in itc.get("items") or [] if it.get("a_ion") is None]
        return ("BrIcc could not be used for " + "; ".join(bad) if bad else
                "the conversion coefficients of the isomeric transition are not known")
    b = by_mode["IT"]
    t0, r = hl["value_s"], itc["rate_ratio"]
    if b["value"] is None or b["rel"] not in ("=", "~"):
        what = ("unknown" if b["value"] is None else
                f"only a limit ({b['rel']} {b['value']:g} %)")
        txt = (f"NUBASE2020 gives the IT branch of {nuclide} as {what} ('{br}'), so how much the "
               f"change in conversion shortens or lengthens the half-life is not known")
        if t0 and r > 0:
            txt += (f"; if every decay were IT, this ion's half-life would be "
                    f"{_t_fmt(t0 / r)} (atom {_t_fmt(t0)})")
        return txt
    if hl["relation"] not in ("=", "~"):
        return f"the NUBASE2020 half-life of {nuclide} is only a limit ('{hl['text']}')"
    return "the ion's half-life could not be worked out"


def _ion_it(nuclide, z, e, by_mode, it_rows):
    """Ion IT conversion info (ion_conversion), with a fallback for bare
    ions from the neutral conversion share in decay_data.csv."""
    if "IT" not in by_mode:
        return None
    itc = ion_conversion(nuclide, z, e)
    if itc is not None:
        return itc
    if e == 0 and it_rows:
        ic = _f(it_rows[0].get("ic_pct"))
        if ic is not None:
            return {"ic_ion": 0.0, "ic_atom": ic / 100.0, "pair_ion": 0.0, "pair_atom": 0.0,
                    "rate_ratio": 1.0 - ic / 100.0, "label": "bare: no conversion", "notes": []}
    return None


def _t_fmt(sec):
    """Half-life in a readable unit."""
    for unit, f in (("y", 365.2422 * 86400), ("d", 86400), ("h", 3600), ("min", 60), ("s", 1),
                    ("ms", 1e-3), ("µs", 1e-6), ("ns", 1e-9), ("ps", 1e-12)):
        if sec >= f:
            return f"{sec / f:.3g} {unit}"
    return f"{sec:.3g} s"


def _split(mode, split, e, by_mode, r, shell, itc=None):
    """(share of the mode taken by this channel, as 0..1 or None; text)."""
    if split is None:
        return 1.0, ""
    if split in ("gamma", "ic", "pair", "ic2") and (itc or {}).get("cascade"):
        c = itc["cascade"]
        ion, atom = c["ion"], c["atom"]
        key = {"gamma": "gamma", "pair": "pair", "ic": "ic1", "ic2": "ic2"}[split]
        s_ = ion[key]
        if e == 0 and split in ("ic", "ic2"):
            return 0.0, ""
        parts = [f"{_pct(100 * s_)} of IT in this ion"]
        if split in ("ic", "ic2") and ion["cascade_ic"] > 0:
            # the part of this channel that converted below the isomer
            parts.append("γ cascade included")
        if e == 0 and split == "gamma":
            parts.append("bare: no conversion")
        if split == "gamma":
            parts.append(f"neutral atom: {_pct(100 * atom['gamma'])} without any conversion")
        elif split == "pair":
            parts.append(f"neutral atom: {_pct(100 * atom['pair'])}")
        elif split == "ic":
            parts.append(f"neutral atom: {_pct(100 * (atom['ic1'] + atom['ic2']))} "
                         "with a conversion somewhere in the cascade")
        return s_, "; ".join(parts)
    if split in ("gamma", "ic", "pair"):
        pa = (itc or {}).get("pair_atom") or 0.0
        pi = (itc or {}).get("pair_ion") or 0.0
        ic_atom = itc.get("ic_atom") if itc else None
        if ic_atom is None:
            ic_atom = _f((r or {}).get("ic_pct"))
            ic_atom = ic_atom / 100.0 if ic_atom is not None else None

        def atom_share():
            if split == "pair":
                return pa
            if ic_atom is None:
                return None
            return ic_atom if split == "ic" else 1.0 - ic_atom - pa
        a = atom_share()
        atom_txt = f"neutral atom: {_pct(100 * a)}" if a is not None else ""
        ic_ion = itc.get("ic_ion") if itc else None
        if e == 0 and ic_ion is None and split != "pair":
            ic_ion = 0.0
        if ic_ion is not None:
            s_ = {"ic": ic_ion, "pair": pi, "gamma": 1.0 - ic_ion - pi}[split]
            if e == 0 and split == "ic":
                return 0.0, ""
            txt = f"{_pct(100 * s_)} of IT in this ion" + ("; bare: no conversion"
                                                          if e == 0 and split == "gamma" else "")
            return s_, txt + (f"; {atom_txt}" if atom_txt else "")
        if split == "pair":
            return None, "ion value unknown"
        if ic_atom is None:
            return None, "γ / IC split unknown"
        return None, f"ion value unknown (no BrIcc subshell data); {atom_txt}"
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
        # same as nubase_reader.df_nubase: NUBASE (+) NIST in quadrature
        m_unc = np.hypot(r.get("atomic_mass_unc_u", np.nan), s_unc / 1000.0 / AMU_KEV)
        r["m/q_unc"] = m_unc / p["q"]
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


# ===========================================================================
# Known half-lives of one ion (atom and ion values), e.g. for fitting a
# daughter's growth with its own decay included
# ===========================================================================

def known_halflives(ion):
    """{"atom": {...}, "ion": {...}} for an ion name such as "207Tl80+".

    Each entry has value_s (rest frame, s, or None), lo_s / hi_s (68 % range,
    None when no uncertainty is given), text, usable (True when it is a value
    that can be put in a fit, not a limit) and note (why not / caveats).
    "atom" is NUBASE2020 for the neutral atom; "ion" is the charge-state value
    of the decay tables (internal conversion scaled to the ion's electrons)."""
    out = {"atom": {"value_s": None, "lo_s": None, "hi_s": None, "text": "",
                    "usable": False, "note": ""},
           "ion": {"value_s": None, "lo_s": None, "hi_s": None, "text": "",
                   "usable": False, "note": ""}}
    p = parse_ion(ion)
    if not p:
        out["atom"]["note"] = out["ion"]["note"] = f"'{ion}' is not an ion name like 207Tl80+"
        return out
    a = out["atom"]
    hl = half_life(ion)
    if hl is None:
        a["note"] = "not in NUBASE2020"
    elif hl["status"] == "stable":
        a.update(text="stable", note="stable", usable=True, value_s=float("inf"))
    elif hl["status"] != "value" or hl["value_s"] is None:
        a.update(text=hl["text"], note=f"NUBASE2020: {hl['status']}")
    else:
        v, e = hl["value_s"], hl.get("err_s")
        a.update(value_s=v, text=hl["text"],
                 lo_s=(v - e) if e else None, hi_s=(v + e) if e else None)
        if hl["relation"] in "<>":
            a["note"] = f"NUBASE2020 gives only a limit ({hl['text']})"
        else:
            a["usable"] = True
            notes = []
            if hl["relation"] == "~":
                notes.append("approximate")
            if hl.get("systematics"):
                notes.append("estimate from systematics (#)")
            if not e:
                notes.append("no uncertainty given")
            a["note"] = "; ".join(notes)
    i = out["ion"]
    try:
        t = decay_table(ion)
    except Exception as exc:          # noqa: BLE001
        i["note"] = str(exc)
        return out
    u = t.get("t_half_ion_unc")
    if u:
        i.update(value_s=u["value"], lo_s=u["lo"], hi_s=u["hi"], text=u["text"], usable=True,
                 note=f"internal conversion scaled to {t['electrons']} electron"
                      f"{'s' if t['electrons'] != 1 else ''}")
    else:
        i["note"] = t.get("t_half_ion_reason") or "the ion's half-life could not be worked out"
    return out
