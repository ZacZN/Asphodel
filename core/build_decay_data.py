#!/usr/bin/env python3
"""
build_decay_data.py: pre-fill core/decay_data.csv from ENSDF, for the whole chart.

    .venv/bin/python -m core.build_decay_data              # download the latest ENSDF, rebuild
    .venv/bin/python -m core.build_decay_data --zip FILE   # use an ENSDF zip you downloaded
    .venv/bin/python -m core.build_decay_data --dir DIR    # ... or a folder of ensdf.NNN files
    .venv/bin/python -m core.build_decay_data --check 186Hf m207Tl   # print what was found

NUBASE2020 (nubase_4.mas20) gives the decay modes and their branching ratios.
What it does not give, and this file adds (core/decay_modes.py reads it):

  * which state of the daughter each branch ends in (ground state or one of
    the daughter's NUBASE isomers): the levels fed in the ENSDF decay data set
    (B, E, A records) are followed down their gamma cascades until a ground
    state or a NUBASE isomer is reached;
  * for EC / beta+ decays, the EC and beta+ shares (IE and IB of the E records);
  * for isomeric transitions, the internal-conversion share of the
    transition(s) leaving the isomer (total conversion coefficients CC of the
    G records in the adopted levels; these are NEUTRAL-ATOM values).

Also written: core/nuclear_moments.csv (magnetic moments of NUBASE states,
MOMM1 of the adopted levels) and, with BrIcc, core/icc_subshells.csv (with the
spins of the levels each transition connects, for core/hyperfine.py).

One CSV row per (parent state, decay mode, daughter state).  Rows whose
"source" column is "manual" are yours: they are never changed by a rebuild,
and a manual row for a (parent, mode) replaces every ENSDF row of that
(parent, mode).

ENSDF column layout: ENSDF manual (J.K. Tuli, BNL-NCS-51655-01/02-Rev).
"""

import argparse
import csv
import io
import json
import math
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict

try:
    from . import build_icc_data as icc
except ImportError:                       # run as a script
    import build_icc_data as icc

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT_FILE = os.path.join(_HERE, "decay_data.csv")
NUBASE_FILE = os.path.join(_HERE, "nubase_4.mas20")
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "asphodel", "ensdf")

# NNDC ENSDF archive: the page lists the distribution zips (ensdf_YYMMDD*.zip)
INDEX_URLS = ["https://www.nndc.bnl.gov/ensdfarchivals/"]
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) Asphodel-decay-data/1.0"

COLUMNS = ["parent", "parent_ex_keV", "mode", "daughter", "daughter_ex_keV", "feed_pct",
           "ec_pct", "bplus_pct", "ic_pct", "source", "notes"]
MODES = ("IT", "B-", "B+", "A")          # B+ = EC + beta+ (ENSDF "EC DECAY")


# ===========================================================================
# NUBASE states (to name the parent and daughter states)
# ===========================================================================

def _num(s):
    m = re.search(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", str(s or ""))
    return float(m.group(0)) if m else None


def nubase_states():
    """{(A, Sym): [(flag, E_x keV, E_x unc keV)]}, flag '' for the ground
    state; isobaric analog states (i, j) left out."""
    out = defaultdict(list)
    with open(NUBASE_FILE, encoding="latin-1") as fh:
        for line in fh:
            if line.startswith("#") or len(line) < 80:
                continue
            m = re.match(r"\s*(\d+)([A-Za-z]+)", line[11:16])
            if not m:
                continue
            flag = line[16:17].strip()
            if flag in ("i", "j"):
                continue
            ex = _num(line[42:54].replace("#", "")) if flag else 0.0
            unc = _num(line[54:65].replace("#", "")) if flag else 0.0
            out[(int(m.group(1)), m.group(2))].append((flag, ex, unc or 0.0))
    return out


def match_state(states, energy, offset=""):
    """NUBASE flag of the state at `energy` keV ('' = ground state), or None.
    Isomers: within max(2 keV, 2 sigma, 0.3 %).  A level with an unknown
    offset (+X) only matches an isomer whose NUBASE energy is unknown too."""
    if energy is None:
        return None
    if not offset and abs(energy) < 0.5:
        return ""
    best, best_d = None, None
    for flag, ex, unc in states:
        if not flag:
            continue
        if ex is None:
            if offset and best is None:
                best = flag
            continue
        if offset:
            continue
        tol = max(2.0, 2.0 * unc, 0.003 * ex)
        d = abs(ex - energy)
        if d <= tol and (best_d is None or d < best_d):
            best, best_d = flag, d
    return best


# ===========================================================================
# ENSDF reading
# ===========================================================================

def _f(line, a, b):
    """Columns a..b (1-indexed, inclusive) of an 80-column record, stripped."""
    return line[a - 1:b].strip()


def _energy(text):
    """'1234.5' -> (1234.5, ''); '1234.5+X' / 'X+12' -> (1234.5, 'X'); 'X' -> (0, 'X')."""
    t = text.replace(" ", "").upper()
    if not t:
        return None, ""
    m = re.fullmatch(r"(\d*\.?\d+(?:E[-+]?\d+)?)", t)
    if m:
        return float(m.group(1)), ""
    m = re.fullmatch(r"(\d*\.?\d+)\+([A-Z]+)|([A-Z]+)\+(\d*\.?\d+)", t)
    if m:
        return float(m.group(1) or m.group(4)), (m.group(2) or m.group(3))
    m = re.fullmatch(r"([A-Z]+)", t)
    if m:
        return 0.0, m.group(1)
    return _num(t), ""


def _sym(el):
    """ENSDF element ('HF', 'U') -> NUBASE style ('Hf', 'U')."""
    el = el.strip()
    return el[:1].upper() + el[1:].lower()


def _nucid(text):
    m = re.fullmatch(r"\s*(\d+)\s*([A-Za-z]+)\s*", text)
    return (int(m.group(1)), _sym(m.group(2))) if m else None


def iter_ensdf_text(sources):
    """Yield the text of every ENSDF data file in a zip or folder."""
    for src in sources:
        if os.path.isdir(src):
            for root, _, files in os.walk(src):
                for n in sorted(files):
                    if _looks_ensdf(n):
                        with open(os.path.join(root, n), encoding="latin-1") as fh:
                            yield n, fh.read()
        elif zipfile.is_zipfile(src):
            with zipfile.ZipFile(src) as zf:
                for n in sorted(zf.namelist()):
                    data = zf.read(n)
                    if n.lower().endswith(".zip"):              # zip inside the zip
                        with zipfile.ZipFile(io.BytesIO(data)) as inner:
                            for m in sorted(inner.namelist()):
                                if _looks_ensdf(m):
                                    yield m, inner.read(m).decode("latin-1")
                    elif _looks_ensdf(n):
                        yield n, data.decode("latin-1")
        else:
            with open(src, encoding="latin-1") as fh:
                yield os.path.basename(src), fh.read()


def _looks_ensdf(name):
    base = os.path.basename(name).lower()
    if not base or base.endswith((".pdf", ".doc", ".docx", ".html", ".htm", ".md", ".py",
                                  ".csv", ".json", ".zip", ".gz", ".xlsx")):
        return False
    return "ensdf" in base or re.fullmatch(r".*\.\d{3}", base) is not None or base.endswith(".ens")


def iter_datasets(text):
    """Split an ENSDF file into data sets (blank END records between them)."""
    block = []
    for line in text.splitlines():
        if line.strip():
            block.append(line.rstrip("\r\n").ljust(80))
        elif block:
            yield block
            block = []
    if block:
        yield block


# "MOMM1=+1.876 5 (1985Ne06,2005St24)" on a level continuation record
_MOMM1_RE = re.compile(r"MOMM1\s*=\s*([-+]?\d*\.?\d+(?:E[-+]?\d+)?)(?:\s+(\d+|\+\d+-\d+))?"
                       r"\s*(\([^)]*\))?", re.I)


def parse_dataset(lines):
    """One data set -> dict: nucid (A, Sym), dsid, dsref, parent {nucid, E,
    offset}, levels [{E, offset, gammas [{E, RI, CC, TI}], feed {IB, IE, TI, IA}}]."""
    head = lines[0]
    ds = {"nucid": _nucid(head[0:5]), "dsid": _f(head, 10, 39), "dsref": _f(head, 40, 65),
          "parent": None, "levels": []}
    cur = None
    for ln in lines[1:]:
        cont, c7, rt = ln[5], ln[6], ln[7]
        if c7 in "CDTcdt":                   # comments
            continue
        if cont not in " 1":                 # continuation records
            if rt == " " and not ds["levels"] and cont.isdigit():
                ds["dsid"] += " " + _f(ln, 10, 39)
            elif rt == "L" and cur is not None and "MOMM1" in ln:
                m = _MOMM1_RE.search(ln[9:])
                if m and cur.get("MOMM1") is None:
                    cur["MOMM1"], cur["DMOMM1"] = m.group(1), (m.group(2) or "")
                    cur["MOMM1ref"] = (m.group(3) or "").strip()
            continue
        if c7 == "P" or c7 == "p":           # PN record
            continue
        if rt == "P" and ds["parent"] is None:
            e, off = _energy(_f(ln, 10, 19))
            ds["parent"] = {"nucid": _nucid(ln[0:5]), "E": e, "offset": off,
                            "T": _f(ln, 40, 49)}
        elif rt == "L":
            e, off = _energy(_f(ln, 10, 19))
            cur = {"E": e, "offset": off, "T": _f(ln, 40, 49), "J": _f(ln, 22, 39),
                   "gammas": [], "feed": None}
            ds["levels"].append(cur)
        elif rt == "G" and cur is not None:
            e, _ = _energy(_f(ln, 10, 19))
            cur["gammas"].append({"E": e, "RI": _num(_f(ln, 22, 29)), "CC": _num(_f(ln, 56, 62)),
                                  "TI": _num(_f(ln, 65, 74)), "M": _f(ln, 32, 41),
                                  "MR": _f(ln, 42, 49), "Etext": _f(ln, 10, 19),
                                  # uncertainties, ENSDF style (last digits of the value)
                                  "DE": _f(ln, 20, 21), "RItext": _f(ln, 22, 29),
                                  "DRI": _f(ln, 30, 31), "DMR": _f(ln, 50, 55),
                                  "CCtext": _f(ln, 56, 62), "DCC": _f(ln, 63, 64)})
        elif rt in "BEA" and cur is not None and ln[8] == " ":
            fd = cur["feed"] or {"IB": None, "IE": None, "TI": None, "IA": None}
            if rt == "B":
                fd["IB"] = _add(fd["IB"], _num(_f(ln, 22, 29)))
            elif rt == "E":
                fd["IB"] = _add(fd["IB"], _num(_f(ln, 22, 29)))
                fd["IE"] = _add(fd["IE"], _num(_f(ln, 32, 39)))
                fd["TI"] = _add(fd["TI"], _num(_f(ln, 65, 74)))
            else:
                fd["IA"] = _add(fd["IA"], _num(_f(ln, 22, 29)))
            cur["feed"] = fd
    return ds


def _add(a, b):
    if b is None:
        return a
    return b if a is None else a + b


def decay_kind(dsid):
    """'186HF B- DECAY (2.6 M)' -> 'B-'; EC / B+ decay -> 'B+'; 'A', 'IT';
    'ADOPTED' for adopted levels; else None (B-N, ECP, reactions ...)."""
    d = dsid.upper()
    if d.startswith("ADOPTED LEVELS"):
        return "ADOPTED"
    m = re.search(r"(?:^|\s)(B-|EC|B\+|EC\+B\+|A|IT)\s+DECAY\b", d)
    if not m:
        return None
    return {"EC": "B+", "B+": "B+", "EC+B+": "B+"}.get(m.group(1), m.group(1))


# ===========================================================================
# Following the cascades
# ===========================================================================

class Scheme:
    """Levels of one nuclide in one data set, to follow gamma cascades down."""

    def __init__(self, levels, states):
        self.levels = levels
        self.states = states                 # NUBASE states of this nuclide
        self.memo = {}

    def find(self, energy, offset, tol):
        best, bd = None, None
        for i, lv in enumerate(self.levels):
            if lv["E"] is None or lv["offset"] != offset:
                continue
            d = abs(lv["E"] - energy)
            if d <= tol and (bd is None or d < bd):
                best, bd = i, d
        return best

    def final(self, i, start=None, depth=0):
        """{state flag ('' = g.s., '?' = unclear): probability} reached from
        level i by its gamma cascade (start: the level we came from, so an
        isomer we start on is not itself a final state)."""
        if (i, start) in self.memo:
            return self.memo[(i, start)]
        lv = self.levels[i]
        flag = match_state(self.states, lv["E"], lv["offset"])
        if flag is not None and i != start:
            return {flag: 1.0}
        if depth > 60:
            return {"?": 1.0}
        out = defaultdict(float)
        ws = []
        for g in lv["gammas"]:
            if g["TI"] is not None:
                w = g["TI"]
            elif g["RI"] is not None:
                w = g["RI"] * (1.0 + (g["CC"] or 0.0))
            else:
                w = None
            ws.append(w)
        if not lv["gammas"]:
            res = {"?": 1.0}
        else:
            known = [w for w in ws if w is not None and w > 0]
            if not known:
                ws = [1.0] * len(ws)
            else:
                ws = [w if (w is not None and w > 0) else 0.0 for w in ws]
            tot = sum(ws) or 1.0
            for g, w in zip(lv["gammas"], ws):
                if w <= 0 or g["E"] is None or lv["E"] is None:
                    continue
                end_e = lv["E"] - g["E"]
                tol = max(1.5, 0.002 * max(lv["E"], 1.0))
                j = self.find(end_e, lv["offset"], tol)
                if j is None and lv["offset"]:
                    j = self.find(end_e, "", tol)
                if j is None or j == i:
                    out["?"] += w / tot
                    continue
                for k, p in self.final(j, start, depth + 1).items():
                    out[k] += p * w / tot
            res = dict(out) or {"?": 1.0}
        self.memo[(i, start)] = res
        return res


def cascade_transitions(scheme, start):
    """Every transition from level `start` (an isomer) down to the states the
    cascade ends in (ground state or another NUBASE isomer): [(level index,
    gamma, end level index or None, "isomer" | "cascade")], each transition
    once.  "isomer": leaves the isomer; "cascade": below it.  Used to follow
    an ion's charge through the cascade (each conversion removes an electron)."""
    out, seen, todo = [], set(), [start]
    while todo:
        i = todo.pop(0)
        if i in seen:
            continue
        seen.add(i)
        lv = scheme.levels[i]
        if i != start and match_state(scheme.states, lv["E"], lv["offset"]) is not None:
            continue                                   # ends here (g.s. or isomer)
        for g in lv["gammas"]:
            end = None
            if g["E"] is not None and lv["E"] is not None:
                end_e = lv["E"] - g["E"]
                tol = max(1.5, 0.002 * max(lv["E"], 1.0))
                end = scheme.find(end_e, lv["offset"], tol)
                if end is None and lv["offset"]:
                    end = scheme.find(end_e, "", tol)
                if end == i:
                    end = None
            out.append((i, g, end, "isomer" if i == start else "cascade"))
            if end is not None and end not in seen:
                todo.append(end)
    return out


def ic_share(level):
    """Internal-conversion share of the transitions leaving `level` (neutral
    atom, from CC), or None when no CC is known."""
    num = den = 0.0
    have = False
    for g in level["gammas"]:
        cc = g["CC"]
        if g["TI"] is not None and cc is not None:
            num += g["TI"] * cc / (1.0 + cc)
            den += g["TI"]
            have = True
        elif g["RI"] is not None:
            num += g["RI"] * (cc or 0.0)
            den += g["RI"] * (1.0 + (cc or 0.0))
            have = have or cc is not None
    if not have or den <= 0:
        return None
    return num / den


# ===========================================================================
# Building the rows
# ===========================================================================

def _name(flag, nuc):
    return f"{flag}{nuc[0]}{nuc[1]}"


def _fmt(x, nd=4):
    if x is None:
        return ""
    return f"{x:.{nd}g}"


def _ex(states, flag):
    for f, ex, _ in states:
        if f == flag:
            return 0.0 if not f else ex
    return None


def build_rows(sources, log=print, it_out=None, moments_out=None):
    """Rows of decay_data.csv.  it_out: if a list, filled with the transitions
    leaving each isomer (for the BrIcc step: core/icc_subshells.csv).
    moments_out: if a list, filled with the magnetic moments (MOMM1) ENSDF's
    adopted levels give for NUBASE states (core/nuclear_moments.csv)."""
    nub = nubase_states()
    adopted = {}                             # nucid -> levels
    decays = []                              # (kind, ds)
    n_files = n_sets = 0
    for fname, text in iter_ensdf_text(sources):
        n_files += 1
        for block in iter_datasets(text):
            head = block[0]
            if head[5:9].strip():            # not an identification record
                continue
            kind = decay_kind(_f(head, 10, 39))
            if kind is None:
                continue
            n_sets += 1
            ds = parse_dataset(block)
            if ds["nucid"] is None:
                continue
            if kind == "ADOPTED":
                adopted.setdefault(ds["nucid"], ds["levels"])
            else:
                decays.append((kind, ds))
    log(f"read {n_files} ENSDF files: {len(adopted)} adopted level schemes, "
        f"{len(decays)} decay data sets")
    if not n_files or not (adopted or decays):
        raise RuntimeError("no ENSDF data found in the source(s) given")

    rows, seen = [], {}
    # --- beta-, EC/beta+, alpha decay data sets -------------------------------
    for kind, ds in decays:
        if kind == "IT":
            continue
        par = ds["parent"]
        if not par or not par["nucid"]:
            continue
        pstates = nub.get(par["nucid"], [])
        pflag = match_state(pstates, par["E"], par["offset"])
        if pflag is None:
            continue
        dnuc = ds["nucid"]
        scheme = Scheme(ds["levels"], nub.get(dnuc, []))
        acc = defaultdict(lambda: {"w": 0.0, "ec": 0.0, "bp": 0.0, "split_w": 0.0})
        n_fed = 0
        for i, lv in enumerate(ds["levels"]):
            fd = lv["feed"]
            if not fd:
                continue
            if kind == "A":
                w = fd["IA"]
                ec = bp = None
            elif kind == "B-":
                w = fd["IB"]
                ec = bp = None
            else:
                ec, bp = fd["IE"], fd["IB"]
                w = fd["TI"] if fd["TI"] is not None else _add(ec, bp)
            if not w or w <= 0:
                continue
            n_fed += 1
            fin = scheme.final(i)
            if not any(k != "?" for k in fin) and lv["gammas"] == [] and adopted.get(dnuc):
                # level has no gammas in the decay data set: use the adopted scheme
                ad = Scheme(adopted[dnuc], nub.get(dnuc, []))
                j = ad.find(lv["E"] or 0.0, lv["offset"], max(1.5, 0.002 * (lv["E"] or 1)))
                if j is not None:
                    fin = ad.final(j)
            for flag, p in fin.items():
                a = acc[flag]
                a["w"] += w * p
                if kind == "B+" and (ec is not None or bp is not None):
                    a["ec"] += (ec or 0.0) * p
                    a["bp"] += (bp or 0.0) * p
                    a["split_w"] += ((ec or 0.0) + (bp or 0.0)) * p
        if not n_fed:
            continue
        key = (_name(pflag, par["nucid"]), kind)
        if key in seen and seen[key] >= n_fed:
            continue                          # keep the data set with most fed levels
        if key in seen:
            rows = [r for r in rows if (r["parent"], r["mode"]) != key]
        seen[key] = n_fed
        rows.extend(_rows_for(key, par["nucid"], pflag, pstates, dnuc, nub, acc, ds, kind))

    # --- isomeric transitions: adopted levels of the parent nuclide ------------
    it_sets = defaultdict(list)
    for kind, ds in decays:
        if kind == "IT" and ds["nucid"]:
            it_sets[ds["nucid"]].append(ds)
    for nuc, states in nub.items():
        for flag, ex, _ in states:
            if not flag or ex is None:
                continue
            cands = ([adopted[nuc]] if nuc in adopted else []) + \
                    [d["levels"] for d in it_sets.get(nuc, [])]
            for levels in cands:
                scheme = Scheme(levels, states)
                j = scheme.find(ex, "", max(2.0, 0.003 * ex))
                if j is None or not levels[j]["gammas"]:
                    continue
                fin = scheme.final(j, start=j)
                fin.pop(flag, None)
                if not fin:
                    continue
                ic = ic_share(levels[j])
                acc = {k: {"w": p, "ec": 0.0, "bp": 0.0, "split_w": 0.0} for k, p in fin.items()}
                src = {"dsid": "ADOPTED LEVELS" if levels is adopted.get(nuc) else "IT DECAY",
                       "dsref": ""}
                rows.extend(_rows_for((_name(flag, nuc), "IT"), nuc, flag, states, nuc, nub, acc,
                                      src, "IT", ic=ic))
                if it_out is not None:
                    srcname = f"ENSDF {src['dsid']} {nuc[0]}{nuc[1].upper()}"
                    for i_lv, g, end, step in cascade_transitions(scheme, j):
                        it_out.append({"parent": _name(flag, nuc), "A": nuc[0], "sym": nuc[1],
                                       "parent_ex_keV": ex, **g,
                                       "from_keV": levels[i_lv]["E"],
                                       "to_keV": None if end is None else levels[end]["E"],
                                       "from_jpi": levels[i_lv].get("J", ""),
                                       "to_jpi": "" if end is None else levels[end].get("J", ""),
                                       "step": step, "source": srcname})
                break
    if moments_out is not None:
        moments_out.extend(moment_rows(adopted, nub))
    log(f"{len(rows)} rows")
    return rows


def moment_rows(adopted, nub):
    """Magnetic moments of NUBASE states (ground states and isomers) from the
    MOMM1 records of ENSDF's adopted levels."""
    out = []
    for nuc, states in nub.items():
        levels = adopted.get(nuc)
        if not levels:
            continue
        scheme = Scheme(levels, states)
        for flag, ex, _ in states:
            if ex is None:
                continue
            j = scheme.find(ex, "", 0.5 if not flag else max(2.0, 0.003 * ex))
            if j is None or levels[j].get("MOMM1") is None:
                continue
            lv = levels[j]
            u = icc.abs_unc(lv["MOMM1"], lv.get("DMOMM1"))
            out.append({"nuclide": _name(flag, nuc), "ex_keV": f"{ex:g}" if flag else "0",
                        "jpi": lv.get("J", ""), "mu_nm": lv["MOMM1"],
                        "mu_unc": icc.unc_text(u),
                        "source": "ENSDF ADOPTED LEVELS",
                        "notes": lv.get("MOMM1ref", "")})
    return out


MOMENTS_FILE = os.path.join(_HERE, "nuclear_moments.csv")
MOMENT_COLUMNS = ["nuclide", "ex_keV", "jpi", "mu_nm", "mu_unc", "source", "notes"]
MOMENTS_HEADER = """\
# Asphodel: magnetic dipole moments of ground states and isomers (read by
# core/decay_modes.py: the sign sets which hyperfine state an H-like ion relaxes
# to, see core/hyperfine.py).  Rows from ENSDF's adopted levels (MOMM1) are
# rewritten by core/build_decay_data.py; rows with source "manual" are yours,
# kept by every rebuild, and replace the ENSDF row of the same nuclide.
#   nuclide   NUBASE name: 207Tl (ground state), m207Tl (isomer)
#   mu_nm     magnetic moment in nuclear magnetons, with its sign
#   mu_unc    absolute 1-sigma uncertainty
# Example manual row:  m207Tl,1348.18,11/2-,+3.9,0.2,manual,"value and reference here"
"""


def write_moments(rows, path=MOMENTS_FILE, note=""):
    old = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            old = list(csv.DictReader(l for l in fh if not l.startswith("#")))
    manual = [r for r in old if (r.get("source") or "").strip().lower() == "manual"]
    keys = {r["nuclide"] for r in manual}
    rows = manual + [r for r in rows if r["nuclide"] not in keys]
    rows.sort(key=lambda r: _sort_key({"parent": r["nuclide"], "mode": ""}))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write(MOMENTS_HEADER)
        if note:
            fh.write(f"# {note}\n")
        w = csv.DictWriter(fh, fieldnames=MOMENT_COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in MOMENT_COLUMNS})
    os.replace(tmp, path)
    return len(rows), len(manual)


def _rows_for(key, pnuc, pflag, pstates, dnuc, nub, acc, ds, kind, ic=None):
    tot = sum(a["w"] for a in acc.values()) or 1.0
    unclear = acc.get("?", {}).get("w", 0.0) / tot
    merged = defaultdict(lambda: {"w": 0.0, "ec": 0.0, "bp": 0.0, "split_w": 0.0})
    for flag, a in acc.items():
        m = merged["" if flag == "?" else flag]
        for k in m:
            m[k] += a[k]
    dstates = nub.get(dnuc, [])
    out = []
    src = "ENSDF " + " ".join(x for x in (ds["dsid"], f"[{ds['dsref']}]" if ds.get("dsref") else "")
                              if x).strip()
    if kind == "IT":
        src += f" {pnuc[0]}{pnuc[1].upper()}"
    for flag, a in sorted(merged.items(), key=lambda kv: -kv[1]["w"]):
        note = []
        if flag == "" and unclear > 0.005:
            note.append(f"includes {100 * unclear:.3g} % whose final state is unclear "
                        f"(taken as the ground state)")
        ec_pct = bp_pct = ""
        if kind == "B+" and a["split_w"] > 0 and a["split_w"] >= 0.9 * a["w"]:
            ec_pct = _fmt(100 * a["ec"] / a["split_w"])
            bp_pct = _fmt(100 * a["bp"] / a["split_w"])
        elif kind == "B+":
            note.append("EC / beta+ split not given in ENSDF")
        out.append({
            "parent": key[0],
            "parent_ex_keV": _fmt(_ex(pstates, pflag), 8),
            "mode": kind,
            "daughter": _name(flag, dnuc),
            "daughter_ex_keV": _fmt(_ex(dstates, flag), 8),
            "feed_pct": _fmt(100 * a["w"] / tot),
            "ec_pct": ec_pct,
            "bplus_pct": bp_pct,
            "ic_pct": _fmt(100 * ic) if ic is not None else "",
            "source": src,
            "notes": "; ".join(note),
        })
    return out


# ===========================================================================
# Reading / writing the CSV
# ===========================================================================

HEADER = """\
# Asphodel decay data (read by core/decay_modes.py).  Pre-filled from ENSDF by
# core/build_decay_data.py; rows with source "manual" are hand-written and kept
# by every rebuild (a manual row for a parent + mode replaces all ENSDF rows of it).
# One row per (parent state, decay mode, daughter state):
#   parent / daughter   NUBASE names: 186Hf (ground state), m186Hf (isomer)
#   mode                IT, B- (beta-), B+ (EC + beta+), A (alpha)
#   feed_pct            % of this mode's decays that end in this daughter state
#   ec_pct, bplus_pct   EC and beta+ shares of this row (B+ only; neutral atom)
#   ic_pct              internal-conversion share of the isomeric transition
#                       (IT only; neutral atom: fewer electrons -> less conversion)
"""


def read_csv(path=OUT_FILE):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        lines = [l for l in fh if not l.startswith("#")]
    return list(csv.DictReader(lines))


def write_csv(rows, path=OUT_FILE, note=""):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write(HEADER)
        if note:
            fh.write(f"# {note}\n")
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})
    os.replace(tmp, path)


def merge_manual(new_rows, old_rows):
    manual = [r for r in old_rows if (r.get("source") or "").strip().lower() == "manual"]
    keys = {(r["parent"], r["mode"]) for r in manual}
    kept = [r for r in new_rows if (r["parent"], r["mode"]) not in keys]
    return manual + kept


def _sort_key(r):
    m = re.match(r"([a-z]?)(\d+)([A-Za-z]+)", r["parent"])
    return (int(m.group(2)), m.group(3), m.group(1), r["mode"], -float(r.get("feed_pct") or 0))


# ===========================================================================
# Download
# ===========================================================================

def _get(url, dest=None):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        if dest is None:
            return r.read().decode("utf-8", "replace")
        total = int(r.headers.get("Content-Length") or 0)
        done, t0 = 0, time.time()
        with open(dest + ".part", "wb") as fh:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if time.time() - t0 > 2:
                    t0 = time.time()
                    pct = f" ({100 * done / total:.0f} %)" if total else ""
                    print(f"  {done / 1e6:.0f} MB{pct}", flush=True)
        os.replace(dest + ".part", dest)
        return dest


def _zip_date(name):
    m = re.search(r"(\d{6,8})", os.path.basename(name))
    return m.group(1) if m else ""


def find_latest_zip():
    """URL of the newest ENSDF distribution zip on the NNDC archive.

    The archive page builds its download list in JavaScript (js/ui.js) from
    distributions/files.json: {"distributions": [{"year", "files": [...]}]},
    each file at distributions/dist<YY>/<file>.  Zips only (".upd" / ".all"
    are updates); newest year first, then the newest date in the file name."""
    errors = []
    for index in INDEX_URLS:
        try:
            data = json.loads(_get(urllib.parse.urljoin(index, "distributions/files.json")))
            cands = []
            for dist in data.get("distributions", []):
                year = str(dist.get("year", "")).strip()
                for f in dist.get("files", []):
                    name = f if isinstance(f, str) else str((f or {}).get("name", ""))
                    if name.lower().endswith(".zip") and not name.startswith("A"):
                        cands.append((year, _zip_date(name), name))
            if cands:
                year, _, name = max(cands)
                print("ENSDF zips listed for " + year + ": " +
                      ", ".join(c[2] for c in cands if c[0] == year))
                return urllib.parse.urljoin(index, f"distributions/dist{year[2:]}/{name}")
            errors.append(f"{index}distributions/files.json: no zip files listed")
        except Exception as exc:
            errors.append(f"{index}distributions/files.json: {exc}")
        try:                                     # fallback: plain links on the page
            page = _get(index)
            links = re.findall(r'href=["\']([^"\']*ensdf[^"\']*\.zip)["\']', page, re.I)
            if links:
                return urllib.parse.urljoin(index, max(links, key=_zip_date))
            errors.append(f"{index}: no ENSDF zip links on the page")
        except Exception as exc:
            errors.append(f"{index}: {exc}")
    raise RuntimeError("could not find the ENSDF download:\n  " + "\n  ".join(errors) +
                       "\nDownload the ENSDF zip yourself from " + INDEX_URLS[0] +
                       " and run again with --zip <file> (or give its address with --url).")


def download_latest(url=None):
    url = url or find_latest_zip()
    os.makedirs(CACHE_DIR, exist_ok=True)
    dest = os.path.join(CACHE_DIR, os.path.basename(urllib.parse.urlparse(url).path))
    if os.path.exists(dest) and zipfile.is_zipfile(dest):
        print(f"using the copy already downloaded: {dest}")
        return dest, url
    print(f"downloading {url}\n  -> {dest}")
    _get(url, dest)
    if not zipfile.is_zipfile(dest):
        raise RuntimeError(f"{dest} is not a zip file (download went wrong?)")
    return dest, url


# ===========================================================================

def check(names, path=OUT_FILE):
    rows = read_csv(path)
    for n in names:
        sel = [r for r in rows if r["parent"].lower() == n.lower()]
        print(f"\n{n}: {len(sel)} row(s)")
        for r in sel:
            print("  " + ", ".join(f"{k}={r[k]}" for k in COLUMNS[2:] if r.get(k)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--zip", help="ENSDF distribution zip already downloaded")
    ap.add_argument("--dir", help="folder with the ENSDF data files (ensdf.NNN)")
    ap.add_argument("--url", help="address of the ENSDF zip to download (default: the newest)")
    ap.add_argument("--out", default=OUT_FILE, help="CSV to write (default core/decay_data.csv)")
    ap.add_argument("--bricc", default=icc.DEFAULT_BRICC,
                    help="folder with BrIcc's briccs program and data files "
                         "(default ~/Applications/BrIcc); its subshell conversion "
                         "coefficients go to core/icc_subshells.csv")
    ap.add_argument("--no-bricc", action="store_true",
                    help="do not run BrIcc (keep core/icc_subshells.csv as it is)")
    ap.add_argument("--check", nargs="+", metavar="NUCLIDE",
                    help="print the rows of these parents (e.g. 186Hf m207Tl) and stop")
    a = ap.parse_args(argv)
    if a.check:
        check(a.check, a.out)
        return 0
    if a.zip or a.dir:
        sources, origin = [a.zip or a.dir], os.path.basename(a.zip or a.dir.rstrip("/"))
    else:
        path, url = download_latest(a.url)
        sources, origin = [path], os.path.basename(url)
    t0 = time.time()
    trans, moms = [], []
    rows = build_rows(sources, it_out=trans, moments_out=moms)
    rows = merge_manual(rows, read_csv(a.out))
    rows.sort(key=_sort_key)
    write_csv(rows, a.out, note=f"built {time.strftime('%Y-%m-%d')} from {origin}")
    print(f"wrote {len(rows)} rows to {a.out} ({time.time() - t0:.0f} s)")
    n_m, n_man = write_moments(moms, note=f"built {time.strftime('%Y-%m-%d')} from {origin}")
    print(f"wrote {n_m} magnetic moments ({n_man} manual) to {MOMENTS_FILE}")
    if a.no_bricc:
        return 0
    exe = icc.find_briccs(a.bricc)
    if exe is None:
        print(f"BrIcc not found in {a.bricc} (briccs + BrIccFOV22.icc/.idx): "
              f"core/icc_subshells.csv not rebuilt.  Give its folder with --bricc DIR.")
        return 0
    t1 = time.time()
    icc.build(trans, exe, origin)
    print(f"({time.time() - t1:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
