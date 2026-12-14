"""
build_icc_data.py: subshell internal-conversion coefficients of every
isomeric transition, from BrIcc, into core/icc_subshells.csv.

Run by core/build_decay_data.py (which finds the transitions leaving each
NUBASE isomer in the ENSDF adopted levels).  BrIcc is only needed here, when
the data are built: the suite reads the CSV.

BrIcc (Kibedi et al., NIM A 589 (2008) 202), slave version "briccs":
    briccs -Z 82 -g 1063.656 -L M4+E5 -d +0.020 -a
prints XML with one <PureCC> / <MixedCC Shell="K"> ... element per subshell
(K, L1-L3, M1-M5, N1-N7, O1-..., P1-...) and totals; data table BrIccFO
(frozen orbital, the default and recommended one).  The program needs the
environment variable BrIccHome = the folder holding BrIccFOV22.icc / .idx.
The values are for the NEUTRAL atom; core/decay_modes.py scales them to the
ion's electrons.
"""

import csv
import os
import re
import subprocess
import time
import xml.etree.ElementTree as ET

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT_FILE = os.path.join(_HERE, "icc_subshells.csv")
NUBASE_FILE = os.path.join(_HERE, "nubase_4.mas20")
DEFAULT_BRICC = os.path.join(os.path.expanduser("~"), "Applications", "BrIcc")

COLUMNS = ["parent", "parent_ex_keV", "transition_keV", "multipolarity", "mixing_ratio",
           "gamma_ri", "gamma_ti", "cc_ensdf", "alpha_total", "shells", "source", "notes"]
# subshells in BrIcc's names; core/decay_modes.py fills them in this order
SUBSHELLS = ["K", "L1", "L2", "L3", "M1", "M2", "M3", "M4", "M5",
             "N1", "N2", "N3", "N4", "N5", "N6", "N7",
             "O1", "O2", "O3", "O4", "O5", "O6", "O7", "P1", "P2", "P3", "Q1"]

HEADER = """\
# Asphodel: subshell internal-conversion coefficients of the transitions that
# leave each isomer (read by core/decay_modes.py to scale conversion to an ion's
# electrons).  Built by core/build_decay_data.py from ENSDF (transitions,
# multipolarity, mixing ratio, gamma intensities) and BrIcc (coefficients, data
# table BrIccFO, NEUTRAL atom).  Rows with source "manual" are kept by rebuilds
# (a manual row for a parent replaces all its other rows).
#   gamma_ri, gamma_ti  ENSDF relative gamma / total intensity of the transition
#   cc_ensdf            ENSDF total conversion coefficient
#   alpha_total         BrIcc total conversion coefficient
#   shells              BrIcc coefficient per subshell, "K=0.0942;L1=0.01834;..."
#                       (empty: BrIcc could not be used, see notes)
"""


def _num(s):
    m = re.search(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", str(s or ""))
    return float(m.group(0)) if m else None


def _value(text):
    """First number of a BrIcc value; Fortran writes e.g. '9.E-5' (no digit
    after the point), which the generic number pattern would read as 9."""
    tok = str(text or "").split()
    if not tok:
        return None
    try:
        return float(tok[0])
    except ValueError:
        return _num(tok[0])


def find_briccs(folder):
    """Path of briccs in `folder` if it and the BrIccFO data files are there."""
    folder = os.path.expanduser(folder or "")
    exe = os.path.join(folder, "briccs")
    if not (os.path.isfile(exe) and os.access(exe, os.X_OK)):
        return None
    if not all(os.path.exists(os.path.join(folder, f)) for f in ("BrIccFOV22.icc", "BrIccFOV22.idx")):
        return None
    return exe


def _z_of_symbol():
    out = {}
    with open(NUBASE_FILE, encoding="latin-1") as fh:
        for line in fh:
            if line.startswith("#") or len(line) < 20:
                continue
            m = re.match(r"\s*\d+([A-Za-z]+)", line[11:16])
            if m:
                try:
                    out.setdefault(m.group(1), int(line[4:8]) // 10)
                except ValueError:
                    pass
    return out


def clean_multipolarity(m):
    """ENSDF multipolarity -> (BrIcc -L text or None, note).
    '[E2]' (assumed) / '(M1)' (tentative) are used with a note; 'D', 'Q'
    (type unknown) cannot be used; an E0 component is left out (no gamma);
    at most two components."""
    t = (m or "").strip().upper()
    if not t:
        return None, "multipolarity not given in ENSDF"
    note = []
    if "[" in t:
        note.append(f"multipolarity {m} assumed in ENSDF")
    elif "(" in t:
        note.append(f"multipolarity {m} tentative in ENSDF")
    t = re.sub(r"[\[\]()]", "", t).replace(",", "+").replace(" ", "")
    parts = [p for p in t.split("+") if p]
    if any(not re.fullmatch(r"[EM][0-5]", p) for p in parts):
        return None, f"multipolarity {m}: type not known (D / Q), BrIcc not used"
    if "E0" in parts:
        parts = [p for p in parts if p != "E0"]
        note.append("E0 component left out")
        if not parts:
            return None, "pure E0: no gamma, conversion (or pairs) only"
    if len(parts) > 2:
        note.append(f"only {parts[0]}+{parts[1]} used of {m}")
        parts = parts[:2]
    return "+".join(parts), "; ".join(note)


def run_briccs(exe, z, e_kev, mult, mixing=None, timeout=30):
    """Call briccs; returns ({shell: alpha}, total alpha or None, [messages])."""
    cmd = [exe, "-Z", str(int(z)), "-g", f"{e_kev:g}", "-L", mult, "-a"]
    if mixing is not None and "+" in mult:
        cmd += ["-d", f"{mixing:+g}"]
    env = dict(os.environ, BrIccHome=os.path.dirname(exe))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    return parse_xml(r.stdout)


def parse_xml(text):
    shells, total, msgs = {}, None, []
    try:
        # briccs pads empty fields with NUL characters (not allowed in XML)
        root = ET.fromstring(text.replace("\x00", " ").strip())
    except ET.ParseError as exc:
        return {}, None, [f"BrIcc output not readable: {exc}"]
    for el in root.iter():
        if el.tag in ("ERROR", "WARNING"):
            msg = " ".join((el.text or "").split())
            # outer-shell tables end at some energies: those shells are left
            # out of BrIcc's own sums too, so no need to report it
            if msg and "could not be calculated for EG above" not in msg:
                msgs.append(f"BrIcc {el.tag.lower()}: {msg}")
        if el.tag not in ("PureCC", "MixedCC"):
            continue
        shell = el.get("Shell", "")
        val = _value(el.text)
        if val is None:
            continue
        if shell == "Tot":
            total = val
        elif shell in SUBSHELLS:
            shells[shell] = val
    return shells, total, msgs


def build(transitions, exe, origin, out=OUT_FILE, log=print):
    """BrIcc for every transition (from build_decay_data.build_rows(it_out=...))
    and write the CSV, keeping manual rows."""
    zmap = _z_of_symbol()
    rows, cache, n_ok = [], {}, 0
    t0 = time.time()
    for k, g in enumerate(transitions):
        z = zmap.get(g["sym"])
        mult, note = clean_multipolarity(g.get("M"))
        mixing = _num(g.get("MR")) if g.get("MR") else None
        notes = [note] if note else []
        shells, total = {}, None
        if g.get("E") is None or z is None:
            notes.append("transition energy unknown")
        elif mult:
            key = (z, round(g["E"], 3), mult, mixing)
            if key not in cache:
                try:
                    cache[key] = run_briccs(exe, z, g["E"], mult, mixing)
                except Exception as exc:
                    cache[key] = ({}, None, [f"BrIcc failed: {exc}"])
            shells, total, msgs = cache[key]
            notes += msgs
            if "+" in mult and mixing is None:
                notes.append("mixing ratio not in ENSDF: BrIcc's assumed value used")
            if shells:
                n_ok += 1
        rows.append({
            "parent": g["parent"], "parent_ex_keV": f"{g['parent_ex_keV']:g}",
            "transition_keV": g.get("Etext") or (f"{g['E']:g}" if g.get("E") is not None else ""),
            "multipolarity": g.get("M") or "", "mixing_ratio": g.get("MR") or "",
            "gamma_ri": _fmt(g.get("RI")), "gamma_ti": _fmt(g.get("TI")),
            "cc_ensdf": _fmt(g.get("CC")), "alpha_total": _fmt(total),
            "shells": ";".join(f"{s}={shells[s]:.4g}" for s in SUBSHELLS if s in shells),
            "source": g["source"] + (" + BrIcc (BrIccFO)" if shells else ""),
            "notes": "; ".join(dict.fromkeys(n for n in notes if n)),
        })
        if time.time() - t0 > 5 and k % 200 == 0:
            log(f"  BrIcc: {k}/{len(transitions)} transitions")
    rows = _merge_manual(rows, read_csv(out))
    _write(rows, out, origin)
    log(f"BrIcc: {n_ok} of {len(rows)} isomeric transitions with subshell coefficients "
        f"-> {out}")
    return rows


def _fmt(x):
    return "" if x is None else f"{x:.5g}"


def read_csv(path=OUT_FILE):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(l for l in fh if not l.startswith("#")))


def _merge_manual(new, old):
    manual = [r for r in old if (r.get("source") or "").strip().lower() == "manual"]
    keys = {r["parent"] for r in manual}
    return manual + [r for r in new if r["parent"] not in keys]


def _write(rows, path, origin):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write(HEADER)
        fh.write(f"# built {time.strftime('%Y-%m-%d')} from {origin} and BrIcc\n")
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})
    os.replace(tmp, path)
