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

COLUMNS = ["parent", "parent_ex_keV", "step", "from_keV", "to_keV", "from_jpi", "to_jpi",
           "transition_keV", "transition_unc", "multipolarity",
           "mixing_ratio", "mixing_unc", "gamma_ri", "gamma_ri_unc", "gamma_ti", "cc_ensdf",
           "cc_ensdf_unc", "alpha_total", "alpha_total_unc", "shells", "shells_unc", "k_pure",
           "source", "notes"]
# subshells in BrIcc's names; core/decay_modes.py fills them in this order
SUBSHELLS = ["K", "L1", "L2", "L3", "M1", "M2", "M3", "M4", "M5",
             "N1", "N2", "N3", "N4", "N5", "N6", "N7",
             "O1", "O2", "O3", "O4", "O5", "O6", "O7", "P1", "P2", "P3", "Q1"]

HEADER = """\
# Asphodel: subshell internal-conversion coefficients of the transitions that
# leave each isomer and of the cascade below it, down to the ground state or
# another isomer (read by core/decay_modes.py to scale conversion to an ion's
# electrons and follow its charge through the cascade).  Built by core/build_decay_data.py from ENSDF (transitions,
# multipolarity, mixing ratio, gamma intensities) and BrIcc (coefficients, data
# table BrIccFO, NEUTRAL atom).  Rows with source "manual" are kept by rebuilds
# (a manual row for a parent replaces all its other rows).
#   step                "isomer" (leaves the isomer: sets the ion's half-life) or
#                       "cascade" (below it: only changes the daughter's charge)
#   from_keV, to_keV    level the transition leaves / ends on (ENSDF energies;
#                       to_keV empty when that level is not found)
#   from_jpi, to_jpi    spin and parity of those levels (ENSDF J field, as written)
#   gamma_ri, gamma_ti  ENSDF relative gamma / total intensity of the transition
#   cc_ensdf            ENSDF total conversion coefficient
#   alpha_total         BrIcc total conversion coefficient
#   shells              BrIcc coefficient per subshell, "K=0.0942;L1=0.01834;..."
#                       (empty: BrIcc could not be used, see notes)
#   k_pure              mixed transitions only: BrIcc K coefficient of each pure
#                       multipole, "M1=0.2131;E2=0.0546" (core/hyperfine.py)
#   *_unc               absolute 1-sigma uncertainties (ENSDF / BrIcc; BrIcc's include
#                       the transition-energy and mixing-ratio uncertainties);
#                       asymmetric ones as "+a-b"; shells_unc like shells
"""


def _num(s):
    m = re.search(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", str(s or ""))
    return float(m.group(0)) if m else None


def abs_unc(value_text, unc_text):
    """ENSDF / NDS-style uncertainty (in units of the value's last digits) to
    an absolute one: ('0.0942', '13') -> 0.0013; ('1.264E-6', '18') ->
    1.8e-8; ('9.E-5', '2') -> 2e-5.  Asymmetric '+5-3' -> (0.5, 0.3) as
    (plus, minus); symmetric -> a float; None if not a number (LT, AP, SY ...)."""
    v = str(value_text or "").strip().upper().replace(" ", "")
    u = str(unc_text or "").strip().upper().replace(" ", "")
    if not v or not u:
        return None
    m = re.fullmatch(r"[-+]?(\d*)(?:\.(\d*))?(?:E([-+]?\d+))?", v)
    if not m:
        return None
    dec = len(m.group(2) or "")
    scale = 10.0 ** (-dec) * (10.0 ** int(m.group(3)) if m.group(3) else 1.0)
    a = re.fullmatch(r"\+(\d+)-(\d+)", u)
    if a:
        return (int(a.group(1)) * scale, int(a.group(2)) * scale)
    if u.isdigit():
        return int(u) * scale
    return None


def unc_text(u):
    if u is None:
        return ""
    if isinstance(u, tuple):
        return f"+{u[0]:.3g}-{u[1]:.3g}"
    return f"{u:.3g}"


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


def run_briccs(exe, z, e_kev, mult, mixing=None, timeout=30, e_text=None, de=None,
               mr_text=None, dmr=None):
    """Call briccs; returns ({shell: alpha}, total, [messages], {shell: unc},
    total unc).  e_text / de and mr_text / dmr: ENSDF value and uncertainty
    texts (NDS style), passed on so BrIcc includes them in its uncertainties."""
    cmd = [exe, "-Z", str(int(z)), "-g", (e_text or f"{e_kev:g}").replace(" ", "")]
    if de and str(de).strip().isdigit():
        cmd += ["-e", str(de).strip()]
    cmd += ["-L", mult, "-a"]
    if mixing is not None and "+" in mult:
        mt = (mr_text or "").replace(" ", "")
        cmd += ["-d", mt if re.fullmatch(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", mt or "")
                else f"{mixing:+g}"]
        d = (dmr or "").replace(" ", "")
        if re.fullmatch(r"\d+|\+\d+-\d+", d):
            cmd += ["-u", d]
    env = dict(os.environ, BrIccHome=os.path.dirname(exe))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    return parse_xml(r.stdout)


def parse_xml(text):
    """-> ({shell: alpha}, total, [messages], {shell: abs unc}, total unc)."""
    shells, total, msgs, uncs, total_unc = {}, None, [], {}, None
    try:
        # briccs pads empty fields with NUL characters (not allowed in XML)
        root = ET.fromstring(text.replace("\x00", " ").strip())
    except ET.ParseError as exc:
        return {}, None, [f"BrIcc output not readable: {exc}"], {}, None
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
        tok = (el.text or "").split()
        u = abs_unc(tok[0] if tok else "", el.get("DCC", ""))
        if shell == "Tot":
            total, total_unc = val, u
        elif shell in SUBSHELLS:
            shells[shell] = val
            if u is not None:
                uncs[shell] = u
    return shells, total, msgs, uncs, total_unc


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
        shells, total, uncs, total_unc = {}, None, {}, None
        k_pure = {}
        if g.get("E") is None or z is None:
            notes.append("transition energy unknown")
        elif mult:
            key = (z, g.get("Etext"), g.get("DE"), mult, g.get("MR"), g.get("DMR"))
            if key not in cache:
                try:
                    cache[key] = run_briccs(exe, z, g["E"], mult, mixing, e_text=g.get("Etext"),
                                            de=g.get("DE"), mr_text=g.get("MR"),
                                            dmr=g.get("DMR"))
                except Exception as exc:
                    cache[key] = ({}, None, [f"BrIcc failed: {exc}"], {}, None)
            shells, total, msgs, uncs, total_unc = cache[key]
            notes += msgs
            k_pure = {}
            if "+" in mult:                  # K of each pure multipole (hyperfine factors)
                for part in mult.split("+"):
                    pk = (z, g.get("Etext"), g.get("DE"), part, None, None)
                    if pk not in cache:
                        try:
                            cache[pk] = run_briccs(exe, z, g["E"], part, None,
                                                   e_text=g.get("Etext"), de=g.get("DE"))
                        except Exception as exc:
                            cache[pk] = ({}, None, [f"BrIcc failed: {exc}"], {}, None)
                    if "K" in cache[pk][0]:
                        k_pure[part] = cache[pk][0]["K"]
            if "+" in mult and mixing is None:
                notes.append("mixing ratio not in ENSDF: BrIcc's assumed value used")
            if shells:
                n_ok += 1
        rows.append({
            "parent": g["parent"], "parent_ex_keV": f"{g['parent_ex_keV']:g}",
            "step": g.get("step") or "isomer",
            "from_keV": "" if g.get("from_keV") is None else f"{g['from_keV']:g}",
            "to_keV": "" if g.get("to_keV") is None else f"{g['to_keV']:g}",
            "from_jpi": g.get("from_jpi") or "", "to_jpi": g.get("to_jpi") or "",
            "transition_keV": g.get("Etext") or (f"{g['E']:g}" if g.get("E") is not None else ""),
            "transition_unc": unc_text(abs_unc(g.get("Etext"), g.get("DE"))),
            "multipolarity": g.get("M") or "", "mixing_ratio": g.get("MR") or "",
            "mixing_unc": unc_text(abs_unc(g.get("MR"), g.get("DMR"))),
            "gamma_ri": _fmt(g.get("RI")),
            "gamma_ri_unc": unc_text(abs_unc(g.get("RItext"), g.get("DRI"))),
            "gamma_ti": _fmt(g.get("TI")),
            "cc_ensdf": _fmt(g.get("CC")),
            "cc_ensdf_unc": unc_text(abs_unc(g.get("CCtext"), g.get("DCC"))),
            "alpha_total": _fmt(total), "alpha_total_unc": unc_text(total_unc),
            "shells": ";".join(f"{s}={shells[s]:.4g}" for s in SUBSHELLS if s in shells),
            "shells_unc": ";".join(f"{s}={unc_text(uncs[s])}" for s in SUBSHELLS if s in uncs),
            "k_pure": ";".join(f"{m}={v:.4g}" for m, v in k_pure.items())
            if len(k_pure) > 1 else "",
            "source": g["source"] + (" + BrIcc (BrIccFO)" if shells else ""),
            "notes": "; ".join(dict.fromkeys(n for n in notes if n)),
        })
        if time.time() - t0 > 5 and k % 200 == 0:
            log(f"  BrIcc: {k}/{len(transitions)} transitions")
    rows = _merge_manual(rows, read_csv(out))
    _write(rows, out, origin)
    log(f"BrIcc: {n_ok} of {len(rows)} transitions (isomeric + cascade) with subshell coefficients "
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
