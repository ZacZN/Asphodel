"""
hyperfine.py: internal conversion from a single hyperfine state of a
hydrogen-like ion (one 1s electron).

Why: BrIcc's coefficients are for the neutral atom, averaged over the
electrons' spin orientations.  core/decay_modes.py scales them by occupancy
(one 1s electron -> alpha_K / 2).  That is right only for a statistical mix of
the hyperfine states F = I +- 1/2.  Stored H-like ions sit in the lowest F
state (the upper one decays by M1 in about a ms for heavy ions), and conversion
from one F state follows the angular-momentum coupling:

    alpha_ion(F) = (alpha_K / 2) * sum_w p_w f_w(F)
    f_w(F) = 2 (2 I_i + 1)(2 L + 1) {I_f j_f F ; 1/2 I_i L}^2

with w the electron partial wave j_f of the converted electron and p_w its share
of alpha_K.  f averages to 1 over F with weights (2F + 1) / (2 (2 I_i + 1)).

Partial waves (leading order, the electron's spin a spectator; agreed
21 Dec 2026): electric EL -> j_f = L -+ 1/2 with shares (2 j_f + 1) / (2 (2L + 1)),
which gives f = 1 exactly (no hyperfine effect); magnetic ML -> j_f = L - 1/2
with share p (MAGNETIC_P, adjustable), the rest j_f = L + 1/2.

A gamma step (electron a spectator) recouples F -> F':
    P(F -> F') = (2F' + 1)(2I + 1) {I F 1/2 ; F' I' L}^2

Worked example and derivation: "Hyperfine Conversion 207mTl80.pdf" (21 Dec 2026).
"""

import math
import re
from fractions import Fraction as Fr
from functools import lru_cache

HALF = Fr(1, 2)
MAGNETIC_P = 1.0                 # default share of alpha_K in the leading magnetic wave

ALPHA = 1 / 137.035999
ME_C2_EV = 510998.95
ME_OVER_MP = 1 / 1836.15267


# ---------------------------------------------------------------------------
# Angular momentum algebra (exact)
# ---------------------------------------------------------------------------

def _fr(x):
    return x if isinstance(x, Fr) else Fr(x).limit_denominator(4)


def _tri(a, b, c):
    return c <= a + b and c >= abs(a - b) and (a + b + c).denominator == 1


def _fact(x):
    return math.factorial(int(x))


def _delta_sq(a, b, c):
    return Fr(_fact(a + b - c) * _fact(a - b + c) * _fact(-a + b + c), _fact(a + b + c + 1))


@lru_cache(maxsize=None)
def _sixj_sq(j1, j2, j3, j4, j5, j6):
    if not (_tri(j1, j2, j3) and _tri(j1, j5, j6) and _tri(j4, j2, j6) and _tri(j4, j5, j3)):
        return Fr(0)
    d = (_delta_sq(j1, j2, j3) * _delta_sq(j1, j5, j6) * _delta_sq(j4, j2, j6)
         * _delta_sq(j4, j5, j3))
    a = [j1 + j2 + j3, j1 + j5 + j6, j4 + j2 + j6, j4 + j5 + j3]
    b = [j1 + j2 + j4 + j5, j2 + j3 + j5 + j6, j3 + j1 + j6 + j4]
    s = Fr(0)
    for t in range(int(max(a)), int(min(b)) + 1):
        den = 1
        for x in a:
            den *= _fact(t - x)
        for x in b:
            den *= _fact(x - t)
        s += Fr((-1) ** t * _fact(t + 1), den)
    return d * s * s


def sixj_sq(j1, j2, j3, j4, j5, j6):
    """Square of the Wigner 6j symbol {j1 j2 j3; j4 j5 j6}, exact (Fraction)."""
    return _sixj_sq(*(_fr(j) for j in (j1, j2, j3, j4, j5, j6)))


def f_wave(i_i, i_f, L, j_f, F):
    """Conversion rate from hyperfine state F through electron wave j_f,
    relative to the statistical one-electron rate (exact)."""
    i_i, i_f, j_f, F = _fr(i_i), _fr(i_f), _fr(j_f), _fr(F)
    return 2 * (2 * i_i + 1) * (2 * L + 1) * sixj_sq(i_f, j_f, F, HALF, i_i, L)


def recouple(i, i2, L, F, F2):
    """P(F -> F2) for a rank-L nuclear transition I -> I2 with the 1s electron
    a spectator (exact)."""
    i, i2, F, F2 = _fr(i), _fr(i2), _fr(F), _fr(F2)
    return (2 * F2 + 1) * (2 * i + 1) * sixj_sq(i, F, HALF, F2, i2, L)


def f_values(i):
    """Hyperfine F values of a 1s electron with nuclear spin I."""
    i = _fr(i)
    return [HALF] if i == 0 else [i - HALF, i + HALF]


def statistical(i):
    """{F: weight} of a statistical mix."""
    i = _fr(i)
    return {F: Fr(2 * F + 1, 2 * (2 * i + 1)) for F in f_values(i)}


def ground_f(i, mu):
    """Lowest hyperfine state: F = I - 1/2 for mu > 0 (as F = 0 in hydrogen),
    F = I + 1/2 for mu < 0; None when mu is unknown or zero."""
    i = _fr(i)
    if i == 0:
        return HALF
    if mu is None or mu == 0:
        return None
    return i - HALF if mu > 0 else i + HALF


def waves(kind, L, p_mag=MAGNETIC_P):
    """[(j_f, share of alpha_K)] for K conversion of multipole kind+L
    (leading order, see the module notes)."""
    lo, hi = Fr(L) - HALF, Fr(L) + HALF
    if kind == "E":
        return [(lo, float(2 * lo + 1) / (2 * (2 * L + 1))),
                (hi, float(2 * hi + 1) / (2 * (2 * L + 1)))]
    return [(lo, float(p_mag)), (hi, 1.0 - float(p_mag))]


def f_mult(i_i, i_f, kind, L, F, p_mag=MAGNETIC_P):
    """Factor on the occupancy-scaled alpha_K for one multipole from state F."""
    return sum(s * float(f_wave(i_i, i_f, L, j, F)) for j, s in waves(kind, L, p_mag) if s)


# ---------------------------------------------------------------------------
# ENSDF text
# ---------------------------------------------------------------------------

_J_RE = re.compile(r"^(\d+)(/2)?([+-])?$")


def parse_jpi(text):
    """ENSDF J field -> (J as Fraction, parity '+' / '-' / None, tentative) or
    None when missing or ambiguous ('(7/2-,9/2)', '1/2:5/2', 'AP 3/2' ...).
    Brackets and parentheses are tentative / assumed values: used, flagged."""
    t = str(text or "").strip().upper().replace(" ", "")
    if not t:
        return None
    tentative = any(c in t for c in "()[]")
    core = re.sub(r"[()\[\]]", "", t)
    if any(s in core for s in (",", ":", "TO", "&", "AP", "LE", "GE", "LT", "GT", "J")):
        return None
    m = _J_RE.match(core)
    if not m:
        return None
    j = Fr(int(m.group(1)), 2 if m.group(2) else 1)
    return j, m.group(3), tentative


def parse_mult(text):
    """ENSDF multipolarity -> [('M', 1), ('E', 2)] (E0 left out, at most two, lower
    multipole first), or None for unknown types (D, Q, missing)."""
    t = re.sub(r"[\[\]()]", "", str(text or "").strip().upper()).replace(",", "+")
    parts = [p for p in t.replace(" ", "").split("+") if p and p != "E0"]
    if not parts or any(not re.fullmatch(r"[EM][1-5]", p) for p in parts):
        return None
    # lower multipole first: ENSDF's mixing ratio is always (higher L) / (lower L),
    # whichever way round the multipolarity is written ("E2+M1" = "M1+E2")
    return sorted([(p[0], int(p[1])) for p in parts[:2]], key=lambda m: m[1])


def _k_pure(text):
    out = {}
    for part in str(text or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                out[k.strip().upper()] = float(v)
            except ValueError:
                pass
    return out


def multipole_shares(mult_text, mixing_text, k_pure_text, k_mixed=None):
    """[(kind, L, share of the gamma rate, share of alpha_K)] of a transition,
    and a note ('' when complete).  None if the multipolarity cannot be used.

    Mixed transitions: gamma shares 1 / (1 + d^2) and d^2 / (1 + d^2); K shares
    from BrIcc's pure-multipole K coefficients (column k_pure) as
    k1 g1 / (k1 g1 + k2 g2).  Without k_pure (data built before 21 Dec 2026)
    the K shares are taken equal to the gamma shares, with a note."""
    mults = parse_mult(mult_text)
    if not mults:
        return None, f"multipolarity '{mult_text or '?'}' not usable"
    if len(mults) == 1:
        k, L = mults[0]
        return [(k, L, 1.0, 1.0)], ""
    try:
        d = float(re.sub(r"[^0-9.eE+-]", "", str(mixing_text or "")))
    except ValueError:
        d = None
    if d is None:
        return None, f"{mult_text}: mixing ratio not in ENSDF"
    g = [1 / (1 + d * d), d * d / (1 + d * d)]
    kp = _k_pure(k_pure_text)
    names = [f"{k}{L}" for k, L in mults]
    if all(n in kp for n in names):
        kk = [kp[names[0]] * g[0], kp[names[1]] * g[1]]
        tot = sum(kk) or 1.0
        ks, note = [x / tot for x in kk], ""
        # check: the pure values with the mixing ratio should give BrIcc's mixed K
        if k_mixed and abs(tot / k_mixed - 1) > 0.10:
            note = (f"{mult_text}: pure-multipole K values with δ = {d:g} give α_K = {tot:.3g}, "
                    f"BrIcc's mixed value is {k_mixed:.3g} (check the multipolarity / E0 part)")
    else:
        ks = g
        note = (f"{mult_text}: pure-multipole K coefficients not in the data (rebuild with "
                f"BrIcc), K shares taken as the γ shares")
    return [(k, L, g[i], ks[i]) for i, (k, L) in enumerate(mults)], note


# ---------------------------------------------------------------------------
# Hyperfine splitting and relaxation (rough estimates)
# ---------------------------------------------------------------------------

# 1s hyperfine splitting of a point-like nucleus (Shabaev 1994, without the
# Bohr-Weisskopf and charge-distribution corrections) times this factor;
# set so that 209Bi82+ gives the measured 5.084 eV.
_HFS_CORR = None
# M1 lifetime of the upper state, scaled from 209Bi82+ (0.397 ms at 5.084 eV).
_BI = {"Z": 83, "I": Fr(9, 2), "mu": 4.1106, "dE": 5.0841, "tau": 0.397e-3}


def _hfs_point(z, i, mu):
    i = float(i)
    az = ALPHA * z
    g = math.sqrt(1 - az * az)
    a_rel = 1 / (g * (2 * g - 1))
    return (4 / 3) * ALPHA * az ** 3 * mu * (2 * i + 1) / (2 * i) * ME_OVER_MP * ME_C2_EV * a_rel


def hfs_splitting_ev(z, i, mu):
    """Estimated 1s hyperfine splitting (eV) of the H-like ion; None if unknown."""
    global _HFS_CORR
    if mu is None or i is None or float(i) == 0:
        return None
    if _HFS_CORR is None:
        _HFS_CORR = _BI["dE"] / _hfs_point(_BI["Z"], _BI["I"], _BI["mu"])
    return abs(_hfs_point(z, i, mu)) * _HFS_CORR


def _m1_strength(z, i, f_up, f_lo):
    g = math.sqrt(1 - (ALPHA * z) ** 2)
    gb = (1 + 2 * g) / 3                        # bound-electron g factor / 2
    return gb * gb * float((2 * f_lo + 1) * sixj_sq(HALF, f_up, i, f_lo, HALF, 1))


def hfs_lifetime_s(z, i, mu):
    """Estimated M1 lifetime (s) of the upper hyperfine state; None if unknown."""
    de = hfs_splitting_ev(z, i, mu)
    if not de:
        return None
    i = _fr(i)
    up = i + HALF if mu > 0 else i - HALF
    lo = i - HALF if mu > 0 else i + HALF
    bi_s = _m1_strength(_BI["Z"], _BI["I"], _BI["I"] + HALF, _BI["I"] - HALF)
    s = _m1_strength(z, i, up, lo)
    if s <= 0:
        return None
    return _BI["tau"] * (_BI["dE"] / de) ** 3 * bi_s / s


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def self_test():
    """Checks: averages over F are 1, recoupling sums to 1, and the
    207mTl80+ numbers of the write-up.  Raises AssertionError."""
    for i_i, i_f in ((Fr(11, 2), Fr(3, 2)), (Fr(3, 2), HALF), (2, 0), (HALF, Fr(5, 2))):
        for L in range(1, 6):
            for j in (Fr(L) - HALF, Fr(L) + HALF):
                if not any(sixj_sq(i_f, j, F, HALF, i_i, L) for F in f_values(i_i)):
                    continue
                avg = sum(w * f_wave(i_i, i_f, L, j, F) for F, w in statistical(i_i).items())
                assert avg == 1, (i_i, i_f, L, j, avg)
            for F in f_values(i_i):
                s = sum(recouple(i_i, i_f, L, F, F2) for F2 in f_values(i_f))
                assert s == 1 or s == 0, (i_i, i_f, L, F, s)
                assert abs(f_mult(i_i, i_f, "E", L, F) - 1) < 1e-12 or \
                    not any(sixj_sq(i_f, j, F, HALF, i_i, L) for j in (Fr(L) - HALF, Fr(L) + HALF))
    assert f_wave(Fr(11, 2), Fr(3, 2), 4, Fr(7, 2), 5) == Fr(24, 11)
    assert f_wave(Fr(11, 2), Fr(3, 2), 4, Fr(7, 2), 6) == 0
    assert recouple(Fr(11, 2), Fr(3, 2), 4, 5, 1) == Fr(9, 11)
    assert f_wave(Fr(3, 2), HALF, 1, HALF, 1) == Fr(8, 3)
    return True


if __name__ == "__main__":
    self_test()
    print("hyperfine self-test passed")
    for name, z, i, mu in (("209Bi82+", 83, Fr(9, 2), 4.1106), ("207Pb81+", 82, HALF, 0.59258),
                           ("207Tl80+ g.s.", 81, HALF, 1.876)):
        print(f"{name}: dE = {hfs_splitting_ev(z, i, mu):.3f} eV, "
              f"tau = {hfs_lifetime_s(z, i, mu):.3g} s")
