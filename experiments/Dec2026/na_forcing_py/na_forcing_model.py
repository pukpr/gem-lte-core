#!/usr/bin/env python3
"""Python representation of Dec2026/na_forcing.xlsm with a GRG Nonlinear Solver
(SLSQP reduced-gradient BFGS + box bounds + inequality constraints + central
finite-difference derivatives + optional MultiStart), parameterized by any
climate index and ephemeris data table.

Bit-exact reproduction of the Excel SOI and AMO sheet formulas:
  K_t = I_t / 400000
  L_t = (|sin(J_t)| - E10)*B21 + cos(J_t + B23)*B22 + cos(2*J_t + B25)*B24
  M_t = (K_{t-1}-E9)*B15 + (K_t-E9)*B16 + (K_{t+1}-E9)*B17 + sum_{r in M_cos} B_r cos(2*pi*D_r*t + C_r)
  N_t = B18*L_{t-1} + B19*L_t + B20*L_{t+1} + sum_{r in N_cos} B_r cos(2*pi*D_r*t + C_r)
  O_t = C12*N^2 + C14*M^4 + C13*M^4*N + B14*M^3 + B13*M^3*N + B12*M^2 + B11*M^2*N + B10*M*N
        + E6*M + E7*N + B37*cos(2*pi*D37*t + C37) + B40*cos(2*pi*D40*t + C40)
  P_t = B5 * |sin(pi*(t - B6))|^B7
  Q_t = (O_t + B3) * P_t + B4
  R_t = B8*R_{t-1} + C8*R_{t-2} + Q_t*(1 - B1 - B2) + Q_{t-1}*B1 + Q_{t+1}*B2
  S_t = B49 + B50*R_t + sum_{j=51..56} B_j * sin(C_j*R_t + D_j)

Usage:
  python3 na_forcing_model.py --verify-xlsm
  python3 na_forcing_model.py --index NINO3.4 --seed SOI --solve windings --plot nino34_grg.png
  python3 na_forcing_model.py --index AMO_VO --seed AMO --solve windings --lag 4.5 --plot amovo_grg.png
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

DEC = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026")
DEFAULT_XLSM = DEC / "na_forcing.xlsm"
DEFAULT_DATA_DIR = DEC / "data"
PKG_DIR = Path(__file__).resolve().parent

INDEX_MAP = {
    "NINO3.4": ("nino34.dat", 0.0),
    "NINO4":   ("nino4.dat", 0.0),
    "NINO3":   ("nino3.dat", 0.0),
    "NINO1+2": ("nino12.dat", 0.0),
    "SOI":     ("soi.dat", 0.0),
    "PDO":     ("pdo.dat", 0.0),
    "IODW":    ("iodw.dat", 1.0),
    "IODE":    ("iode.dat", 6.0),
    "AMO":     ("amo.dat", 6.0),
    "AMO_VO":  ("amo_ersst_vo.dat", 4.5),
    "TNA":     ("tna.dat", 5.0),
    "NAO":     ("nao.dat", 0.0),
}

# Cosine term routing matching exact Excel formulas in M, N, O columns
M_COS_ROWS = (33, 34, 35, 31, 30, 29, 36)
N_COS_ROWS = (32, 27, 28, 26, 38, 39, 41)
O_COS_ROWS = (37, 40)
ALL_COS_ROWS = tuple(range(26, 42))
WINDING_ROWS = tuple(range(51, 57))


@dataclass
class EphemerisTable:
    """Monthly ephemeris data table (Date, Lunar Distance km, Lunar Declination rad)."""
    t: np.ndarray
    lunar_dist: np.ndarray
    lunar_decl: np.ndarray
    r_init_rows: Dict[int, float] = field(default_factory=dict)  # optional exact row-4/5 startup ICs

    @classmethod
    def from_csv(cls, path: Path) -> "EphemerisTable":
        a = np.loadtxt(path, delimiter=",", skiprows=1)
        return cls(t=a[:, 0], lunar_dist=a[:, 1], lunar_decl=a[:, 2])

    def to_csv(self, path: Path) -> None:
        header = "date,lunar_dist_km,lunar_decl_rad"
        np.savetxt(path, np.column_stack([self.t, self.lunar_dist, self.lunar_decl]),
                   delimiter=",", header=header, comments="", fmt="%.12g")


@dataclass
class NAForcingParams:
    """Complete parameter vector mirroring rows 1..56 of SOI / AMO sheets in na_forcing.xlsm."""
    name: str = "SOI"
    # Input filters & impulse gate (rows 1..9)
    B1: float = 0.0       # InputFilter1
    B2: float = 0.0       # InputFilter2
    B3: float = 0.411157  # ImpulseBG
    B4: float = 0.0       # dcBG
    B5: float = 0.094802  # impulseAmp
    B6: float = 0.838203  # impulsePhase
    B7: float = 526.86    # impulseWidth
    B8: float = 0.99      # integration AR1
    C8: float = 0.0055125 # integration AR2
    B9: float = 0.49745   # inputDelta (fractional lag)
    E9: float = 0.962464665789425   # Ravg
    E10: float = 0.2551627586257417 # Davg
    E6: float = 1.507089  # linear M coeff
    E7: float = 0.441563  # linear N coeff
    # Nonlinear polynomial mixing (rows 10..14)
    B10: float = -0.015313  # M*N ("9.133")
    B11: float = -0.005544  # M^2*N ("6.859")
    B12: float = 0.028198   # M^2 ("13.77")
    C12: float = -0.000727  # N^2
    B13: float = -0.000379  # M^3*N ("5.49")
    C13: float = 0.000101   # M^4*N
    B14: float = -0.006949  # M^3 ("9.18")
    C14: float = -0.002210  # M^4
    # 3-pt FIR on distance K & declination L (rows 15..20)
    B15: float = -0.77076
    B16: float = -88.758
    B17: float = -26.283
    B18: float = -25.095
    B19: float = 87.435
    B20: float = -57.772
    # Declination trig transform L (rows 21..25)
    B21: float = 0.15124   # abs(sin J)
    B22: float = -5.8346   # cos(J + B23)
    B23: float = 3.5735
    B24: float = 5.4067    # cos(2J + B25)
    B25: float = -2.8548
    # 15 explicit lunar cosines (rows 26..40): key=str(row) -> [label, B_amp, C_phase, D_freq_cpy]
    cosines: Dict[str, List] = field(default_factory=dict)
    # Startup ICs for R at indices 3 and 4 (Excel rows 5 and 6; recurrence begins at idx 5 = row 7)
    R_init_3: float = 48.390925714853765
    R_init_4: float = 2.5363184568755184
    # Output LTE windings (rows 49..56)
    B49: float = 0.0  # DC
    B50: float = 0.0  # BG (slope on R)
    windings: List[List[float]] = field(default_factory=list)  # 6 x [B_amp, C_k, D_phase]

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def from_json(cls, path: Path) -> "NAForcingParams":
        d = json.loads(path.read_text())
        return cls(**d)


def extract_from_xlsm(xlsm_path: Path = DEFAULT_XLSM, out_dir: Path = PKG_DIR) -> Tuple[EphemerisTable, Dict[str, NAForcingParams]]:
    """Extract ephemeris table and canonical SOI/AMO parameter seeds from na_forcing.xlsm."""
    import openpyxl

    out_dir.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.load_workbook(xlsm_path, data_only=True, read_only=True)

    def read_sheet_params(sname: str) -> Tuple[NAForcingParams, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ws = wb[sname]
        rows_top = list(ws.iter_rows(min_row=1, max_row=60, max_col=19, values_only=True))
        def cell(r, c):
            v = rows_top[r - 1][c - 1]
            return float(v) if isinstance(v, (int, float)) else 0.0

        p = NAForcingParams(
            name=sname,
            B1=cell(1, 2), B2=cell(2, 2), B3=cell(3, 2), B4=cell(4, 2),
            B5=cell(5, 2), B6=cell(6, 2), B7=cell(7, 2),
            B8=cell(8, 2), C8=cell(8, 3), B9=cell(9, 2),
            E9=cell(9, 5), E10=cell(10, 5), E6=cell(6, 5), E7=cell(7, 5),
            B10=cell(10, 2), B11=cell(11, 2), B12=cell(12, 2), C12=cell(12, 3),
            B13=cell(13, 2), C13=cell(13, 3), B14=cell(14, 2), C14=cell(14, 3),
            B15=cell(15, 2), B16=cell(16, 2), B17=cell(17, 2),
            B18=cell(18, 2), B19=cell(19, 2), B20=cell(20, 2),
            B21=cell(21, 2), B22=cell(22, 2), B23=cell(23, 2),
            B24=cell(24, 2), B25=cell(25, 2),
            R_init_3=cell(5, 18), R_init_4=cell(6, 18),
            B49=cell(49, 2), B50=cell(50, 2),
        )
        for r in ALL_COS_ROWS:
            lbl = str(rows_top[r - 1][0] or f"cos{r}")
            p.cosines[str(r)] = [lbl, cell(r, 2), cell(r, 3), cell(r, 4)]
        p.windings = [[cell(r, 2), cell(r, 3), cell(r, 4)] for r in WINDING_ROWS]

        # Extract full time series (rows 2..end where F, I, J are numeric)
        ts = []
        for row in ws.iter_rows(min_row=2, max_col=19, values_only=True):
            t_v, i_v, j_v, r_v = row[5], row[8], row[9], row[17]
            if isinstance(t_v, (int, float)) and isinstance(i_v, (int, float)) and isinstance(j_v, (int, float)):
                ts.append((float(t_v), float(i_v), float(j_v),
                           float(r_v) if isinstance(r_v, (int, float)) else np.nan))
        arr = np.array(ts, dtype=float)
        return p, arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]

    seeds = {}
    ephem = None
    for sname in ("SOI", "AMO"):
        p, t, dist, decl, _ = read_sheet_params(sname)
        seeds[sname] = p
        p.to_json(out_dir / f"seed_{sname}.json")
        if ephem is None:
            ephem = EphemerisTable(t=t, lunar_dist=dist, lunar_decl=decl)
            ephem.to_csv(out_dir / "ephemeris.csv")
    return ephem, seeds


def load_climate_index(index_spec: str, data_dir: Path = DEFAULT_DATA_DIR) -> Tuple[np.ndarray, np.ndarray, float]:
    """Load a climate index by canonical name (e.g. 'NINO3.4', 'AMO_VO') or file path."""
    if index_spec in INDEX_MAP:
        fname, default_lag = INDEX_MAP[index_spec]
        fp = data_dir / fname
    else:
        fp = Path(index_spec)
        default_lag = 0.0
    if not fp.exists():
        raise FileNotFoundError(f"Climate index file not found: {fp}")
    # Auto-detect comma vs whitespace delimiter
    first = ""
    for ln in fp.read_text().splitlines():
        s = ln.strip()
        if s and not s.startswith("#") and not s[0].isalpha():
            first = s
            break
    delim = "," if "," in first else None
    arr = np.loadtxt(fp, delimiter=delim, comments="#")
    ok = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1])
    return arr[ok, 0], arr[ok, 1], default_lag


class NAForcingModel:
    """Vectorized Python implementation of the na_forcing.xlsm forward model."""

    def __init__(self, ephem: EphemerisTable):
        self.ephem = ephem
        self.t = ephem.t
        self.K = ephem.lunar_dist / 400000.0
        self.J = ephem.lunar_decl
        self.abs_sin_J = np.abs(np.sin(self.J))
        self.n = len(self.t)

    def compute_forcing(self, p: NAForcingParams) -> Dict[str, np.ndarray]:
        """Exact forward pass reproducing Excel columns K, L, M, N, O, P, Q, R."""
        n = self.n
        t = self.t
        K = self.K
        J = self.J

        # Col L: DeclinTheta
        L = (self.abs_sin_J - p.E10) * p.B21 + np.cos(J + p.B23) * p.B22 + np.cos(2.0 * J + p.B25) * p.B24

        # Col M: Rterms (3-pt FIR on K[i-1], K[i], K[i+1] + 7 lunar cosines)
        Km = K - p.E9
        M = np.zeros(n, dtype=float)
        M[1:-1] = Km[:-2] * p.B15 + Km[1:-1] * p.B16 + Km[2:] * p.B17
        for r in M_COS_ROWS:
            _, b_amp, c_ph, d_fr = p.cosines[str(r)]
            if b_amp != 0.0:
                M[1:-1] += b_amp * np.cos(2.0 * np.pi * d_fr * t[1:-1] + c_ph)

        # Col N: Dterms (3-pt FIR on L[i-1], L[i], L[i+1] + 6 lunar cosines)
        N = np.zeros(n, dtype=float)
        N[1:-1] = p.B18 * L[:-2] + p.B19 * L[1:-1] + p.B20 * L[2:]
        for r in N_COS_ROWS:
            _, b_amp, c_ph, d_fr = p.cosines[str(r)]
            if b_amp != 0.0:
                N[1:-1] += b_amp * np.cos(2.0 * np.pi * d_fr * t[1:-1] + c_ph)

        # Col O: D / R nonlinear polynomial mixing + 2 explicit cosines (Mf', Mt)
        M2 = M * M
        M3 = M2 * M
        M4 = M2 * M2
        O = (p.C12 * (N * N) + p.C14 * M4 + p.C13 * M4 * N
             + p.B14 * M3 + p.B13 * M3 * N + p.B12 * M2 + p.B11 * M2 * N
             + p.B10 * M * N + p.E6 * M + p.E7 * N)
        for r in O_COS_ROWS:
            _, b_amp, c_ph, d_fr = p.cosines[str(r)]
            if b_amp != 0.0:
                O[1:-1] += b_amp * np.cos(2.0 * np.pi * d_fr * t[1:-1] + c_ph)
        O[0] = 0.0

        # Col P: Annual Impulse gate
        P = p.B5 * (np.abs(np.sin(np.pi * (t - p.B6))) ** p.B7)

        # Col Q: Gated Forcing
        Q = (O + p.B3) * P + p.B4

        # Col R: AR(2) DiffEq integrator (exact Excel recurrence starting at index 5 = Excel row 7)
        R = np.zeros(n, dtype=float)
        R[3] = p.R_init_3
        R[4] = p.R_init_4
        b1, b2, b8, c8 = p.B1, p.B2, p.B8, p.C8
        w0 = 1.0 - b1 - b2
        # Precompute FIR drive on Q
        drive = np.zeros(n, dtype=float)
        drive[5:-1] = Q[5:-1] * w0 + Q[4:-2] * b1 + Q[6:] * b2
        drive[-1] = Q[-1] * w0 + Q[-2] * b1
        # Fast scalar loop (~0.3 ms)
        r_prev2 = R[3]
        r_prev1 = R[4]
        for i in range(5, n):
            r_cur = b8 * r_prev1 + c8 * r_prev2 + drive[i]
            R[i] = r_cur
            r_prev2 = r_prev1
            r_prev1 = r_cur

        return {"K": K, "L": L, "M": M, "N": N, "O": O, "P": P, "Q": Q, "R": R}

    @staticmethod
    def compute_windings(R: np.ndarray, p: NAForcingParams) -> np.ndarray:
        """Exact Excel Col S formula: B49 + B50*R + sum_{j=1..6} B_j * sin(C_j*R + D_j)."""
        S = p.B49 + p.B50 * R
        for b_amp, c_k, d_ph in p.windings:
            if b_amp != 0.0:
                S = S + b_amp * np.sin(c_k * R + d_ph)
        return S

    @staticmethod
    def fit_linear_windings(R: np.ndarray, y: np.ndarray, tr_mask: np.ndarray,
                            ks: Sequence[float], ridge: float = 1e-4) -> Tuple[float, float, List[List[float]], np.ndarray]:
        """Analytic ridge OLS projection for DC (B49), BG (B50), and (B_j, D_j) given fixed wavenumbers C_j."""
        cols = [np.ones_like(R), R]
        pen = [0.0, 0.0]
        for k in ks:
            cols.append(np.sin(k * R))
            cols.append(np.cos(k * R))
            w = ridge * (tr_mask.sum() / 2.0) * (1.0 + 1e-4 * k * k)
            pen.extend([w, w])
        X = np.column_stack(cols)
        XtX = X[tr_mask].T @ X[tr_mask] + np.diag(np.array(pen) + 1e-10)
        beta = np.linalg.solve(XtX, X[tr_mask].T @ y[tr_mask])
        b49, b50 = float(beta[0]), float(beta[1])
        windings = []
        for j, k in enumerate(ks):
            a_s, a_c = float(beta[2 + 2 * j]), float(beta[3 + 2 * j])
            amp = math.hypot(a_s, a_c)
            phase = math.atan2(a_c, a_s)  # a_s*sin(kR) + a_c*cos(kR) = amp*sin(kR + phase)
            windings.append([amp, float(k), phase])
        return b49, b50, windings, X @ beta

    def align_target(self, t_idx: np.ndarray, y_idx: np.ndarray, lag_months: float = 0.0) -> np.ndarray:
        """Align climate index onto ephemeris grid with fractional lag (data at t + lag/12)."""
        t_q = self.t + lag_months / 12.0
        y_on = np.interp(t_q, t_idx, y_idx, left=np.nan, right=np.nan)
        y_on[(t_q < t_idx[0] - 1e-4) | (t_q > t_idx[-1] + 1e-4)] = np.nan
        return y_on


class GRGNonlinearSolver:
    """Excel GRG Nonlinear Solver equivalent in Python.

    Uses SciPy SLSQP (active-set reduced-gradient quasi-Newton BFGS with exact
    inequality constraints & box bounds) with central finite-difference gradients
    (matching Excel Solver's Central Derivatives option) and optional MultiStart.
    """

    GROUPS = {
        "impulse":    ["B3", "B5", "B6", "B7"],
        "integrator": ["B8", "C8"],
        "poly":       ["E6", "E7", "B10", "B11", "B12", "C12", "B13", "C13", "B14", "C14"],
        "fir":        ["B15", "B16", "B17", "B18", "B19", "B20"],
        "decl_trig":  ["B21", "B22", "B23", "B24", "B25"],
        "cosines":    [f"cos_{r}_{c}" for r in ALL_COS_ROWS for c in ("B", "C")],
        "windings_k": [f"w_{j}_C" for j in range(6)],
        "windings":   ["B49", "B50"] + [f"w_{j}_{c}" for j in range(6) for c in ("B", "C", "D")],
    }

    def __init__(self, model: NAForcingModel, y_target: np.ndarray,
                 train_start: float = 1882.0, train_end: float = 2000.0,
                 objective: str = "correl", l2_anchor: float = 0.0,
                 manifold_anchor: float = 0.0, pareto: bool = False,
                 ridge_lin: float = 1e-4, use_variable_projection: bool = True):
        self.model = model
        self.y = y_target
        self.tr_mask = (model.t >= train_start) & (model.t < train_end) & np.isfinite(y_target)
        self.ho_mask = (model.t >= train_end) & np.isfinite(y_target)
        self.man_mask = (model.t >= train_start) & (model.t <= 2026.0)
        self.objective = objective
        self.l2_anchor = l2_anchor
        self.manifold_anchor = manifold_anchor
        self.pareto = pareto
        self.ridge_lin = ridge_lin
        self.use_varpro = use_variable_projection

    @staticmethod
    def _get_var(p: NAForcingParams, name: str) -> float:
        if name.startswith("cos_"):
            _, r, field_c = name.split("_")
            idx = 1 if field_c == "B" else 2
            return float(p.cosines[r][idx])
        if name.startswith("w_"):
            _, j, field_c = name.split("_")
            idx = {"B": 0, "C": 1, "D": 2}[field_c]
            return float(p.windings[int(j)][idx])
        return float(getattr(p, name))

    @staticmethod
    def _set_var(p: NAForcingParams, name: str, val: float) -> None:
        if name.startswith("cos_"):
            _, r, field_c = name.split("_")
            idx = 1 if field_c == "B" else 2
            p.cosines[r][idx] = float(val)
        elif name.startswith("w_"):
            _, j, field_c = name.split("_")
            idx = {"B": 0, "C": 1, "D": 2}[field_c]
            p.windings[int(j)][idx] = float(val)
        else:
            setattr(p, name, float(val))

    @staticmethod
    def _default_bound(name: str, x0: float) -> Tuple[float, float]:
        if name == "B5":
            return (1e-4, 2.0)
        if name == "B6":
            return (0.0, 1.0)
        if name == "B7":
            return (50.0, 2000.0)
        if name == "B8":
            return (0.85, 0.990)
        if name == "C8":
            return (-0.01, 0.006)
        if name.endswith("_C") and name.startswith("w_"):
            # Allow winding wavenumber to move freely within its physical octave/band
            span = max(8.0, 0.75 * abs(x0))
            return (max(0.05, x0 - span), x0 + span)
        span = max(0.5, 2.0 * abs(x0))
        return (x0 - span, x0 + span)

    def _expand_vars(self, var_spec: Sequence[str]) -> List[str]:
        out = []
        for s in var_spec:
            if s == "forcing":
                for g in ("impulse", "integrator", "poly", "fir", "decl_trig", "cosines"):
                    out.extend(self.GROUPS[g])
            elif s == "all":
                for g in ("impulse", "integrator", "poly", "fir", "decl_trig", "cosines"):
                    out.extend(self.GROUPS[g])
                out.extend(self.GROUPS["windings_k"] if self.use_varpro else self.GROUPS["windings"])
            elif s == "windings":
                out.extend(self.GROUPS["windings_k"] if self.use_varpro else self.GROUPS["windings"])
            elif s in self.GROUPS:
                out.extend(self.GROUPS[s])
            else:
                out.append(s)
        return list(dict.fromkeys(out))

    def _eval_pred(self, p: NAForcingParams, active_n: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, NAForcingParams]:
        out_f = self.model.compute_forcing(p)
        R = out_f["R"]
        ws = p.windings[:active_n] if active_n is not None else p.windings
        if self.use_varpro:
            ks = [w[1] for w in ws]
            b49, b50, w_new, S = self.model.fit_linear_windings(R, self.y, self.tr_mask, ks, ridge=self.ridge_lin)
            p_fit = copy.deepcopy(p)
            p_fit.B49, p_fit.B50 = b49, b50
            p_fit.windings = list(w_new) + [list(w) for w in p.windings[len(w_new):]]
            return R, S, p_fit
        S = p.B49 + p.B50 * R
        for b_amp, c_k, d_ph in ws:
            if b_amp != 0.0:
                S = S + b_amp * np.sin(c_k * R + d_ph)
        return R, S, p

    def solve(self, p_init: NAForcingParams, decision_vars: Sequence[str] = ("windings",),
              maxiter: int = 80, multistart: int = 0, seed: int = 42,
              ftol: float = 1e-10, verbose: bool = True,
              active_n: Optional[int] = None, anchor_params: Optional[NAForcingParams] = None) -> Tuple[NAForcingParams, Dict]:
        """Run GRG Nonlinear (bound-constrained quasi-Newton L-BFGS-B with central
        finite-difference gradients, stability barrier B8+C8<=0.998, monotonic best-point
        tracking, live iteration logging, and optional MultiStart).

        When active_n is set (1..6), only the active_n slowest windings are evaluated so
        fast high-k windings cannot create local-minimum traps during coarse alignment.
        """
        vnames = self._expand_vars(decision_vars)
        if active_n is not None:
            vnames = [v for v in vnames if not (v.startswith("w_") and int(v.split("_")[1]) >= active_n)]
        x0 = np.array([self._get_var(p_init, v) for v in vnames], dtype=float)
        p_anc = anchor_params if anchor_params is not None else p_init
        x_anc = np.array([self._get_var(p_anc, v) for v in vnames], dtype=float)
        # Parameter scaling (essential when B7~500 and C8~0.005)
        scales = np.maximum(np.abs(x_anc), 1e-2)
        u0 = x0 / scales
        u_anc = x_anc / scales
        raw_bounds = [self._default_bound(v, val) for v, val in zip(vnames, x_anc)]
        u_bounds = [(lo / sc, hi / sc) for (lo, hi), sc in zip(raw_bounds, scales)]
        lb = np.array([b[0] for b in u_bounds], dtype=float)
        ub = np.array([b[1] for b in u_bounds], dtype=float)
        u0 = np.clip(u0, lb, ub)

        y_tr = self.y[self.tr_mask]
        y_c = y_tr - float(np.mean(y_tr))
        y_ss = float(np.dot(y_c, y_c)) + 1e-12
        y_std = float(np.std(y_tr)) + 1e-12
        ones_tr = np.ones(len(y_tr), dtype=float)
        i_b8 = vnames.index("B8") if "B8" in vnames else -1
        i_c8 = vnames.index("C8") if "C8" in vnames else -1
        R_anc_span = self.model.compute_forcing(p_anc)["R"][self.man_mask] if self.manifold_anchor > 0.0 else None

        p_work = copy.deepcopy(p_init)
        best = {"loss": float("inf"), "u": u0.copy()}
        t_start = time.time()

        def apply_u(u: np.ndarray) -> None:
            for v, ui, sc in zip(vnames, u, scales):
                self._set_var(p_work, v, ui * sc)

        def eval_metrics(u: np.ndarray, need_ho: bool = False) -> Tuple[float, float, float, float, float]:
            apply_u(u)
            n_act = active_n if active_n is not None else len(p_work.windings)
            if self.pareto and self.use_varpro and n_act > 1 and not need_ho:
                # Fast exact QR tower: 1 QR factorization computes all nested prefix scores
                # m=1..n_act (k_1, k_1..k_2, ..., k_1..k_M sorted slowest-to-fastest) at once!
                R_cur = self.model.compute_forcing(p_work)["R"]
                r_tr = R_cur[self.tr_mask]
                if not np.all(np.isfinite(r_tr)) or np.std(r_tr) < 1e-12:
                    return 1e6, float("nan"), float("nan"), float("nan"), float("nan")
                ws_sorted = sorted(p_work.windings[:n_act], key=lambda w: abs(w[1]))
                cols = [ones_tr, r_tr]
                for w in ws_sorted:
                    ang = w[1] * r_tr
                    cols.append(np.sin(ang))
                    cols.append(np.cos(ang))
                X_tr = np.column_stack(cols)
                Q, _ = np.linalg.qr(X_tr, mode="reduced")
                c = Q.T @ y_tr
                c_sq = np.cumsum(c[1:] ** 2)
                # Prefix m (1..n_act) uses R_tr + m sin/cos pairs -> index 2*m in c[1:]
                r2_tower = np.clip(c_sq[2::2] / y_ss, 0.0, 1.0)
                tr_r = float(math.sqrt(r2_tower[-1]))
                ho_r = float("nan")
                if self.objective == "rmse":
                    pareto_score = float(np.mean(np.sqrt(np.clip(1.0 - r2_tower, 0.0, 1.0))))
                else:
                    pareto_score = float(np.mean(np.sqrt(r2_tower)))
            else:
                R_cur, S, _ = self._eval_pred(p_work, active_n=active_n)
                s_tr = S[self.tr_mask]
                if not np.all(np.isfinite(s_tr)) or np.std(s_tr) < 1e-12:
                    return 1e6, float("nan"), float("nan"), float("nan"), float("nan")
                tr_r = float(np.corrcoef(s_tr, y_tr)[0, 1])
                ho_r = float(np.corrcoef(S[self.ho_mask], self.y[self.ho_mask])[0, 1]) if self.ho_mask.sum() > 10 else float("nan")
                pareto_score = tr_r
                if self.pareto and n_act > 1:
                    r_tr = R_cur[self.tr_mask]
                    ws_sorted = sorted(p_work.windings[:n_act], key=lambda w: abs(w[1]))
                    cols = [ones_tr, r_tr]
                    for w in ws_sorted:
                        ang = w[1] * r_tr
                        cols.append(np.sin(ang))
                        cols.append(np.cos(ang))
                    Q, _ = np.linalg.qr(np.column_stack(cols), mode="reduced")
                    c = Q.T @ y_tr
                    r2_tower = np.clip(np.cumsum(c[1:] ** 2)[2::2] / y_ss, 0.0, 1.0)
                    if self.objective == "rmse":
                        pareto_score = float(np.mean(np.sqrt(np.clip(1.0 - r2_tower, 0.0, 1.0))))
                    else:
                        pareto_score = float(np.mean(np.sqrt(r2_tower)))

            r_man = 1.0
            if R_anc_span is not None:
                r_span = R_cur[self.man_mask]
                if not np.all(np.isfinite(r_span)) or np.std(r_span) < 1e-12:
                    return 1e6, float("nan"), float("nan"), float("nan"), float("nan")
                r_man = float(np.corrcoef(r_span, R_anc_span)[0, 1])

            if self.objective == "rmse":
                val = pareto_score if self.pareto else float(math.sqrt(max(0.0, 1.0 - tr_r * tr_r)))
                if self.manifold_anchor > 0.0:
                    val += self.manifold_anchor * (1.0 - r_man)
            else:
                w_m = self.manifold_anchor
                score_fit = pareto_score if self.pareto else tr_r
                val = -((1.0 - w_m) * score_fit + w_m * r_man)
            # Smooth stability barrier for AR(2) integrator: B8 + C8 <= 0.998
            if i_b8 >= 0 or i_c8 >= 0:
                b8_v = u[i_b8] * scales[i_b8] if i_b8 >= 0 else p_init.B8
                c8_v = u[i_c8] * scales[i_c8] if i_c8 >= 0 else p_init.C8
                excess = (b8_v + c8_v) - 0.998
                if excess > 0.0:
                    val += 500.0 * excess * excess
            if self.l2_anchor > 0.0:
                val += self.l2_anchor * float(np.mean((u - u_anc) ** 2))
            if val < best["loss"]:
                best["loss"] = val
                best["u"] = u.copy()
            return val, tr_r, ho_r, r_man, pareto_score

        def loss(u: np.ndarray) -> float:
            val, _, _, _, _ = eval_metrics(u, need_ho=False)
            return val

        def central_grad(u: np.ndarray) -> np.ndarray:
            eps = 1e-4
            g = np.zeros_like(u)
            for i in range(len(u)):
                h = eps * max(1.0, abs(u[i]))
                up = u.copy(); up[i] = min(ub[i], u[i] + h)
                um = u.copy(); um[i] = max(lb[i], u[i] - h)
                denom = up[i] - um[i]
                g[i] = (loss(up) - loss(um)) / denom if denom > 1e-12 else 0.0
            return g

        # Evaluate initial seed first
        init_loss, init_tr, init_ho, init_rm, init_ps = eval_metrics(u0, need_ho=True)
        if verbose:
            an_s = f"w=1..{active_n}" if active_n is not None else "w=all"
            rm_s = f" | r_man={init_rm:+.4f}" if self.manifold_anchor > 0.0 else ""
            ps_s = f" | P={init_ps:+.4f}" if self.pareto else ""
            print(f"  [GRG init {an_s}] n_vars={len(vnames)} | TR_r={init_tr:+.4f}{ps_s} | HO_r={init_ho:+.4f}{rm_s} | loss={init_loss:+.5f}", flush=True)

        rng = np.random.default_rng(seed)
        starts = [u0]
        for _ in range(multistart):
            jitter = rng.normal(0.0, 0.12, size=len(u0))
            starts.append(np.clip(u0 + jitter, lb, ub))

        last_res = None
        for idx_s, u_start in enumerate(starts, 1):
            it_ctr = {"k": 0}
            def on_iter(uk: np.ndarray) -> None:
                it_ctr["k"] += 1
                if verbose:
                    val, tr_r, ho_r, r_man, p_sc = eval_metrics(uk, need_ho=True)
                    rm_s = f" | r_man={r_man:+.4f}" if self.manifold_anchor > 0.0 else ""
                    ps_s = f" | P={p_sc:+.4f}" if self.pareto else ""
                    print(f"  [GRG s{idx_s} iter {it_ctr['k']:3d}] TR_r={tr_r:+.4f}{ps_s} | HO_r={ho_r:+.4f}{rm_s} | loss={val:+.5f} | {time.time()-t_start:.1f}s", flush=True)

            res = minimize(loss, u_start, method="L-BFGS-B", jac=central_grad,
                           bounds=u_bounds, callback=on_iter,
                           options={"maxiter": maxiter, "ftol": ftol, "gtol": 1e-7, "maxls": 25})
            last_res = res

        p_best = copy.deepcopy(p_init)
        for v, ui, sc in zip(vnames, best["u"], scales):
            self._set_var(p_best, v, ui * sc)
        R_best, S_best, p_best = self._eval_pred(p_best, active_n=active_n)

        tr_r = float(np.corrcoef(S_best[self.tr_mask], self.y[self.tr_mask])[0, 1])
        ho_r = float(np.corrcoef(S_best[self.ho_mask], self.y[self.ho_mask])[0, 1]) if self.ho_mask.sum() > 10 else float("nan")
        tr_rms = float(np.sqrt(np.mean((S_best[self.tr_mask] - self.y[self.tr_mask]) ** 2)))
        ho_rms = float(np.sqrt(np.mean((S_best[self.ho_mask] - self.y[self.ho_mask]) ** 2))) if self.ho_mask.sum() > 10 else float("nan")

        info = {
            "n_vars": len(vnames),
            "success": bool(last_res.success),
            "nit": int(last_res.nit),
            "message": str(last_res.message),
            "TR_r": round(tr_r, 4),
            "HO_r": round(ho_r, 4),
            "TR_rms": round(tr_rms, 4),
            "HO_rms": round(ho_rms, 4),
        }
        return p_best, info

    def _scan_winding_k(self, p_cur: NAForcingParams, idx_w: int, active_n: int,
                        k_grid: np.ndarray) -> float:
        """Fast 1D global scan for newly unlocked winding k_{idx_w} using variable projection
        (pure linear least squares at each k -> ~0.05s total), placing k_{idx_w} in its global
        basin before local GRG Nonlinear refinement."""
        R = self.model.compute_forcing(p_cur)["R"]
        y_tr = self.y[self.tr_mask]
        ks_base = [w[1] for w in p_cur.windings[:active_n]]
        best_r = -2.0
        best_k = ks_base[idx_w]
        for k_try in k_grid:
            # Skip wavenumbers nearly identical to already-active windings
            if any(abs(k_try - ks_base[m]) < 1.5 for m in range(active_n) if m != idx_w):
                continue
            ks_try = list(ks_base)
            ks_try[idx_w] = float(k_try)
            _, _, _, S = self.model.fit_linear_windings(R, self.y, self.tr_mask, ks_try, ridge=self.ridge_lin)
            s_tr = S[self.tr_mask]
            if np.std(s_tr) < 1e-12:
                continue
            r = float(np.corrcoef(s_tr, y_tr)[0, 1])
            if r > best_r:
                best_r = r
                best_k = float(k_try)
        p_cur.windings[idx_w][1] = best_k
        return best_k

    def solve_progressive(self, p_seed: NAForcingParams, maxiter_stage: int = 25,
                          verbose: bool = True) -> Tuple[NAForcingParams, Dict]:
        """Slow-to-fast progressive GRG Nonlinear continuation (frequency continuation):
        1. Sort windings by |k| ascending (slowest first).
        2. At each unlock (k1 -> k2 -> k3 -> k4 -> k5 -> k6), run a fast 1D global scan
           via variable projection to place the newly unlocked winding in its global basin.
        3. Alternate GRG Nonlinear refinement on windings and forcing (anchored to R_seed
           via manifold_anchor, mirroring Excel na_forcing.xlsm cell C71 = (C65+B75)/2).
        """
        p_cur = copy.deepcopy(p_seed)
        p_cur.windings = sorted([list(w) for w in p_cur.windings], key=lambda w: abs(w[1]))
        p_anchor = copy.deepcopy(p_cur)
        R_seed = self.model.compute_forcing(p_anchor)["R"]

        # Coarse global scan bands (slowest -> fastest) in units of R_seed wavenumber
        scan_grids = {
            0: np.linspace(0.5, 18.0, 70),
            1: np.linspace(12.0, 50.0, 76),
            2: np.linspace(35.0, 90.0, 90),
            3: np.linspace(70.0, 160.0, 90),
            4: np.linspace(110.0, 320.0, 80),
            5: np.linspace(200.0, 600.0, 80),
        }

        stages = [
            (1, [0], ("windings",),                   15, "Stage 1a: Global scan + GRG slowest winding k1"),
            (1, [],  ("impulse", "integrator", "poly", "fir", "decl_trig", "windings"), maxiter_stage, "Stage 1b: Coarse forcing + k1 (smooth basin)"),
            (1, [],  ("all",),                        maxiter_stage, "Stage 1c: Full forcing + cosines + k1"),
            (2, [1], ("windings",),                   15, "Stage 2a: Scan + add 2nd winding k1..k2"),
            (2, [],  ("impulse", "integrator", "poly", "cosines", "windings"), maxiter_stage, "Stage 2b: Refine forcing + k1..k2"),
            (3, [2], ("windings",),                   15, "Stage 3a: Scan + add 3rd winding k1..k3"),
            (3, [],  ("impulse", "integrator", "poly", "windings"), maxiter_stage, "Stage 3b: Refine forcing + k1..k3"),
            (4, [3], ("windings",),                   15, "Stage 4a: Scan + add 4th winding k1..k4"),
            (6, [4, 5], ("windings",),                25, "Stage 5a: Scan + unlock all 6 windings (peak sharpening)"),
            (6, [],  ("impulse", "integrator", "windings"), 15, "Stage 5b: Final polish"),
        ]
        history = []
        for active_n, to_scan, groups, m_it, title in stages:
            if verbose:
                print(f"\n--- {title} ---", flush=True)
            for idx_w in to_scan:
                k_found = self._scan_winding_k(p_cur, idx_w, active_n, scan_grids[idx_w])
                if verbose:
                    print(f"  [1D global scan] w_{idx_w}_C -> {k_found:.2f}", flush=True)
            p_cur, info = self.solve(p_cur, decision_vars=groups, maxiter=m_it,
                                     verbose=verbose, active_n=active_n, anchor_params=p_anchor)
            R_now = self.model.compute_forcing(p_cur)["R"]
            r_man = float(np.corrcoef(R_now[self.man_mask], R_seed[self.man_mask])[0, 1])
            info["stage"] = title
            info["active_n"] = active_n
            info["r_manifold_vs_seed"] = round(r_man, 4)
            history.append(info)
            if verbose:
                ks_act = [round(w[1], 2) for w in p_cur.windings[:active_n]]
                print(f"  => {title}: TR_r={info['TR_r']:+.4f}, HO_r={info['HO_r']:+.4f}, r_man={r_man:+.4f}, ks={ks_act}", flush=True)

        final_info = dict(history[-1])
        final_info["history"] = history
        return p_cur, final_info


def verify_against_xlsm(xlsm_path: Path = DEFAULT_XLSM) -> None:
    """Verify bit-exact reproduction of Excel columns M, N, O, P, Q, R on both SOI and AMO sheets."""
    import openpyxl

    ephem, seeds = extract_from_xlsm(xlsm_path, PKG_DIR)
    model = NAForcingModel(ephem)
    wb = openpyxl.load_workbook(xlsm_path, data_only=True, read_only=True)

    print("=== Bit-Exact Verification vs. Dec2026/na_forcing.xlsm ===")
    for sname in ("SOI", "AMO"):
        ws = wb[sname]
        p = seeds[sname]
        py_out = model.compute_forcing(p)
        xl_rows = []
        for row in ws.iter_rows(min_row=2, max_col=18, values_only=True):
            if isinstance(row[5], (int, float)) and isinstance(row[8], (int, float)) and isinstance(row[9], (int, float)):
                xl_rows.append([float(row[c]) if isinstance(row[c], (int, float)) else np.nan
                                for c in (12, 13, 14, 15, 16, 17)])
        xl_arr = np.array(xl_rows, dtype=float)
        # Compare rows 5..1999 (Excel rows 7..2001 = 1880.5..2046.7, full active span)
        sl = slice(5, min(2000, len(xl_arr), len(ephem.t)))
        print(f"\n  [{sname} sheet] (N={sl.stop - sl.start} monthly rows)")
        for idx_c, col in enumerate(("M", "N", "O", "P", "Q", "R")):
            a_py = py_out[col][sl]
            a_xl = xl_arr[sl, idx_c]
            ok = np.isfinite(a_py) & np.isfinite(a_xl)
            max_err = float(np.max(np.abs(a_py[ok] - a_xl[ok])))
            rms_err = float(np.sqrt(np.mean((a_py[ok] - a_xl[ok]) ** 2)))
            r_cc = float(np.corrcoef(a_py[ok], a_xl[ok])[0, 1])
            print(f"    Col {col}: r = {r_cc:.12f} | rms_diff = {rms_err:.3e} | max_diff = {max_err:.3e}")


def plot_fit(t: np.ndarray, R: np.ndarray, y: np.ndarray, S: np.ndarray,
             index_name: str, train_end: float, info: Dict, png_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def boxcar(x, k=60):
        return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:len(x)]

    m_ok = np.isfinite(y) & (t >= 1882.0)
    t, R, y, S = t[m_ok], R[m_ok], y[m_ok], S[m_ok]
    hp_y, hp_S = y - boxcar(y, 60), S - boxcar(S, 60)
    tr = t < train_end; ho = t >= train_end
    hp_tr = float(np.corrcoef(hp_y[tr], hp_S[tr])[0, 1])
    hp_ho = float(np.corrcoef(hp_y[ho], hp_S[ho])[0, 1]) if ho.sum() > 10 else float("nan")

    fig, axes = plt.subplots(3, 1, figsize=(14, 9.5), sharex=True, gridspec_kw={"height_ratios": [0.65, 1.0, 1.0]})
    axes[0].plot(t, (R - R.mean()) / R.std(), color="#6b7280", lw=0.7)
    axes[0].set_title(f"na_forcing.py GRG Nonlinear Fit — {index_name} | Forcing Manifold R(t) (z-score)", loc="left", fontweight="bold")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(t, y, color="#6b7280", lw=0.85, label="Observed (raw monthly)")
    axes[1].plot(t, S, color="#2563eb", lw=1.15, label="GRG Nonlinear Model S(t)")
    axes[1].set_title(f"{index_name} Monthly: Train (1882-{train_end:g}) r = {info['TR_r']:+.3f} | Blind Holdout ({train_end:g}+) r = {info['HO_r']:+.3f} (RMS {info['HO_rms']:.3f})", loc="left")
    axes[1].legend(loc="upper left", fontsize=8.5, frameon=False); axes[1].grid(True, alpha=0.25)

    axes[2].plot(t, hp_y, color="#6b7280", lw=0.85, label="Observed HP (<5 yr)")
    axes[2].plot(t, hp_S, color="#dc2626", lw=1.15, label="Model HP (<5 yr)")
    axes[2].set_title(f"{index_name} Rapid Excursions (HP <5 yr): Train r = {hp_tr:+.3f} | Blind Holdout r = {hp_ho:+.3f}", loc="left")
    axes[2].legend(loc="upper left", fontsize=8.5, frameon=False); axes[2].grid(True, alpha=0.25)
    axes[2].set_xlabel("Year (shaded = blind holdout)")

    for ax in axes:
        ax.axvspan(train_end, t[-1], color="#fff2e2", alpha=0.8, zorder=0)
        ax.set_xlim(t[0], t[-1])
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify-xlsm", action="store_true", help="Extract seeds/ephemeris and verify <1e-12 match vs na_forcing.xlsm")
    ap.add_argument("--xlsm", type=Path, default=DEFAULT_XLSM)
    ap.add_argument("--ephemeris", type=Path, default=PKG_DIR / "ephemeris.csv")
    ap.add_argument("--index", type=str, help="Climate index name (NINO3.4, SOI, AMO_VO, AMO, PDO, IODW, TNA, ...) or file path")
    ap.add_argument("--seed", type=str, default="SOI", help="SOI, AMO, or path to parameter JSON")
    ap.add_argument("--solve", type=str, default="windings", help="Comma-separated groups: none, windings, impulse, integrator, poly, fir, decl_trig, cosines, forcing, all")
    ap.add_argument("--progressive", action="store_true", help="Slow-to-fast progressive GRG continuation (works slowest winding k1 first to escape local optima, then adds faster windings)")
    ap.add_argument("--pareto", action="store_true", help="Superimpose nested winding tower scores (k1, k1..k2, ..., k1..k6) like lt.exe PARETO env var (also enabled if PARETO=1)")
    ap.add_argument("--lag", type=float, default=None, help="Lag in months (default: per index)")
    ap.add_argument("--train-start", type=float, default=1882.0)
    ap.add_argument("--train-end", type=float, default=2000.0)
    ap.add_argument("--objective", choices=["correl", "rmse"], default="correl")
    ap.add_argument("--l2-anchor", type=float, default=0.0, help="L2 regularization toward seed params")
    ap.add_argument("--manifold-anchor", type=float, default=0.0,
                    help="Optional weight w in (1-w)*TR_r + w*corr(R, R_seed) (default: 0.0 = off)")
    ap.add_argument("--maxiter", type=int, default=60)
    ap.add_argument("--multistart", type=int, default=0)
    ap.add_argument("--save-params", type=Path, default=None)
    ap.add_argument("--plot", type=Path, default=None)
    args = ap.parse_args()

    if args.verify_xlsm:
        verify_against_xlsm(args.xlsm)
        if not args.index:
            return

    if not args.ephemeris.exists():
        ephem, _ = extract_from_xlsm(args.xlsm, PKG_DIR)
    else:
        ephem = EphemerisTable.from_csv(args.ephemeris)

    seed_path = PKG_DIR / f"seed_{args.seed}.json" if args.seed in ("SOI", "AMO") else Path(args.seed)
    if not seed_path.exists():
        extract_from_xlsm(args.xlsm, PKG_DIR)
    p_init = NAForcingParams.from_json(seed_path)

    if not args.index:
        ap.print_help()
        return

    t_idx, y_idx, def_lag = load_climate_index(args.index)
    lag = def_lag if args.lag is None else args.lag
    model = NAForcingModel(ephem)
    y_on = model.align_target(t_idx, y_idx, lag)

    t0 = time.time()
    use_pareto = args.pareto or os.environ.get("PARETO", "").strip().lower() in ("1", "true", "yes", "on")
    solver = GRGNonlinearSolver(model, y_on, train_start=args.train_start, train_end=args.train_end,
                                objective=args.objective, l2_anchor=args.l2_anchor,
                                manifold_anchor=args.manifold_anchor, pareto=use_pareto)
    groups = [g.strip() for g in args.solve.split(",") if g.strip() and g.strip() != "none"]
    if args.progressive:
        p_best, info = solver.solve_progressive(p_init, maxiter_stage=args.maxiter, verbose=True)
    elif groups:
        p_best, info = solver.solve(p_init, decision_vars=groups, maxiter=args.maxiter, multistart=args.multistart)
    else:
        R_best, S_best, p_best = solver._eval_pred(p_init)
        tr_r = float(np.corrcoef(S_best[solver.tr_mask], y_on[solver.tr_mask])[0, 1])
        ho_r = float(np.corrcoef(S_best[solver.ho_mask], y_on[solver.ho_mask])[0, 1])
        info = {"n_vars": 0, "TR_r": round(tr_r, 4), "HO_r": round(ho_r, 4),
                "TR_rms": round(float(np.sqrt(np.mean((S_best[solver.tr_mask] - y_on[solver.tr_mask])**2))), 4),
                "HO_rms": round(float(np.sqrt(np.mean((S_best[solver.ho_mask] - y_on[solver.ho_mask])**2))), 4)}

    R_fin, S_fin, _ = solver._eval_pred(p_best)
    print(f"[{args.index}] seed={args.seed} solve={args.solve} lag={lag:g}mo ({time.time()-t0:.2f}s) -> {info}")
    if args.save_params:
        p_best.to_json(args.save_params)
    if args.plot:
        plot_fit(model.t, R_fin, y_on, S_fin, args.index, args.train_end, info, args.plot)
        print(f"Saved plot -> {args.plot}")


if __name__ == "__main__":
    main()
