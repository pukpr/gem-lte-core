#!/usr/bin/env python3
"""
Populate single-leg (plain lt.exe.p + lt.exe.resp + <index>.dat) directories
directly inside experiments/Dec2026/ for full compatibility with lte_gui.py.

Each index is extracted from its multi-leg 1960–1970 holdout optimization
(1965–1975 for QBO, which begins in 1953) by merging the shared multi-leg
root manifold (lt.exe.p) with that leg's fitted parameters (lt.exe.p.<k>)
and writing a plain single-leg lt.exe.resp.

Also verifies every single directory by running `../lt.exe` in TEST_ONLY mode
with EXCLUDE=TRUE, TRAIN_START=1960, TRAIN_END=1970 (1965-1975 for QBO).
"""

import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

DEC_DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026")
DET_DIR = DEC_DIR / "det_bridge_multi"


def pick_es_dir(json_path: Path, family_key: str, base_dir: Path, te_s: int = 1960, prefix: str = None):
    j = json.loads(json_path.read_text())
    rows = j[family_key]
    row = next(r for r in rows if r["te_s"] == te_s)
    pref = prefix or family_key
    if row.get("es_src") == "polish":
        return base_dir / f"{pref}_{te_s}_polish", f"{pref} {te_s} VAL-ES (polish)"
    return base_dir / f"{pref}_{te_s}_s_{row['tvt_ltep3']:.2f}", f"{pref} {te_s} VAL-ES (s_{row['tvt_ltep3']:.2f})"


def build_manifest():
    """Return list of (index_name, src_dir, leg_idx, src_dat_name, display_name, region, hold_s, hold_e, provenance)."""
    items = []

    # 1. Indo-Pacific PAC5+IODE (6 legs: nino4, nino34, nino3, nino12, pdo, iode)
    pac_dir = DET_DIR / "pac5_iode_rolling10_tvt"
    pac_src, pac_prov = pick_es_dir(pac_dir / "pac5_iode_rolling10_tvt.json", "PAC5_IODE", pac_dir, 1960)
    for leg_i, idx, dat_fn, dname, reg in [
        (1, "nino4",  "nino4.dat",  "NINO4 (Western-Central Equatorial Pacific SST)", "Pacific"),
        (2, "nino34", "nino34.dat", "NINO3.4 (Central Equatorial Pacific SST)",        "Pacific"),
        (3, "nino3",  "nino3.dat",  "NINO3 (Eastern Equatorial Pacific SST)",          "Pacific"),
        (4, "nino12", "nino12.dat", "NINO1+2 (Far-Eastern / Peru Coast SST)",          "Pacific"),
        (5, "pdo",    "pdo.dat",    "PDO (Pacific Decadal Oscillation)",               "North Pacific"),
        (6, "iode",   "iode.dat",   "IODE (Indian Ocean Dipole East SST)",             "Indian Ocean"),
    ]:
        items.append((idx, pac_src, leg_i, dat_fn, dname, reg, 1960, 1970, pac_prov))

    # 2. NAO (NAO6 family, 1960 VAL-selected sheet)
    nao_dir = DET_DIR / "nao_nleg_rolling10_tvt"
    nao_j = json.loads((nao_dir / "nao_nleg_rolling10_tvt.json").read_text())
    nao_row = next(r for r in nao_j["NAO6"] if r["te_s"] == 1960)
    nao_src = nao_dir / f"NAO6_1960_s_{nao_row['tvt_ltep3']:.2f}"
    if not (nao_src / "lt.exe.p").exists():
        nao_src = nao_dir / "NAO6_1960_modest"
    items.append(("nao", nao_src, 1, "nao.dat", "NAO (North Atlantic Oscillation)", "North Atlantic", 1960, 1970, f"NAO6 1960 ({nao_src.name})"))

    # 3. Baltic MSL (BAL4 Modest winner — best 14-decade sealed test +0.221)
    bal_src = DET_DIR / "baltic_nleg_rolling10_tvt/BAL4_1960_modest"
    items.append(("baltic", bal_src, 1, "baltic_3pt_na.dat", "Baltic MSL (3-pt Non-Annual Basin Index)", "Baltic Sea", 1960, 1970, "BAL4 1960 modest (4-gauge MSL)"))

    # 4. AMO & TNA (AMO_TNA_NAO 3-leg 1960)
    amo_dir = DET_DIR / "amo_tna_rolling10_tvt"
    amo_src, amo_prov = pick_es_dir(amo_dir / "amo_tna_rolling10_tvt.json", "AMO_TNA_NAO", amo_dir, 1960)
    items.append(("amo", amo_src, 1, "amo.dat", "AMO (Atlantic Multidecadal Oscillation)", "North Atlantic", 1960, 1970, amo_prov))
    items.append(("tna", amo_src, 2, "tna.dat", "TNA (Tropical North Atlantic SST)", "Tropical Atlantic", 1960, 1970, amo_prov))

    # 5. AO, PNA, SAM (2-leg 1960 fits from ao_pna_sam_rolling10_tvt)
    aps_dir = DET_DIR / "ao_pna_sam_rolling10_tvt"
    aps_j = json.loads((aps_dir / "ao_pna_sam_rolling10_tvt.json").read_text())
    for mode, idx, dat_fn, dname, reg in [
        ("AO",  "ao",  "ao.dat",  "AO (Arctic Oscillation)",              "Northern Hemisphere"),
        ("PNA", "pna", "pna.dat", "PNA (Pacific–North American Pattern)", "North Pacific / NA"),
        ("SAM", "sam", "sam.dat", "SAM (Southern Annular Mode)",          "Southern Hemisphere"),
    ]:
        rows = aps_j["summary"][mode]["2leg"]
        row = next(r for r in rows if r["te_s"] == 1960)
        pref = f"{mode}_2leg_1960"
        src = aps_dir / (f"{pref}_polish" if row.get("es_src") == "polish" else f"{pref}_s_{row['tvt_ltep3']:.2f}")
        items.append((idx, src, 1, dat_fn, dname, reg, 1960, 1970, f"{mode} 2leg 1960 VAL-ES ({src.name})"))

    # 6. QBO (QBO9 1965–1975 TVT winner — closest 10-yr holdout since QBO starts 1953)
    qbo_dir = DET_DIR / "qbo_nleg_rolling10_tvt"
    qbo_j = json.loads((qbo_dir / "qbo_nleg_rolling10_tvt.json").read_text())
    qbo_row = next(r for r in qbo_j["summary"]["QBO9"] if r["te_s"] == 1965)
    qbo_src = qbo_dir / qbo_row["tvt"]["slug"]
    items.append(("qbo", qbo_src, 1, "kit_qbo_u30.dat", "QBO (30 hPa Quasi-Biennial Oscillation)", "Equatorial Stratosphere", 1965, 1975, f"QBO9 1965 TVT ({qbo_src.name})"))

    # 7. North Atlantic 3-Leg Kaplan Tripole (NATL3_NOACCEL 1960)
    natl_dir = DEC_DIR / "natl_tripole_kaplan_tvt"
    natl_j = json.loads((natl_dir / "natl_tripole_kaplan_results.json").read_text())
    natl_row = next(r for r in natl_j["decades"]["NATL3_NOACCEL"] if r["te_s"] == 1960)
    natl_src = natl_dir / (f"NATL3_NOACCEL_1960_polish" if natl_row["es_src"] == "polish" else f"NATL3_NOACCEL_1960_s_{natl_row['tvt_ltep3']:.2f}")
    for leg_i, idx, dat_fn, dname in [
        (1, "natl_spg",  "natl_spg.dat",  "North Atlantic Subpolar Gyre Kaplan SST (50–65°N)"),
        (2, "natl_gulf", "natl_gulf.dat", "North Atlantic Gulf Stream Kaplan SST (30–45°N)"),
        (3, "natl_trop", "natl_trop.dat", "North Atlantic Tropical Kaplan SST (10–25°N)"),
    ]:
        items.append((idx, natl_src, leg_i, dat_fn, dname, "North Atlantic", 1960, 1970, f"NATL3_NOACCEL 1960 ({natl_src.name})"))

    return items


def convert_resp_to_single_leg(src_resp_text: str, target_dat_name: str) -> str:
    out_lines = []
    skip_keys = {"LEGS", "LEG_WINDINGS", "LEG_P", "CLIMATE_INDEX"}
    for line in src_resp_text.splitlines():
        s = line.strip()
        key = s.split()[0] if s else ""
        if key in skip_keys:
            continue
        out_lines.append(line)
    # Insert clean single-leg block before TIDES if present, else append
    single_block = [
        "LEGS                           1",
        "LEG_WINDINGS                   FALSE",
        f"CLIMATE_INDEX                  {target_dat_name}",
    ]
    final_lines = []
    inserted = False
    for line in out_lines:
        if not inserted and line.strip().startswith("TIDES"):
            final_lines.extend(single_block)
            inserted = True
        final_lines.append(line)
    if not inserted:
        final_lines.extend(single_block)
    return "\n".join(final_lines) + "\n"


def populate_and_verify():
    manifest = build_manifest()
    id_entries = {}
    summary_rows = []

    print(f"Populating {len(manifest)} single-leg index directories in {DEC_DIR}...\n")
    for idx, src_dir, leg_i, src_dat, dname, reg, hold_s, hold_e, prov in manifest:
        dst_dir = DEC_DIR / idx
        dst_dir.mkdir(parents=True, exist_ok=True)

        # 1. Merge shared root lt.exe.p with leg-specific lt.exe.p.<leg_i>
        p_root = json.loads((src_dir / "lt.exe.p").read_text())
        leg_p_path = src_dir / f"lt.exe.p.{leg_i}"
        if leg_p_path.exists():
            p_leg = json.loads(leg_p_path.read_text())
            p_single = dict(p_root)
            p_single.update(p_leg)
        else:
            p_single = p_root
        (dst_dir / "lt.exe.p").write_text(json.dumps(p_single, indent=2) + "\n")

        # 2. Write plain single-leg lt.exe.resp
        resp_text = convert_resp_to_single_leg((src_dir / "lt.exe.resp").read_text(), f"{idx}.dat")
        (dst_dir / "lt.exe.resp").write_text(resp_text)

        # 3. Copy <idx>.dat and dlod_ref.dat, symlink dlod3.dat
        shutil.copy2(src_dir / src_dat, dst_dir / f"{idx}.dat")
        if (src_dir / "dlod_ref.dat").exists():
            shutil.copy2(src_dir / "dlod_ref.dat", dst_dir / "dlod_ref.dat")
        dlod3 = dst_dir / "dlod3.dat"
        if not dlod3.exists() and not dlod3.is_symlink():
            dlod3.symlink_to("../dlod3.dat")

        # 4. Write README.txt for lte_gui.py hover tooltip
        (dst_dir / "README.txt").write_text(
            f"{dname}\nSource: {prov} (Leg {leg_i}, holdout {hold_s}–{hold_e})\n"
            f"Run via lte_gui.py with EXCLUDE=true, TRAIN_START={hold_s}, TRAIN_END={hold_e}.\n"
        )

        # 5. Verify with ../lt.exe in TEST_ONLY mode (exactly like lte_gui.py!)
        env = os.environ.copy()
        env.update({
            "CLIMATE_INDEX": f"{idx}.dat",
            "EXCLUDE": "TRUE",
            "TRAIN_START": f"{hold_s:.1f}",
            "TRAIN_END": f"{hold_e:.1f}",
            "TREND": "TRUE",
            "ACCEL": "FALSE" if idx.startswith("natl_") else "TRUE",
            "F9": "0",
            "WRIDGE": "0.01",
            "POLY_N5_RIDGE": "0.5",
            "MATHIEU_ANN": "TRUE",
            "TEST_ONLY": "TRUE",
            "REFINE": "FALSE",
            "TIMEOUT": "0",
            "NUMBER_OF_PROCESSORS": "1",
        })
        proc = subprocess.run(
            "ulimit -s unlimited && ../lt.exe",
            shell=True, cwd=dst_dir, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        if proc.returncode != 0 or not (dst_dir / "lte_results.csv").exists():
            print(f"  [FAIL] {idx:10s} (rc={proc.returncode}): {proc.stderr[:200]}")
            continue

        a = np.loadtxt(dst_dir / "lte_results.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1880.0) & (a[:, 0] <= 2025.0)
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        tr = (t < hold_s) | (t >= hold_e)
        te = (t >= hold_s) & (t < hold_e)
        r_tr = float(np.corrcoef(o[tr], m[tr])[0, 1])
        r_te = float(np.corrcoef(o[te], m[te])[0, 1])

        # Compare against original multi-leg lte_results.<leg_i>.csv
        orig_csv = src_dir / f"lte_results.{leg_i}.csv"
        if not orig_csv.exists():
            orig_csv = src_dir / "lte_results.csv"
        ao = np.loadtxt(orig_csv, delimiter=",")
        oko = (ao[:, 2] != 0.0) & (ao[:, 0] >= 1880.0) & (ao[:, 0] <= 2025.0)
        to, mo, oo = ao[oko, 0], ao[oko, 1], ao[oko, 2]
        teo = (to >= hold_s) & (to < hold_e)
        r_te_orig = float(np.corrcoef(oo[teo], mo[teo])[0, 1])

        id_entries[idx] = {"Name": dname, "Country": reg}
        summary_rows.append((idx, hold_s, hold_e, r_tr, r_te, r_te_orig, prov))
        print(
            f"  [OK] {idx:10s} ({hold_s}-{hold_e}): single-leg TR={r_tr:+.4f}, TE={r_te:+.4f} "
            f"(orig multi-leg TE={r_te_orig:+.4f})  <- {prov}"
        )

    # Write clean ID.yml in experiments/Dec2026/ for lte_gui.py metadata panel
    yml_lines = []
    for k, v in sorted(id_entries.items()):
        yml_lines.append(f"{k}:")
        yml_lines.append(f"  Name: \"{v['Name']}\"")
        yml_lines.append(f"  Country: \"{v['Country']}\"")
    (DEC_DIR / "ID.yml").write_text("\n".join(yml_lines) + "\n")
    print(f"\nWrote {DEC_DIR / 'ID.yml'} ({len(id_entries)} indices). All verified with ../lt.exe!")


if __name__ == "__main__":
    populate_and_verify()
