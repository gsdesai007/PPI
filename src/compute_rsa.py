"""Relative solvent accessibility (RSA) for every residue of the 422 DeepPPISP proteins.

The DeepPPISP pickles carry DSSP *secondary structure only* (9 one-hot columns, every row sums to 1),
so RSA — the feature that lifted the reference paper's MCC from 0.152 to 0.238 (Kulkarni et al. 2025,
Table 2) — is not in the data and has to be computed from structure.

Method
  1. Download the mmCIF entry for each PDB id (data/pdb/<id>.cif.gz, src/compute_rsa.py --download).
  2. Keep only the chains named in the protein id (`1e4k_AB` -> chains A and B, `2WD5A` -> chain A)
     and only standard amino-acid residues (MSE is read as MET).
  3. Compute per-residue SASA with Shrake-Rupley over THOSE CHAINS ALONE, i.e. the unbound form.
     This matters: computing SASA on the whole crystal complex would bury exactly the interface
     residues that are the prediction target, which would leak the labels into the feature.
  4. RSA = SASA / maxASA, with the Tien et al. (2013) *theoretical* maximum per amino acid.
  5. Align the structure's residue sequence to the DeepPPISP sequence (global alignment) and copy RSA
     onto the matching positions. Residues with no structural counterpart (disordered, unresolved) get
     rsa = 0 and rsa_missing = 1, mirroring how the project already handles missing DSSP rows.

Output: data/processed/rsa.parquet (protein_id, position, rsa, rsa_missing) row-aligned with
residues.parquet when merged on (protein_id, position), plus results/rsa_audit.json.

Usage:
  python -X utf8 src/compute_rsa.py --download     # fetch mmCIF files (223 entries, ~38 MB)
  python -X utf8 src/compute_rsa.py                # compute RSA
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.Polypeptide import protein_letters_3to1
from Bio.PDB.SASA import ShrakeRupley

root = Path(__file__).resolve().parents[1]
PDB_DIR = root / "data" / "pdb"

# Tien et al. 2013 (PLoS ONE 8:e80635) theoretical maximum accessible surface area, A^2.
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0, "E": 223.0, "Q": 225.0,
    "G": 104.0, "H": 224.0, "I": 197.0, "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0,
    "P": 159.0, "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}
THREE_TO_ONE = {k.upper(): v for k, v in protein_letters_3to1.items()}
THREE_TO_ONE["MSE"] = "M"          # selenomethionine, common in these entries


def parse_protein_id(pid: str) -> tuple[str, list[str]]:
    """'1e4k_AB' -> ('1e4k', ['A','B']);  '2WD5A' -> ('2WD5', ['A'])."""
    if "_" in pid:
        a, b = pid.split("_", 1)
        return a, list(b)
    return pid[:4], list(pid[4:])


def download(ids: list[str], workers: int = 8) -> list[str]:
    PDB_DIR.mkdir(parents=True, exist_ok=True)

    def one(i: str):
        f = PDB_DIR / f"{i}.cif.gz"
        if f.exists() and f.stat().st_size > 1000:
            return None
        try:
            urllib.request.urlretrieve(f"https://files.rcsb.org/download/{i.upper()}.cif.gz", f)
            return None
        except Exception as e:                                    # noqa: BLE001
            return f"{i}: {e}"

    with ThreadPoolExecutor(workers) as ex:
        return [e for e in ex.map(one, ids) if e]


def chain_sasa(pdb_id: str, chains: list[str]) -> dict[str, list[tuple[str, float]]]:
    """{chain: [(one_letter_aa, sasa), ...]} for the given chains computed TOGETHER, in isolation
    from the rest of the entry (unbound form)."""
    path = PDB_DIR / f"{pdb_id.lower()}.cif.gz"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with gzip.open(path, "rt") as fh:
            structure = MMCIFParser(QUIET=True).get_structure(pdb_id, fh)
    model = next(structure.get_models())

    # Drop every chain not named in the protein id, and every non-amino-acid residue (water, ligands,
    # nucleic acids), so Shrake-Rupley sees only the chains of interest.
    wanted = set(chains)
    for ch in list(model):
        if ch.id not in wanted:
            model.detach_child(ch.id)
            continue
        for r in list(ch):
            if r.get_resname().upper() not in THREE_TO_ONE:
                ch.detach_child(r.id)
    if not len(model):
        raise ValueError(f"{pdb_id}: none of the chains {chains} found")

    ShrakeRupley(probe_radius=1.40, n_points=100).compute(model, level="R")
    out = {}
    for ch in model:
        out[ch.id] = [(THREE_TO_ONE[r.get_resname().upper()], float(r.sasa)) for r in ch]
    return out


def _aligner() -> PairwiseAligner:
    al = PairwiseAligner()
    al.mode = "global"
    al.match_score, al.mismatch_score = 1.0, -1.0
    al.open_gap_score, al.extend_gap_score = -10.0, -0.5
    al.target_end_gap_score = al.query_end_gap_score = 0.0      # free end gaps
    return al


def map_rsa(seq: str, struct_seq: str, struct_rsa: np.ndarray, al: PairwiseAligner):
    """Align the DeepPPISP sequence (target) to the structure sequence (query) and copy RSA across.

    Returns (rsa, missing, n_mapped, identity_over_mapped)."""
    n = len(seq)
    rsa = np.zeros(n, dtype=np.float32)
    missing = np.ones(n, dtype=np.int8)
    if not struct_seq:
        return rsa, missing, 0, 0.0
    aln = al.align(seq, struct_seq)[0]
    same = 0
    for (ts, te), (qs, qe) in zip(*aln.aligned):
        k = te - ts
        rsa[ts:te] = struct_rsa[qs:qe]
        missing[ts:te] = 0
        same += sum(seq[ts + i] == struct_seq[qs + i] for i in range(k))
    n_mapped = int((missing == 0).sum())
    return rsa, missing, n_mapped, (same / n_mapped if n_mapped else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="fetch the mmCIF files first")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    res = pd.read_parquet(root / "data" / "processed" / "residues.parquet",
                          columns=["protein_id", "position", "aa"])
    pids = list(dict.fromkeys(res["protein_id"]))
    if a.limit:
        pids = pids[: a.limit]

    if a.download:
        errs = download(sorted({parse_protein_id(p)[0].lower() for p in pids}))
        print(f"downloaded; {len(errs)} errors" + (f": {errs[:5]}" if errs else ""))

    seq_of = {p: "".join(g["aa"]) for p, g in res.groupby("protein_id", sort=False)}
    al = _aligner()
    frames, rows, t0 = [], [], time.time()
    for i, pid in enumerate(pids):
        pdb_id, chains = parse_protein_id(pid)
        seq = seq_of[pid]
        try:
            per_chain = chain_sasa(pdb_id, chains)
            # chain order as written in the protein id; chains absent from the entry are skipped
            sseq = "".join(x[0] for c in chains for x in per_chain.get(c, []))
            srsa = np.array([x[1] / MAX_ASA[x[0]] for c in chains for x in per_chain.get(c, [])],
                            dtype=np.float32)
            err = ""
        except Exception as e:                                     # noqa: BLE001
            sseq, srsa, err = "", np.zeros(0, np.float32), str(e)[:120]
        rsa, missing, n_mapped, ident = map_rsa(seq, sseq, srsa, al)
        frames.append(pd.DataFrame({"protein_id": pid, "position": np.arange(len(seq), dtype=np.int32),
                                    "rsa": rsa, "rsa_missing": missing}))
        rows.append({"protein_id": pid, "pdb_id": pdb_id, "chains": "".join(chains), "length": len(seq),
                     "struct_residues": len(sseq), "mapped": n_mapped,
                     "coverage": round(n_mapped / len(seq), 4), "identity": round(ident, 4), "error": err})
        if (i + 1) % 50 == 0 or i + 1 == len(pids):
            print(f"{i+1}/{len(pids)} proteins  {time.time()-t0:.0f}s", flush=True)

    rsa_df = pd.concat(frames, ignore_index=True)
    per_prot = pd.DataFrame(rows)
    out = root / "data" / "processed"
    rsa_df.to_parquet(out / "rsa.parquet", index=False)
    per_prot.to_csv(root / "results" / "rsa_per_protein.csv", index=False)

    ok = rsa_df["rsa_missing"] == 0
    audit = {
        "n_proteins": len(per_prot),
        "n_residues": int(len(rsa_df)),
        "residues_with_rsa": int(ok.sum()),
        "residue_coverage": round(float(ok.mean()), 4),
        "proteins_full_coverage": int((per_prot["coverage"] == 1).sum()),
        "proteins_coverage_below_0.9": int((per_prot["coverage"] < 0.9).sum()),
        "proteins_failed": int((per_prot["error"] != "").sum()),
        "failures": per_prot.loc[per_prot["error"] != "", ["protein_id", "error"]].to_dict("records")[:20],
        "worst_coverage": per_prot.nsmallest(10, "coverage")[["protein_id", "coverage", "identity"]].to_dict("records"),
        "mean_identity_over_mapped": round(float(per_prot["identity"].mean()), 4),
        "proteins_identity_below_0.95": int((per_prot["identity"] < 0.95).sum()),
        "rsa_mean": round(float(rsa_df.loc[ok, "rsa"].mean()), 4),
        "rsa_quantiles": {q: round(float(rsa_df.loc[ok, "rsa"].quantile(q)), 4) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "rsa_over_1": int((rsa_df.loc[ok, "rsa"] > 1).sum()),
        "seconds": round(time.time() - t0, 1),
    }
    (root / "results" / "rsa_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    print(f"\nwrote {out / 'rsa.parquet'} ({len(rsa_df):,} rows)")


if __name__ == "__main__":
    main()
