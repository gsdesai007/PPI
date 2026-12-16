"""Merge every residue-labelled PPI dataset in the project into ONE table.

Sources
  deepppisp  : the project's own 422 chains (data_cache pickles)                 [3-part, int-encoded]
  ispred     : ISPRED-seq training set + 4 blind test sets (.o)                  [3-line: >id / seq / labels]
  graphppis  : GraphPPIS Train_335, Test_60, Test_315, UBtest_31 (.fa)           [3-line]
  sppider    : SPPIDER-seq receptor + peptide annotations (.txt)                 [4-line, '-' = unresolved]

Output (one row per chain/entry):
  dataset, subset, entry_id, id_type, length, n_pos, pos_rate, seq_sha1, sequence, labels
plus duplicate bookkeeping:
  dup_group        : index shared by every entry with an identical sequence
  dup_n            : how many entries share that sequence
  in_deepppisp     : this exact sequence also appears in the project's 422
  overlaps_test70  : this exact sequence is one of the 70 held-out test chains
  is_representative: True for exactly one entry per dup_group (the DeepPPISP copy when there is one)

Nothing is dropped and no sequence is altered. SPPIDER labels are taken on the PDB-resolved
sequence (unresolved '-' positions are removed from both strings together) so that
len(sequence) == len(labels) for every row in the output.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import pickle
import sys
import tarfile
import zipfile
from pathlib import Path

import pandas as pd

AA = "ACDEFGHIKLMNPQRSTVWY"
ROWS: list[dict] = []
NOTES: list[str] = []


def add(dataset, subset, entry_id, id_type, seq, lab):
    if len(seq) != len(lab):
        NOTES.append(f"length mismatch skipped: {dataset}/{subset}/{entry_id} {len(seq)} vs {len(lab)}")
        return
    if not seq:
        NOTES.append(f"empty entry skipped: {dataset}/{subset}/{entry_id}")
        return
    ROWS.append(
        dict(
            dataset=dataset,
            subset=subset,
            entry_id=entry_id,
            id_type=id_type,
            length=len(seq),
            n_pos=lab.count("1"),
            seq_sha1=hashlib.sha1(seq.encode()).hexdigest(),
            sequence=seq,
            labels=lab,
        )
    )


def read_triplets(text, dataset, subset, id_type):
    """3-line records: >id / sequence / 0-1 label string."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    i = 0
    while i < len(lines):
        if not lines[i].startswith(">"):
            NOTES.append(f"unexpected line in {dataset}/{subset}: {lines[i][:40]!r}")
            i += 1
            continue
        add(dataset, subset, lines[i][1:].strip(), id_type, lines[i + 1], lines[i + 2])
        i += 3


def read_sppider(text, subset):
    """4-line records: >id / full UniProt seq / PDB-aligned seq ('-' gaps) / labels."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    i = 0
    while i < len(lines):
        if not lines[i].startswith(">"):
            i += 1
            continue
        name, pdb_seq, lab = lines[i][1:].strip(), lines[i + 2], lines[i + 3]
        i += 4
        if len(pdb_seq) != len(lab):
            NOTES.append(f"sppider/{subset}/{name}: aligned seq {len(pdb_seq)} vs labels {len(lab)}")
            continue
        keep = [(c, l) for c, l in zip(pdb_seq, lab) if c != "-"]
        add("sppider", subset, name, "pdb_chain|uniprot|pair", "".join(c for c, _ in keep), "".join(l for _, l in keep))


def main(ext: Path, cache: Path, out_dir: Path):
    # --- the project's own 422 -------------------------------------------------
    sys.path.insert(0, str(Path(__file__).parent))
    idx_rows = pickle.load(open(cache / "all_dset_list.pkl", "rb"))
    train_i = set(pickle.load(open(cache / "training_list.pkl", "rb")))
    test_i = set(pickle.load(open(cache / "testing_list.pkl", "rb")))
    meta: dict[int, dict] = {}
    for n, row in enumerate(idx_rows):
        _, id_idx, _pos, dset, pid, _len = row
        m = meta.setdefault(int(id_idx), dict(dset=dset, pid=pid, train=False, test=False))
        if n in train_i:
            m["train"] = True
        if n in test_i:
            m["test"] = True

    g = 0
    for key, name in [("dset186", "Dset_186"), ("dset164", "PDBset_164"), ("dset72", "Dset_72")]:
        seqs = pickle.load(open(cache / f"{key}_sequence_data.pkl", "rb"))
        labs = pickle.load(open(cache / f"{key}_label.pkl", "rb"))
        for s, l in zip(seqs, labs):
            m = meta.get(g, {})
            split = "test" if m.get("test") else ("train" if m.get("train") else "unassigned")
            add(
                "deepppisp",
                f"{name}/{split}",
                m.get("pid", f"idx{g}"),
                "pdb_chain",
                "".join(AA[i] for i in s),
                "".join(str(int(v)) for v in l),
            )
            g += 1

    # --- ISPRED-seq ------------------------------------------------------------
    read_triplets((ext / "ispred_seq/ISPRED_Training_Set.o").read_text(), "ispred", "Training_Set", "uniprot")
    with tarfile.open(ext / "ispred_seq/ISPRED_Blind_Test_Sets.tar.gz") as t:
        for mem in t.getmembers():
            if mem.isfile() and mem.name.endswith(".o"):
                f = t.extractfile(mem)
                read_triplets(f.read().decode(), "ispred", Path(mem.name).stem, "uniprot")

    # --- GraphPPIS -------------------------------------------------------------
    with zipfile.ZipFile(ext / "graphppis/GraphPPIS-master.zip") as z:
        for nm in z.namelist():
            if nm.endswith(".fa") and "/Dataset/" in nm:
                read_triplets(z.read(nm).decode(), "graphppis", Path(nm).stem, "pdb_chain")

    # --- SPPIDER-seq -----------------------------------------------------------
    for nm, subset in [("rec_ppint.pdb2uniprot.txt", "receptor"), ("pep_ppint.pdb2uniprot.txt", "peptide")]:
        read_sppider((ext / "sppider_seq" / nm).read_text(), subset)

    # --- one table, duplicates resolved ----------------------------------------
    df = pd.DataFrame(ROWS)
    df["pos_rate"] = (df.n_pos / df.length).round(6)

    counts = df.seq_sha1.value_counts()
    df["dup_n"] = df.seq_sha1.map(counts)
    order = {h: i for i, h in enumerate(sorted(counts.index))}
    df["dup_group"] = df.seq_sha1.map(order)

    deep = set(df.loc[df.dataset == "deepppisp", "seq_sha1"])
    test70 = set(df.loc[df.subset.str.endswith("/test") & (df.dataset == "deepppisp"), "seq_sha1"])
    df["in_deepppisp"] = df.seq_sha1.isin(deep)
    df["overlaps_test70"] = df.seq_sha1.isin(test70)

    # one representative per identical sequence, preferring the project's own copy
    rank = df.dataset.map({"deepppisp": 0, "graphppis": 1, "ispred": 2, "sppider": 3}).fillna(9)
    df = df.assign(_r=rank).sort_values(["dup_group", "_r", "dataset", "subset", "entry_id"])
    df["is_representative"] = ~df.duplicated("dup_group")
    df = df.drop(columns="_r").reset_index(drop=True)

    cols = [
        "dataset", "subset", "entry_id", "id_type", "length", "n_pos", "pos_rate",
        "dup_group", "dup_n", "in_deepppisp", "overlaps_test70", "is_representative",
        "seq_sha1", "sequence", "labels",
    ]
    df = df[cols]

    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / "ppi_all_datasets.csv.gz", "wt", newline="") as f:
        df.to_csv(f, index=False)
    df.drop(columns=["sequence", "labels"]).to_csv(out_dir / "ppi_all_datasets_index.csv", index=False)

    rep = df[df.is_representative]
    summary = dict(
        entries=int(len(df)),
        unique_sequences=int(df.dup_group.nunique()),
        residues=int(df.length.sum()),
        unique_residues=int(rep.length.sum()),
        binding_residues_unique=int(rep.n_pos.sum()),
        pos_rate_unique=round(float(rep.n_pos.sum() / rep.length.sum()), 4),
        external_entries_matching_deepppisp=int(((df.dataset != "deepppisp") & df.in_deepppisp).sum()),
        external_entries_matching_test70=int(((df.dataset != "deepppisp") & df.overlaps_test70).sum()),
        per_source={
            f"{d}/{s}": dict(
                entries=int(len(x)),
                residues=int(x.length.sum()),
                binding=int(x.n_pos.sum()),
                pos_rate=round(float(x.n_pos.sum() / x.length.sum()), 4),
                median_length=int(x.length.median()),
                dup_of_deepppisp=int(x.in_deepppisp.sum()) if d != "deepppisp" else None,
            )
            for (d, s), x in df.groupby(["dataset", "subset"], sort=False)
        },
        notes=NOTES[:50],
        n_notes=len(NOTES),
    )
    (out_dir / "ppi_all_datasets_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_source"}, indent=2))
    for k, v in summary["per_source"].items():
        print(f"{k:34s} {v['entries']:6d} entries {v['residues']:9d} res  pos {v['pos_rate']:.3f}  dupDeep {v['dup_of_deepppisp']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
