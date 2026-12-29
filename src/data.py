"""
Data pipeline for protein secondary structure prediction.

Turns raw amino-acid sequences and H/E/C labels into integers, splits
proteins into train / validation / test (by protein, never by residue),
and wraps everything in a PyTorch Dataset.

Modules in this file:
    encode_sequence   -> string  -> list of ints
    encode_labels     -> string  -> list of ints
    load_cb513        -> CSV path-> list of (seq, labels)
    train_val_test_split -> list of proteins -> (train, val, test)
    ProteinSSDataset  -> PyTorch Dataset returning (x, y, mask) tensors
"""

import csv
import random
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


# ===========================================================================
# GIVEN: lookup tables (you do not need to change these)
# ===========================================================================
AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
AA_TO_IDX["<PAD>"] = 20   # padding token for variable-length sequences
AA_TO_IDX["<UNK>"] = 21   # unknown token (e.g. 'X', 'Z', 'B')
IDX_TO_AA = {i: aa for aa, i in AA_TO_IDX.items()}

LABEL_TO_IDX = {"H": 0, "E": 1, "C": 2}   # helix / strand / coil
IDX_TO_LABEL = {i: lab for lab, i in LABEL_TO_IDX.items()}

NUM_AMINO_ACIDS = len(AA_TO_IDX)   # 22  (20 aa + PAD + UNK)
NUM_CLASSES = 3                    # H, E, C


# ===========================================================================
# ASSIGNMENT 1: encode_sequence
# ===========================================================================
# GOAL: Convert an amino-acid string into a list of integer IDs.
#
#   - Standard amino acids (A, R, N, ...) map to 0..19 via AA_TO_IDX.
#   - Any other letter (e.g. 'X', 'Z', 'B', lowercase) maps to
#     AA_TO_IDX["<UNK>"] (= 21).
#
# EXAMPLE:
#   AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"  # M=12, K=11, T=16, A=0, Y=18
#   >>> encode_sequence("MKTAY")
#   [12, 11, 16, 0, 18]
#   >>> encode_sequence("mktx")      # lowercase + unknown 'X'
#   [12, 11, 16, 21]
#
# HINTS:
#   1. Call seq.upper() so lowercase letters are handled.
#   2. Use dict.get(key, default) where default = AA_TO_IDX["<UNK>"].
#   3. A list comprehension over the characters is the cleanest approach.
#
# ASSIGNMENT: write the function body between the markers below.
# ===========================================================================

def encode_sequence(seq: str) -> List[int]:
    # ### START CODE HERE (ASSIGNMENT 1) ###
    seq = seq.upper()
    seq = [AA_TO_IDX.get(aa, AA_TO_IDX["<UNK>"]) for aa in seq]
    return seq
    # ### END CODE HERE ###


# ===========================================================================
# ASSIGNMENT 2: encode_labels
# ===========================================================================
# GOAL: Convert a label string (e.g. "CCEECHCCC") into a list of integer IDs.
#
#   - 'H' -> 0, 'E' -> 1, 'C' -> 2  (via LABEL_TO_IDX)
#   - Any unknown label character maps to LABEL_TO_IDX["C"] (= 2).
#
# EXAMPLE:
#   >>> encode_labels("CCEEC")
#   [2, 2, 1, 1, 2]
#   >>> encode_labels("HECX")        # 'X' is unknown -> maps to C (2)
#   [0, 1, 2, 2]
#
# HINTS:
#   1. Use label_str.upper() to normalize case.
#   2. Use dict.get(key, LABEL_TO_IDX["C"]) for the unknown -> C fallback.
#   3. List comprehension over characters.
#
# ASSIGNMENT: write the function body between the markers below.
# ===========================================================================

def encode_labels(label_str: str) -> List[int]:
    # ### START CODE HERE (ASSIGNMENT 2) ###
    label_str = label_str.upper()
    label_str = [LABEL_TO_IDX.get(lab, LABEL_TO_IDX["C"]) for lab in label_str]
    return torch.tensor(label_str, dtype=torch.long).tolist()
    # ### END CODE HERE ###


# ===========================================================================
# ASSIGNMENT 3: load_cb513
# ===========================================================================
# GOAL: Load a CB513 / TS115 / CASP12-style CSV file and return a list of
#       (sequence_string, label_string) tuples.
#
#   Expected CSV columns:  seq, sst3, sst8
#   - 'seq'   : amino-acid sequence (may contain 'X' -> <UNK>)
#   - 'sst3'  : 3-class secondary-structure labels (H / E / C)
#   - 'sst8'  : 8-class labels (ignored for Q3)
#
#   Only 'seq' and 'sst3' are needed. Skip any row where the sequence and
#   label lengths differ (malformed data).
#
# EXAMPLE (conceptual, using your downloaded CB513 CSV):
#   >>> proteins = load_cb513("data/test_secondary_structure_cb513.csv")
#   >>> len(proteins) > 0
#   True
#   >>> proteins[0][0][:10], proteins[0][1][:10]   # first 10 residues
#   ('MNIFEMLRI', 'CCHHHHHHHH')
#
# HINTS:
#   1. Open the file with csv.DictReader(path) — each row is a dict.
#   2. Read row["seq"] and row["sst3"].
#   3. Guard: if len(seq) != len(labels), continue (skip the row).
#   4. Append (seq, labels) to a list and return it.
#
# ASSIGNMENT: implement the CSV parser between the markers below.
# ===========================================================================

def load_cb513(path: str) -> List[Tuple[str, str]]:
    proteins: List[Tuple[str, str]] = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            seq = row["seq"].strip()
            labels = row["sst3"].strip()
            if len(seq) != len(labels):
                continue
            proteins.append((seq, labels))
    return proteins  # raw strings — matches type hint
    # ### END CODE HERE ###


# ===========================================================================
# ASSIGNMENT 4: train_val_test_split
# ===========================================================================
# GOAL: Split a list of proteins into train / validation / test sets.
#
#   CRITICAL: split BY PROTEIN, not by residue. If the same protein appears
#   in both train and test, the model can memorize it and your Q3 will be
#   artificially high (data leakage).
#
#   Default split: 80% train, 10% validation, 10% test.
#
# EXAMPLE:
#   >>> proteins = [("P%d" % i, "H" * i) for i in range(1, 101)]
#   >>> train, val, test = train_val_test_split(proteins, seed=42)
#   >>> len(train) + len(val) + len(test) == len(proteins)
#   True
#
# HINTS:
#   1. Shuffle a copy of the list using random.Random(seed) for reproducibility.
#   2. Compute n_train = int(0.8 * n), n_val = int(0.1 * n).
#   3. Slice: train = shuffled[:n_train], etc.
#   4. Return three lists.
#
# ASSIGNMENT: implement the split between the markers below.
# ===========================================================================

def train_val_test_split(
    proteins: List[Tuple[str, str]], seed: int = 42
) -> Tuple[
    List[Tuple[str, str]],
    List[Tuple[str, str]],
    List[Tuple[str, str]],
]:
    # ### START CODE HERE (ASSIGNMENT 4) ###
    rng = random.Random(seed)
    shuffled = proteins[:]    
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)

    train = shuffled[:n_train]
    val = shuffled[n_train : n_train + n_val]
    test = shuffled[n_train + n_val :]
    return train, val, test
    # ### END CODE HERE ###


# ===========================================================================
# ASSIGNMENT 5: ProteinSSDataset (PyTorch Dataset)
# ===========================================================================
# GOAL: A PyTorch Dataset that, for each protein, returns:
#
#       x_tensor     : (L,)  int64  — amino-acid IDs (padded to max_len)
#       y_tensor     : (L,)  int64  — label IDs (padded)
#       mask_tensor  : (L,) float32 — 1.0 for real residues, 0.0 for padding
#
#   Sequences longer than max_len are truncated; shorter ones are right-padded
#   with <PAD> (20) for x and label "C" (2) for y.
#
# EXAMPLE:
#   >>> ds = ProteinSSDataset([("MKTAY", "CCEEC")], max_len=8)
#   >>> x, y, mask = ds[0]
#   >>> x.tolist()
#   [12, 11, 16, 0, 18, 20, 20, 20]   # 5 real + 3 padding
#   >>> mask.tolist()
#   [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
#
# HINTS:
#   1. In __init__, loop over proteins, encode seq + labels, pad/truncate to
#      max_len, build a mask list (1.0 real, 0.0 pad), and store as tensors.
#   2. __len__ returns the number of stored samples.
#   3. __getitem__(idx) returns the precomputed (x, y, mask) tuple.
#
# ASSIGNMENT: implement __init__, __len__, and __getitem__ below.
# ===========================================================================

class ProteinSSDataset(Dataset):
    def __init__(self, proteins: List[Tuple[str, str]], max_len: int = 512):
        self.samples = []
        for seq, label_str in proteins:
            # ### START CODE HERE (ASSIGNMENT 5a) ###
            x = encode_sequence(seq)
            y = encode_labels(label_str)
            L = min(len(x), max_len)
            x = x[:L] + [AA_TO_IDX["<PAD>"]] * (max_len - L)
            y = y[:L] + [LABEL_TO_IDX["C"]] * (max_len - L)
            mask = [1.0] * L + [0.0] * (max_len - L)
            # ### END CODE HERE ###
            self.samples.append(
                (
                    torch.tensor(x, dtype=torch.long),
                    torch.tensor(y, dtype=torch.long),
                    torch.tensor(mask, dtype=torch.float),
                )
            )

    def __len__(self) -> int:
        # ### START CODE HERE (ASSIGNMENT 5b) ###
        return len(self.samples)
        # ### END CODE HERE ###

    def __getitem__(self, idx: int):
        # ### START CODE HERE (ASSIGNMENT 5c) ###
        x, y, mask = self.samples[idx]
        return x, y, mask
        # ### END CODE HERE ###


# ===========================================================================
# UNIT CHECKS  (run these to verify your implementation)
# ===========================================================================
if __name__ == "__main__":
    # encode_sequence
    assert encode_sequence("MKTAY") == [12, 11, 16, 0, 18]
    assert encode_sequence("MKTX") == [12, 11, 16, 21]   # X -> <UNK>
    # encode_labels
    assert encode_labels("CCEEC") == [2, 2, 1, 1, 2]
    assert encode_labels("HECX") == [0, 1, 2, 2]         # X -> C
    # train_val_test_split
    proteins = [("P%d" % i, "H" * i) for i in range(1, 101)]
    tr, va, te = train_val_test_split(proteins, seed=42)
    assert len(tr) + len(va) + len(te) == 100
    assert len(tr) == 80 and len(va) == 10 and len(te) == 10
    # ProteinSSDataset
    ds = ProteinSSDataset([("MKTAY", "CCEEC")], max_len=8)
    x, y, mask = ds[0]
    assert x.tolist() == [12, 11, 16, 0, 18, 20, 20, 20]
    assert mask.tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    assert len(ds) == 1
    print("All unit checks passed.")
