# 01 — Data Pipeline (loading protein sequences, no DL knowledge assumed)

## What it is, in plain English
Your raw data is a collection of proteins. Each protein has:
- A **sequence**: a string of amino-acid letters, e.g. `MKTAYIAKQR...`
- A **label string**: one letter per residue (`H`, `E`, or `C`), same length as the sequence

Example:
```
sequence: MKTAYIAKQR
labels  : CCEEECHCCC
```
Position 1 (`M`) → label `C` (coil), position 2 (`K`) → label `C`, position 3 (`T`) → label `E` (strand), etc.

## Steps you need to build
1. **Download a benchmark dataset.** Standard ones: CB513, TS115, CASP12. Check which one you can download; note how many proteins it has.
2. **Parse the files.** Read the sequence and its matching label string for each protein.
3. **Turn letters into numbers.** Neural networks can't read letters. Create a lookup:
   - `A` → 0, `R` → 1, `N` → 2, ... (20 amino acids)
   - Add a `<PAD>` token = 20 (used to make all sequences the same length)
   - Add an `<UNK>` token = 21 (for any unexpected letter)
4. **Split into train / validation / test.** Split **by protein**, not by residue. If protein "P123" is in training, it must not appear in validation or test. Otherwise your accuracy will look artificially high (data leakage).
5. **Build a PyTorch Dataset / DataLoader.** This is PyTorch's standard way to feed data to a model in batches. We'll explain batches in module 03; for now just know it returns `(sequence_numbers, label_numbers, mask)` where the mask tells the model which positions are real vs. padding.

## Expected deliverables (files to create)
Create `src/data.py` with:
- `AA_TO_IDX` — dict mapping each of the 20 amino acids to 0–19, plus `<PAD>`=20 and `<UNK>`=21
- `IDX_TO_AA` — the reverse dict
- `load_cb513(path)` → list of `(sequence_string, label_string)`
- `encode_sequence(seq)` → list of integers (using `AA_TO_IDX`)
- `encode_labels(label_str)` → list of integers (`H`=0, `E`=1, `C`=2)
- `train_val_test_split(proteins, seed=42)` → three lists of proteins (80/10/10) split by protein ID
- `ProteinSSDataset(torch.utils.data.Dataset)`
  - `__len__` → number of proteins
  - `__getitem__(i)` → returns `(x_tensor, y_tensor, mask_tensor)` for protein `i`

Create a notebook/script `check_data.py` (or a Jupyter notebook) that:
- Prints: number of proteins, total number of residues, count of H/E/C labels
- Shows one example: sequence, label string, and the encoded integer versions
- Verifies that no protein appears in more than one split

## Beginner notes
- A **protein** is one training example. A **residue** is one position within that example. You predict per-residue, but you split by protein.
- **Padding**: proteins have different lengths. To process them together, you pad shorter ones with `<PAD>` and use a `mask` so the model ignores padded positions.
- PyTorch `Dataset`/`DataLoader` might feel new; think of `Dataset` as a list you can index, and `DataLoader` as something that hands you batches of that list.

## References
- PyTorch data tutorial (read the "Dataset" and "DataLoader" parts): https://pytorch.org/tutorials/beginner/basics/data_tutorial.html
- Biopython SeqIO (for reading FASTA/sequence files): https://biopython.org/wiki/SeqIO
- scikit-learn `train_test_split` (to see how splitting works conceptually): https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
- For splitting by group (protein ID), search "scikit-learn GroupShuffleSplit"
