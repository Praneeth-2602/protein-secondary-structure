# 09 — Evaluation (Q3 accuracy, per-class, confusion matrix, gentle)

## What it is, in plain English
How you know your model actually works:
- **Q3 accuracy**: fraction of residues predicted correctly (H/E/C). This is your headline number.
- **Per-class accuracy / confusion matrix**: shows how well you get each class. Strands (E) are usually hardest because they depend on long-range pairing — you need to see this, not just overall Q3.
- **Majority-class baseline**: if you predict "coil" for every residue, what Q3 do you get? Your model must beat this.

## Why it matters
A model can look good by predicting "coil" everywhere (coil is usually the most common class). Per-class metrics expose that. Your report should show Q3 + confusion matrix at minimum.

## Expected deliverables (files to create)
Create `src/evaluate.py`:
- `q3_accuracy(y_true, y_pred)` → overall accuracy (fraction correct)
- `per_class_accuracy(y_true, y_pred)` → dict with accuracy for H, E, C
- `confusion_matrix(y_true, y_pred)` → 3×3 matrix (use scikit-learn); rows=true class, columns=predicted class
- `sov_score(y_true, y_pred)` → optional segment-level score (stretch goal)
- `mask_padding(...)` helper → ignore `<PAD>` positions when computing metrics

Create `check_evaluate.py` (or notebook) that:
- Prints Q3, per-class accuracy, and the confusion matrix for your best model on the test set
- Prints the "predict coil everywhere" baseline Q3 so you can show improvement

## Beginner notes
- Q3 = (correct residue predictions) / (total real residues). Mask out padding before computing.
- Confusion matrix diagonal = correct predictions. Off-diagonal = confusions (e.g., E predicted as C).

## References
- scikit-learn `confusion_matrix` and `classification_report`: https://scikit-learn.org/stable/modules/model_evaluation.html
- Q3 / SOV definitions: search "Q3 accuracy protein secondary structure SOV score"
- Majority-class baseline = your "floor"; always report it.
