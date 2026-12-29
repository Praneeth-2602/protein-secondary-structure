"""
Training utilities: train one epoch, evaluate, early stopping.

Works with models that return per-residue logits of shape (B, num_classes, L)
or (B, L, num_classes). Models that additionally return attention weights
(e.g. CNNBiLSTMAttn) are handled automatically.

See docs/03-mlp-baseline.md through docs/10-regularization-and-experiments.md.
"""

import numpy as np
import torch


def forward_model(model, x_batch: torch.Tensor):
    """
    Run forward pass, handling models that return (logits, weights) or just
    logits. Returns (logits, attention_weights_or_None).
    """
    out = model(x_batch)
    if isinstance(out, tuple):
        return out[0], out[1]
    return out, None


def masked_cross_entropy(logits, targets, mask, criterion):
    """
    Cross-entropy loss ignoring padding positions.

    logits : (B, num_classes, L) or (B, L, num_classes)
    targets: (B, L) integer label IDs
    mask   : (B, L) 1.0 for real residue, 0.0 for padding
    """
    # Normalize logits to (B, num_classes, L).
    if logits.dim() == 3 and logits.shape[1] == mask.shape[1] and logits.shape[-1] != mask.shape[1]:
        logits = logits.transpose(1, 2)  # (B, L, C) -> (B, C, L)
    B, C, L = logits.shape
    logits_flat = logits.transpose(1, 2).reshape(-1, C)  # (B*L, C)
    targets_flat = targets.reshape(-1)  # (B*L,)
    mask_flat = mask.reshape(-1).float()  # (B*L,)

    loss = criterion(logits_flat, targets_flat)  # (B*L,)
    loss = loss * mask_flat
    return loss.sum() / mask_flat.sum().clamp(min=1)


def train_one_epoch(model, loader, optimizer, criterion, device="cpu"):
    """
    Train the model for one epoch over the DataLoader.

    Returns average loss.
    """
    model.train()
    total_loss = 0.0
    n_batches = 0
    for x_batch, y_batch, mask_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        mask_batch = mask_batch.to(device)

        optimizer.zero_grad()
        logits, _ = forward_model(model, x_batch)
        loss = masked_cross_entropy(logits, y_batch, mask_batch, criterion)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def evaluate(model, loader, criterion, device="cpu"):
    """
    Evaluate the model on a DataLoader.

    Returns (average loss, Q3 accuracy).
    """
    from .evaluate import q3_accuracy

    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for x_batch, y_batch, mask_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            mask_batch = mask_batch.to(device)

            logits, _ = forward_model(model, x_batch)
            loss = masked_cross_entropy(logits, y_batch, mask_batch, criterion)
            total_loss += loss.item()
            n_batches += 1

            # Normalize logits to (B, num_classes, L) before argmax
            if logits.dim() == 3 and logits.shape[1] == mask_batch.shape[1] and logits.shape[-1] != mask_batch.shape[1]:
                logits = logits.transpose(1, 2)
            preds = logits.argmax(dim=1)  # (B, L)
            valid = mask_batch.bool()
            all_preds.append(preds[valid].cpu())
            all_targets.append(y_batch[valid].cpu())

    avg_loss = total_loss / max(n_batches, 1)
    if all_preds:
        preds_cat = torch.cat(all_preds, dim=0).numpy()
        targets_cat = torch.cat(all_targets, dim=0).numpy()
        q3 = q3_accuracy(targets_cat, preds_cat)
    else:
        q3 = 0.0

    return avg_loss, q3


def train_with_early_stopping(model, train_loader, val_loader, optimizer,
                              criterion, patience=5, device="cpu", max_epochs=50):
    """
    Train with early stopping: stop when validation loss stops improving.

    Returns the model (with best weights restored) and a history list.
    """
    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    history = []

    for epoch in range(max_epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_q3 = evaluate(model, val_loader, criterion, device)
        history.append((epoch, train_loss, val_loss, val_q3))

        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_q3={val_q3:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history
