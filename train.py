"""Training loop with LR warmup+decay, gradient clipping, early stopping and
resumable checkpoints.

Trained in FP32: FP16 mixed precision (autocast/GradScaler) caused NaN loss in
this from-scratch transformer due to overflow in attention scores/logits.
"""

import os
import time

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR


def shift_tokens_right(input_ids, pad_token_id, decoder_start_token_id):
    shifted = input_ids.new_zeros(input_ids.shape)
    shifted[:, 1:] = input_ids[:, :-1].clone()
    shifted[:, 0] = decoder_start_token_id
    shifted.masked_fill_(shifted == -100, pad_token_id)
    return shifted


def train_seq2seq(
    model,
    train_dataloader,
    val_dataloader,
    pad_token_id,
    lr=0.001,
    num_epochs=50,
    device="cpu",
    checkpoint_dir="./checkpoints",
    resume_path=None,
):
    """Train `model` and checkpoint to `checkpoint_dir`.

    Saves `latest_checkpoint.pth` every epoch (resumable crash insurance) and
    `best_model.pth` whenever validation loss improves.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    model.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id, label_smoothing=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    warmup_steps = 1000

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return warmup_steps ** 0.5 * (step + 1) ** -0.5

    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

    train_loss_history = []
    val_loss_history = []
    best_val = float("inf")
    patience = 5
    bad_epochs = 0
    start_epoch = 0

    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        train_loss_history = ckpt["train_loss_history"]
        val_loss_history = ckpt["val_loss_history"]
        best_val = ckpt["best_val"]
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {start_epoch}, best_val={best_val:.4f}")

    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        epoch_start = time.time()

        for batch in train_dataloader:
            src = batch["input_ids"].to(device)
            tgt = batch["labels"].to(device)
            src_valid_lens = batch["src_valid_lens"].to(device)

            decoder_input = shift_tokens_right(tgt, pad_token_id, pad_token_id)
            real_target = tgt

            optimizer.zero_grad()

            predictions = model(src, decoder_input, src_valid_lens)
            predictions_flat = predictions.reshape(-1, predictions.shape[-1])
            real_target_flat = real_target.reshape(-1)
            loss = criterion(predictions_flat, real_target_flat)

            if not torch.isfinite(loss):
                print(f"Skipping batch with non-finite loss: {loss.item()}")
                optimizer.zero_grad()
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(1, n_batches)
        train_loss_history.append(avg_loss)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_dataloader:
                src = batch["input_ids"].to(device)
                tgt = batch["labels"].to(device)
                src_valid_lens = batch["src_valid_lens"].to(device)
                decoder_input = shift_tokens_right(tgt, pad_token_id, pad_token_id)
                real_target = tgt
                predictions = model(src, decoder_input, src_valid_lens)
                predictions_flat = predictions.reshape(-1, predictions.shape[-1])
                real_target_flat = real_target.reshape(-1)
                val_loss += criterion(predictions_flat, real_target_flat).item()

        avg_val_loss = val_loss / len(val_dataloader)
        val_loss_history.append(avg_val_loss)
        print(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {avg_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        print(f"Epoch time: {time.time() - epoch_start:.1f}s")

        # ALWAYS save latest - crash insurance, every epoch
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "train_loss_history": train_loss_history,
                "val_loss_history": val_loss_history,
                "best_val": best_val,
            },
            os.path.join(checkpoint_dir, "latest_checkpoint.pth"),
        )

        # Save best ONLY on real improvement
        if avg_val_loss < best_val:
            best_val = avg_val_loss
            bad_epochs = 0
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, "best_model.pth"))
            print(f"New best val loss: {best_val:.4f} - saved best_model.pth")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    return train_loss_history, val_loss_history
