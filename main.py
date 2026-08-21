"""Train a from-scratch Transformer English->French translator and evaluate it.

Usage:
    python main.py --epochs 25 --sample "I love machine learning."
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")  # headless-safe; works on Kaggle/CI
import matplotlib.pyplot as plt

import torch

from model import TransformerEncoder, TransformerDecoder, EncoderDecoder
from data import get_tokenizer, build_dataloaders
from train import train_seq2seq
from predict import predict_seq2seq

# Architecture hyperparameters
NUM_HIDDENS = 256
NUM_LAYERS = 2
FFN_NUM_HIDDENS = 1024
NUM_HEADS = 4
DROPOUT = 0.1


def build_model(src_vocab_size, tgt_vocab_size):
    encoder = TransformerEncoder(
        src_vocab_size, NUM_HIDDENS, FFN_NUM_HIDDENS, NUM_HEADS, NUM_LAYERS, DROPOUT
    )
    decoder = TransformerDecoder(
        tgt_vocab_size, NUM_HIDDENS, FFN_NUM_HIDDENS, DROPOUT, NUM_HEADS, NUM_LAYERS
    )
    return EncoderDecoder(encoder, decoder)


def plot_losses(loss_history, val_loss_history, save_path):
    epochs = range(1, len(loss_history) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, loss_history, marker="o", linestyle="-", color="b", label="Training Loss")
    plt.plot(epochs, val_loss_history, marker="o", linestyle="-", color="r", label="Validation Loss")
    plt.title("Loss over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Cross Entropy Loss")
    plt.grid(True)
    plt.legend()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved loss curve to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Train a from-scratch Transformer EN->FR translator")
    parser.add_argument("--epochs", type=int, default=25, help="max epochs (early stopping may end sooner)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    parser.add_argument("--resume", type=str, default=None, help="path to latest_checkpoint.pth to resume from")
    parser.add_argument("--sample", type=str, default=None, help="English sentence to translate after training")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    tokenizer = get_tokenizer()
    pad_token_id = tokenizer.pad_token_id

    train_dataloader, val_dataloader = build_dataloaders(
        tokenizer, batch_size=args.batch_size, max_length=args.max_length
    )

    model = build_model(len(tokenizer), len(tokenizer))

    resume_path = args.resume or os.path.join(args.checkpoint_dir, "latest_checkpoint.pth")
    if not os.path.exists(resume_path):
        resume_path = None

    loss_history, val_loss_history = train_seq2seq(
        model,
        train_dataloader,
        val_dataloader,
        pad_token_id=pad_token_id,
        lr=args.lr,
        num_epochs=args.epochs,
        device=device,
        checkpoint_dir=args.checkpoint_dir,
        resume_path=resume_path,
    )

    plot_losses(loss_history, val_loss_history, os.path.join(args.checkpoint_dir, "loss_curve.png"))

    final_path = os.path.join(args.checkpoint_dir, "final_model.pth")
    torch.save(model.state_dict(), final_path)
    print(f"Saved final weights to {final_path}")

    if args.sample:
        best_path = os.path.join(args.checkpoint_dir, "best_model.pth")
        if os.path.exists(best_path):
            model.load_state_dict(torch.load(best_path, map_location=device))
            print("Loaded best_model.pth for evaluation")
        else:
            print("best_model.pth not found; evaluating with final weights")

        translation = predict_seq2seq(model, tokenizer, pad_token_id, args.sample, device=device)
        print(f"EN: {args.sample}")
        print(f"FR: {translation}")


if __name__ == "__main__":
    main()
