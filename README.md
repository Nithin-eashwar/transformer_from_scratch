# Transformer EN→FR Translator — Built From Scratch

A complete English→French neural translation system where every component of the Transformer is implemented by hand in PyTorch — no `nn.Transformer`, no pretrained weights, no shortcuts. Multi-head attention, sinusoidal positional encoding, feed-forward and add-norm blocks, and the full encoder–decoder stacks are all written from first principles, following *"Attention Is All You Need"* (Vaswani et al., 2017).

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/built%20with-PyTorch-ee4c2c)
![Hugging Face](https://img.shields.io/badge/data%20%2F%20tokenizer-Hugging%20Face-ffcc4d)

## Highlights

- **From-scratch architecture** — every module implemented manually; the only off-the-shelf pieces are the tokenizer and dataset (so results are comparable to real MT setups).
- **KV cache inference** — the decoder caches keys/values per layer, so greedy decoding runs one token at a time without recomputing past attention.
- **Production-style training loop** — LR warmup + inverse-sqrt decay, gradient clipping, label smoothing, early stopping, and crash-resumable checkpoints.
- **Correct masking semantics** — padding-masked encoder attention via `src_valid_lens`, causal masking in decoder self-attention during training.
- **Reproducible CLI** — one command trains, plots the loss curve, saves checkpoints, and optionally translates a sample sentence.

## Architecture

```
d_model = 256 · layers = 2 + 2 · heads = 4 · FFN = 1024 · dropout = 0.1 · ≈49.4M parameters
```

```mermaid
flowchart TB
    SRC["English sentence<br/>(token IDs)"] --> EMB1["Embedding lookup<br/>d_model = 256"]
    EMB1 --> SCALE1["× √d_model"]
    SCALE1 --> PE1["Sinusoidal<br/>positional encoding"]
    PE1 --> ENC

    subgraph ENC["Encoder stack × 2"]
        direction TB
        ESA["Multi-head self-attention<br/>4 heads · padding-masked"] --> EAN1["Add & LayerNorm"]
        EAN1 --> EFFN["Feed-forward<br/>256 → 1024 → 256"]
        EFFN --> EAN2["Add & LayerNorm"]
    end

    TGT["French tokens<br/>shifted right during training<br/>last generated token at inference"] --> EMB2["Embedding lookup<br/>d_model = 256"]
    EMB2 --> SCALE2["× √d_model"]
    SCALE2 --> PE2["Positional encoding<br/>offset = cached steps"]
    PE2 --> DEC

    subgraph DEC["Decoder stack × 2"]
        direction TB
        DSA["Masked multi-head self-attention<br/>causal mask in training<br/>KV cache at inference"] --> DAN1["Add & LayerNorm"]
        DAN1 --> CA["Cross-attention<br/>Q = decoder · K,V = encoder output"]
        CA --> DAN2["Add & LayerNorm"]
        DAN2 --> DFFN["Feed-forward<br/>256 → 1024 → 256"]
        DFFN --> DAN3["Add & LayerNorm"]
    end

    ENC -- "encoder outputs + valid lengths" --> CA
    DEC --> LIN["Linear projection<br/>256 → vocab (~59k)"]
    LIN --> OUT["Next-token distribution<br/>greedy decode loop"]
```

### Model configuration

| Parameter | Value |
|---|---|
| Hidden size (`d_model`) | 256 |
| Encoder / decoder layers | 2 / 2 |
| Attention heads | 4 |
| Feed-forward hidden dim | 1024 |
| Dropout | 0.1 |
| Vocabulary | ~59k shared MarianMT BPE tokens |
| Max sequence length | 128 |
| Total parameters | ~49.4M |

> The encoder and decoder use the **same vocabulary** but separate embedding matrices, plus a separate output projection head.

### Training configuration

| Setting | Value |
|---|---|
| Optimizer | Adam |
| LR schedule | Linear warmup (1000 steps) → inverse-√ decay |
| Loss | Cross-entropy, label smoothing 0.1, PAD positions ignored |
| Gradient clipping | Global norm 1.0 |
| Early stopping | Patience of 5 epochs on validation loss |
| Precision | FP32 |
| Batch size | 32 (default) |

## Repository Structure

| File | Purpose |
|---|---|
| `model.py` | All model components: `masked_softmax`, multi-head attention with optional KV cache, positional encoding, FFN, add-norm, encoder/decoder stacks, `EncoderDecoder` wrapper |
| `data.py` | MarianMT tokenizer, `opus_books` (en-fr) dataset loading, preprocessing, 90/10 train/validation split, DataLoaders |
| `train.py` | Training loop: LR warmup + decay, gradient clipping, early stopping, resumable checkpoints |
| `predict.py` | Greedy decoding with the KV cache for a single source sentence |
| `main.py` | CLI entry point: builds the model, trains, plots losses, saves weights, optional sample translation |
| `requirements.txt` | Python dependencies |

### End-to-end flow

```mermaid
flowchart LR
    A["opus_books en-fr<br/>(Hugging Face Datasets)"] --> B["data.py<br/>tokenize · split · batch"]
    B --> C["main.py<br/>build model · parse args"]
    C --> D["train.py<br/>warmup/decay · clip · early stop"]
    D --> E["checkpoints/<br/>latest · best · final + loss curve"]
    E --> F["predict.py<br/>greedy decode + KV cache"]
    F --> G["French translation"]
```

**Training** — labels are fed shifted right (starting from a `<pad>` token); the model predicts every next token in parallel against the full target sequence, with a causal mask preventing attention to future positions.

**Inference** — the encoder runs once on the source sentence; the decoder then generates one French token at a time using the KV cache, starting from `<pad>` and stopping at EOS (or after 64 tokens).

## Getting Started

### Install

```bash
git clone https://github.com/<your-username>/transformer-translator.git
cd transformer-translator
pip install -r requirements.txt
```

### Train

```bash
python main.py --epochs 25 --sample "I love machine learning."
```

All options:

```bash
python main.py --epochs 25 --batch-size 32 --max-length 128 --lr 0.001 \
               --checkpoint-dir ./checkpoints \
               --sample "I love machine learning."
```

- `--resume <path>` continues training from a saved `latest_checkpoint.pth` (model, optimizer, scheduler, and loss history are all restored).
- Without `--sample`, training only runs; pass an English sentence to see a translation immediately after training finishes.

An epoch takes roughly ~13 minutes on a Kaggle GPU; early stopping usually ends the run before the epoch limit.

### Outputs (in `./checkpoints/`)

| File | Description |
|---|---|
| `latest_checkpoint.pth` | Saved every epoch — full resumable state (crash insurance) |
| `best_model.pth` | Lowest validation-loss weights — use this for evaluation |
| `final_model.pth` | Final-epoch weights |
| `loss_curve.png` | Training vs validation loss plot |

## Design Decisions & Engineering Notes

- **Labels are stored unshifted** in preprocessing so the EOS token is never dropped; the right-shift happens exactly once inside the training loop (`shift_tokens_right`).
- **The decoder starts on `<pad>`**: the MarianMT tokenizer has no BOS token (`bos_token_id` is `None`), so `<pad>` serves as the start-of-sequence token — consistently in both training and inference.
- **FP32 over FP16**: mixed precision (`autocast` + `GradScaler`) produced NaN loss around epoch 2 in this from-scratch model due to FP16 overflow in attention scores/logits, so training deliberately stays in FP32.
- **Every-epoch checkpointing**: long runs are protected against crashes — resume restores weights, optimizer state, scheduler state, and both loss histories.
- **Early stopping (patience 5)** halts training when validation loss stops improving, keeping the best checkpoint untouched.

## Possible Improvements

- Beam search decoding and BLEU evaluation (e.g., SACREBLEU) for measurable quality metrics
- Weight tying between the decoder embedding and output projection to cut parameters
- BF16 mixed precision instead of FP16 (avoids the overflow issue while keeping the speedup)
- Subword-level batching by length for faster epochs

## References

- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017)
- [Helsinki-NLP/opus-mt-en-fr](https://huggingface.co/Helsinki-NLP/opus-mt-en-fr) — tokenizer
- [Helsinki-NLP/opus_books](https://huggingface.co/datasets/Helsinki-NLP/opus_books) — en-fr parallel corpus
