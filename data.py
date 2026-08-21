"""Data pipeline: MarianMT tokenizer + opus_books (en-fr) dataset."""

import torch
from transformers import AutoTokenizer
from datasets import load_dataset

MODEL_CHECKPOINT = "Helsinki-NLP/opus-mt-en-fr"


def get_tokenizer():
    """Return the MarianMT en->fr tokenizer (shared src/tgt vocab)."""
    return AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)


def preprocess_function(examples, tokenizer, max_length=128):
    inputs = [ex["en"] for ex in examples["translation"]]
    target = [ex["fr"] for ex in examples["translation"]]

    model_inputs = tokenizer(inputs, max_length=max_length, truncation=True, padding="max_length")
    labels = tokenizer(target, max_length=max_length, truncation=True, padding="max_length")

    # Labels are UNshifted (EOS kept); the shift happens inside the training loop
    model_inputs["labels"] = labels["input_ids"]

    model_inputs["src_valid_lens"] = [
        max_length - seq.count(tokenizer.pad_token_id) for seq in model_inputs["input_ids"]
    ]

    return model_inputs


def build_dataloaders(tokenizer, batch_size=32, max_length=128, num_workers=2):
    """Load opus_books en-fr, tokenize, split 90/10, and return torch DataLoaders."""
    ds = load_dataset("Helsinki-NLP/opus_books", "en-fr")

    tokenized_datasets = ds.map(
        lambda examples: preprocess_function(examples, tokenizer, max_length),
        batched=True,
    )

    columns_to_keep = ["input_ids", "attention_mask", "labels", "src_valid_lens"]
    tokenized_datasets.set_format(type="torch", columns=columns_to_keep)

    split = tokenized_datasets["train"].train_test_split(test_size=0.1, seed=42)
    train_data = split["train"]
    val_data = split["test"]

    train_dataloader = torch.utils.data.DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_dataloader = torch.utils.data.DataLoader(
        val_data, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_dataloader, val_dataloader
