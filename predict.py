"""Greedy decoding with the KV cache for a single source sentence."""

import torch


def predict_seq2seq(model, tokenizer, pad_token_id, src_sentence, max_length=64, device="cuda"):
    """Translate `src_sentence` using greedy decoding.

    The decoder is started with `pad_token_id`: MarianMT has no BOS token
    (bos_token_id is None), so `<pad>` is used as the start token, exactly
    like during training.
    """
    model.eval()

    src_tokens = tokenizer(src_sentence, max_length=128, truncation=True, return_tensors="pt")["input_ids"].to(device)
    src_valid_len = torch.tensor([(src_tokens != tokenizer.pad_token_id).sum().item()], device=device)

    with torch.no_grad():
        enc_outputs = model.encoder(src_tokens, src_valid_len)
        dec_state = model.decoder.init_state(enc_outputs, src_valid_len)

        decoder_start = torch.tensor([[pad_token_id]], device=device)
        pred_tokens = []

        for _ in range(max_length):
            dec_output, dec_state = model.decoder(decoder_start, dec_state)
            next_token_id = dec_output.argmax(dim=-1).item()
            if next_token_id in (tokenizer.eos_token_id, pad_token_id):
                break
            pred_tokens.append(next_token_id)
            decoder_start = torch.tensor([[next_token_id]], device=device)

    return tokenizer.decode(pred_tokens, skip_special_tokens=True)
