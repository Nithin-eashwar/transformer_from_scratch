"""From-scratch Transformer for English->French translation.

All components are implemented from scratch (no `nn.Transformer`):
multi-head attention with an optional KV cache, positional encoding,
feed-forward + add-norm blocks, and encoder/decoder stacks.
"""

import math

import torch
import torch.nn as nn


def masked_softmax(X, valid_lens):
    """Perform softmax operation by masking elements on the last axis."""
    # X: 3D tensor, valid_lens: 1D or 2D tensor
    def _sequence_mask(X, valid_len, value=0):
        maxlen = X.size(1)
        mask = torch.arange((maxlen), dtype=torch.float32,
        device=X.device)[None, :] < valid_len[:, None]
        X[~mask] = value
        return X
    if valid_lens is None:
        return nn.functional.softmax(X, dim=-1)
    else:
        shape = X.shape
        if valid_lens.dim() == 1:
            valid_lens = torch.repeat_interleave(valid_lens, shape[1])
        else:
            valid_lens = valid_lens.reshape(-1)
    # On the last axis, replace masked elements with a very large negative
    # value, whose exponentiation outputs 0
    X = _sequence_mask(X.reshape(-1, shape[-1]), valid_lens, value=-1e6)
    return nn.functional.softmax(X.reshape(shape), dim=-1)


class MultiAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, dropout, bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.W_q = nn.LazyLinear(hidden_size, bias)
        self.W_k = nn.LazyLinear(hidden_size, bias)
        self.W_v = nn.LazyLinear(hidden_size, bias)

        self.W_o = nn.LazyLinear(hidden_size, bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values, valid_lens, kv_cache=None):
        batch_size = queries.size(0)

        queries = self.W_q(queries)
        keys = self.W_k(keys)
        values = self.W_v(values)

        if kv_cache is not None:
            keys = torch.cat((kv_cache[0], keys), dim=1)
            values = torch.cat((kv_cache[1], values), dim=1)

        new_kv_cache = (keys, values)

        # Reshape and permute for multi-head attention
        queries = queries.reshape(batch_size, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3).reshape(-1, queries.size(1), self.head_dim)
        keys = keys.reshape(batch_size, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3).reshape(-1, keys.size(1), self.head_dim)
        values = values.reshape(batch_size, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3).reshape(-1, values.size(1), self.head_dim)

        scores = torch.bmm(queries, keys.transpose(1, 2)) / torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))

        if valid_lens is not None:
            expanded_valid_lens = torch.repeat_interleave(valid_lens, self.num_heads, dim=0)
        else:
            expanded_valid_lens = None

        attention_weights = masked_softmax(scores, expanded_valid_lens)
        output = torch.bmm(self.dropout(attention_weights), values)
        output = output.reshape(batch_size, self.num_heads, output.size(1), self.head_dim)
        output = output.permute(0, 2, 1, 3).reshape(batch_size, output.size(2), -1)

        # Return both the final projection AND the cache
        return self.W_o(output), new_kv_cache


class PositionalEncoding(nn.Module):
    def __init__(self, num_hiddens, dropout, max_len=1000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        self.P = torch.ones((1, max_len, num_hiddens))

        X = torch.arange(max_len, dtype=torch.float32).reshape(-1, 1) / torch.pow(10000, torch.arange(0, num_hiddens, 2, dtype=torch.float32) / num_hiddens)

        self.P[:, :, 0::2] = torch.sin(X)
        self.P[:, :, 1::2] = torch.cos(X)

    def forward(self, X, offset=0):
        X = X + self.P[:, offset:offset + X.shape[1], :].to(X.device)
        return self.dropout(X)


class PositionWiseFNN(nn.Module):
    def __init__(self, num_hiddens, ffn_num_hiddens, dropout=0.0):
        super().__init__()

        self.dense1 = nn.Linear(num_hiddens, ffn_num_hiddens)
        self.relu = nn.ReLU()
        self.dense2 = nn.Linear(ffn_num_hiddens, num_hiddens)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X):
        return self.dense2(self.dropout(self.relu(self.dense1(X))))


class AddNorm(nn.Module):
    def __init__(self, norm_shape, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(norm_shape)

    def forward(self, X, Y):
        return self.ln(self.dropout(Y) + X)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, num_hiddens, ffn_num_hiddens, num_heads, dropout, use_bias=False):
        super().__init__()

        self.attention = MultiAttention(num_hiddens, num_heads, dropout, use_bias)
        self.addNorm = AddNorm(num_hiddens, dropout)
        self.ffn = PositionWiseFNN(num_hiddens, ffn_num_hiddens, dropout)
        self.addNorm2 = AddNorm(num_hiddens, dropout)

    def forward(self, X, valid_lens):
        attn_out, _ = self.attention(X, X, X, valid_lens)
        Y = self.addNorm(X, attn_out)
        return self.addNorm2(Y, self.ffn(Y))


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, num_hiddens, ffn_num_hiddens, num_head, num_layers, dropout, use_bias=False):
        super().__init__()
        self.num_hiddens = num_hiddens
        self.embeddings = nn.Embedding(vocab_size, num_hiddens)
        self.pos_embeddings = PositionalEncoding(num_hiddens, dropout)
        self.blks = nn.Sequential()
        for i in range(num_layers):
            self.blks.add_module(f"{i}", TransformerEncoderBlock(num_hiddens, ffn_num_hiddens, num_head, dropout, use_bias))

    def forward(self, X, valid_lens):
        X = self.pos_embeddings(self.embeddings(X) * math.sqrt(self.num_hiddens))
        for blk in self.blks:
            X = blk(X, valid_lens)
        return X


class TransformerDecoderBlock(nn.Module):
    def __init__(self, num_hiddens, ffn_num_hiddens, num_heads, dropout, i):
        super().__init__()
        self.i = i
        self.attention1 = MultiAttention(num_hiddens, num_heads, dropout)
        self.addNorm1 = AddNorm(num_hiddens, dropout)
        self.attention2 = MultiAttention(num_hiddens, num_heads, dropout)
        self.addNorm2 = AddNorm(num_hiddens, dropout)
        self.ffn = PositionWiseFNN(num_hiddens, ffn_num_hiddens, dropout)
        self.addNorm3 = AddNorm(num_hiddens, dropout)

    def forward(self, X, state):
        enc_output, enc_valid_lens = state[0], state[1]

        if self.training:
            batch_size, num_steps, _ = X.shape
            dec_valid_lens = torch.arange(1, num_steps + 1, device=X.device).repeat(batch_size, 1)
        else:
            dec_valid_lens = None

        X2, updated_cache = self.attention1(X, X, X, dec_valid_lens, kv_cache=state[2][self.i])

        state[2][self.i] = updated_cache

        Y = self.addNorm1(X, X2)
        Y2 = self.attention2(Y, enc_output, enc_output, enc_valid_lens)[0]
        Z = self.addNorm2(Y, Y2)
        return self.addNorm3(Z, self.ffn(Z)), state


class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, num_hiddens, ffn_num_hiddens, dropout, num_heads, num_layers):
        super().__init__()
        self.num_hiddens = num_hiddens
        self.num_heads = num_heads
        self.embeddings = nn.Embedding(vocab_size, num_hiddens)
        self.pos_encoding = PositionalEncoding(num_hiddens, dropout)
        self.blks = nn.Sequential()
        for i in range(num_layers):
            self.blks.add_module(f"{i}", TransformerDecoderBlock(num_hiddens, ffn_num_hiddens, num_heads, dropout, i))
        self.dense = nn.Linear(num_hiddens, vocab_size)

    def init_state(self, enc_outputs, enc_valid_lens, *args):
        return [enc_outputs, enc_valid_lens, [None] * len(self.blks)]

    def forward(self, X, state):
        offset = 0 if state[2][0] is None else state[2][0][0].shape[1]

        X = self.pos_encoding(self.embeddings(X) * math.sqrt(self.num_hiddens), offset)
        for blk in self.blks:
            X, state = blk(X, state)

        return self.dense(X), state


class EncoderDecoder(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, src, tgt, src_valid_lens):
        enc_outputs = self.encoder(src, src_valid_lens)
        dec_state = self.decoder.init_state(enc_outputs, src_valid_lens)
        return self.decoder(tgt, dec_state)[0]
