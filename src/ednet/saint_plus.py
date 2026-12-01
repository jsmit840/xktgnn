import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_float32_matmul_precision('high')

from .gkt import (CORRECT_BIT, INCORRECT_BIT, STUDIED_BIT, FEEDBACK_BIT, ELAPSED, LAG, LOG_TAU, add_shared_args,
                  prepare_data, fit_and_test, load_pickle)

# SAINT+ (Shin, Shim, Yu, Lee, Kim & Choi, "SAINT+: Integrating Temporal
# Features for EdNet Correctness Prediction", LAK21,
# https://arxiv.org/pdf/2010.12042), adapted from xktsim/saint_plus.py to
# EdNet-KT3 as preprocessed by preprocess_ednet.py, using gkt.py's data,
# objective and training loop so the numbers are directly comparable with
# GKT's.
#
#   encoder input   E^e_t = bundle embedding + part embedding + position
#                   embedding. The "exercise" at step t is the bundle
#                   submitted then (or a "no quiz" token, for step 0), and its
#                   category is the bundle's EdNet part -- the paper's own.
#   decoder input   R^e = [S^e, R^e_0, ..., R^e_{T-2}], the *shifted*
#                   response sequence. R^e_t is everything the student did at
#                   step t -- the correct / incorrect / studied / feedback bits
#                   of every active tag, from gkt.build_interactions -- as a
#                   multi-hot through a linear layer, plus a position
#                   embedding, plus the elapsed time and lag time embeddings
#                   of step t (section 4.2), shifted the same way.
#
# The shift keeps gkt.py's convention: logits[t] may see the bundle at step t
# but only interactions 0..t-1, so it scores step t's answers before the
# student's responses at t are folded in.
#
# Differences from xktsim/saint_plus.py:
#   * EdNet supplies SAINT+'s two temporal features, so this is SAINT+ proper:
#     elapsed time is the bundle's submit minus enter time and lag time its
#     enter time minus the previous bundle's submit (preprocess_ednet.py),
#     embedded as in junyi/junyi_saint_plus.py (TemporalEmbedding; continuous
#     elapsed time and categorical lag time by default, the paper's Table 3
#     best).
#   * Output is one logit per tag, trained on gkt.py's EdNet answer loss; the
#     response multi-hot's bits can co-occur for a tag, since a step holds a
#     bundle and the lectures / explanations that follow it.
#   * Traces have different lengths and are right-padded. Padding comes after
#     every real step, so the causal masks keep it out of their predictions,
#     and its outputs are never scored.
#   * There is no student profile.

D_MODEL = 64
NUM_LAYERS = 2
NUM_HEADS = 4
D_FF = 4 * D_MODEL
DROPOUT = 0.1

# Section 5.3: "we use Adam optimizer with lr = 0.001".
LR = 0.001

# EdNet's parts 1..7, stored as part - 1 by preprocess_ednet.py.
NUM_PARTS = 7

# Per-tag slots of the decoder's response multi-hot: correct, incorrect,
# studied, feedback. See SaintPlus.encode_responses.
NUM_RESPONSE_SLOTS = 4

# Section 4.2.1: elapsed time is capped at 300 seconds, and the categorical
# embedding assigns "unique latent vectors ... to each integer seconds", so
# 0..300 inclusive = 301 classes, plus a start-token and a padding slot.
NUM_ELAPSED_BUCKETS = 301
ELAPSED_START_BUCKET = NUM_ELAPSED_BUCKETS
ELAPSED_PAD_BUCKET = NUM_ELAPSED_BUCKETS + 1

# Section 4.2.2: "lag times are discretized as integer minutes 0, 1, 2, 3, 4,
# 5, 10, 20, 30, ..., 1440. As a result, there are a total of 150 trainable
# unique latent vectors" -- 6 single-minute buckets plus 1440/10 = 144
# ten-minute buckets. Again plus a start-token and a padding slot.
NUM_LAG_BUCKETS = 150
LAG_START_BUCKET = NUM_LAG_BUCKETS
LAG_PAD_BUCKET = NUM_LAG_BUCKETS + 1

MAX_ELAPSED_SECONDS = 300.0
MAX_LAG_MINUTES = 1440.0

MODEL_PATH = os.path.join("data", "models", "ednet", "saint_plus.pt")


def elapsed_time_bucket(elapsed_seconds):
    """Categorical elapsed time (section 4.2.1): one bucket per integer
    second, 0..300."""
    seconds = elapsed_seconds.floor().clamp(0.0, MAX_ELAPSED_SECONDS)
    return seconds.long()
#end elapsed_time_bucket


def lag_time_bucket(lag_seconds):
    """Categorical lag time (section 4.2.2): integer minutes 0, 1, 2, 3, 4,
    5, then 10, 20, 30, ..., 1440, as in junyi_saint_plus.lag_time_bucket.
    Bucket i is minute i for i <= 5, and minute (i - 5) * 10 for i > 5."""
    minutes = (lag_seconds / 60.0).floor().clamp(0.0, MAX_LAG_MINUTES).long()
    coarse = 5 + torch.div(minutes, 10, rounding_mode="floor").clamp(max=144)
    return torch.where(minutes <= 5, minutes, coarse)
#end lag_time_bucket


class TemporalEmbedding(nn.Module):
    """Elapsed time or lag time as a latent vector, in either of the paper's
    two modes (section 4.2), as in junyi_saint_plus.TemporalEmbedding:

      continuous   v = (value / cap) * w, for a single learnable vector w
      categorical  one learnable vector per discretized bucket

    The start token has no value of its own and gets its own vector."""

    def __init__(self, mode, num_buckets, start_bucket, pad_bucket, bucket_fn, scale, d_model):
        super().__init__()
        self.mode = mode
        self.bucket_fn = bucket_fn
        self.start_bucket = start_bucket
        self.pad_bucket = pad_bucket
        self.scale = scale

        if mode == "categorical":
            self.embedding = nn.Embedding(num_buckets + 2, d_model, padding_idx=pad_bucket)
        else:
            self.weight = nn.Parameter(torch.randn(d_model) * (d_model ** -0.5))
            self.start = nn.Parameter(torch.randn(d_model) * (d_model ** -0.5))
        #end if/else
    #end __init__

    def forward(self, values, is_start):
        """values: FloatTensor (B, T) in seconds. is_start: BoolTensor (B, T)
        marking the shifted sequence's start token."""
        if self.mode == "categorical":
            buckets = self.bucket_fn(values)
            buckets = torch.where(is_start, torch.full_like(buckets, self.start_bucket), buckets)
            return self.embedding(buckets)
        #end if

        scaled = (values / self.scale).clamp(0.0, 1.0).unsqueeze(-1)
        out = scaled * self.weight
        return torch.where(is_start.unsqueeze(-1), self.start.expand_as(out), out)
    #end forward
#end TemporalEmbedding


# Head widths are zero-padded to a multiple of this for
# F.scaled_dot_product_attention: below it (e.g. --d-model 4 with 2 heads,
# head width 2) neither the memory-efficient nor the flash kernel accepts the
# input, and SDPA falls back to the math kernel, which materializes every
# (B, heads, T, T) score matrix -- about 15 GiB per call at B = 64, T = 2700.
HEAD_DIM_ALIGNMENT = 8


def causal_attention(mha, query, key_value):
    """mha's attention of query (B, T, D) over key_value (B, T, D), position t
    seeing key_value positions 0..t (section 4.1's upper triangular mask) --
    what mha(query, key_value, key_value, attn_mask=<causal bool mask>) gives,
    but via is_causal SDPA, so no (T, T) mask or score matrix is ever built.
    Uses mha's own parameters, so checkpoints of nn.MultiheadAttention load
    unchanged. Each head is zero-padded to HEAD_DIM_ALIGNMENT: the zeros add
    nothing to q.k, the padded output columns are dropped, and the scale stays
    1/sqrt(the real head width)."""
    B, T, D = query.shape
    H = mha.num_heads
    head_dim = D // H
    w, b = mha.in_proj_weight, mha.in_proj_bias
    if query is key_value:
        q, k, v = F.linear(query, w, b).chunk(3, dim=-1)
    else:
        q = F.linear(query, w[:D], b[:D])
        k, v = F.linear(key_value, w[D:], b[D:]).chunk(2, dim=-1)
    #end if/else

    pad = -head_dim % HEAD_DIM_ALIGNMENT
    q, k, v = (F.pad(t.view(B, T, H, head_dim).transpose(1, 2), (0, pad)) for t in (q, k, v))
    out = F.scaled_dot_product_attention(
        q, k, v, dropout_p=mha.dropout if mha.training else 0.0, is_causal=True, scale=head_dim ** -0.5)
    out = out[..., :head_dim].transpose(1, 2).reshape(B, T, D)
    return mha.out_proj(out)
#end causal_attention


class FeedForward(nn.Module):
    """FFN(x) = ReLU(x W1 + b1) W2 + b2 (section 4.1)."""

    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    #end __init__

    def forward(self, x):
        return self.fc2(self.dropout(F.relu(self.fc1(x))))
    #end forward
#end FeedForward


class EncoderLayer(nn.Module):
    """Section 4.1, pre-layer-norm with an upper triangular mask:

        M = X + Multihead(LayerNorm(X, X, X))
        O = M + FFN(LayerNorm(M))
    """

    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)
    #end __init__

    def forward(self, x):
        h = self.norm_attn(x)
        attended = causal_attention(self.attn, h, h)
        m = x + self.dropout(attended)
        return m + self.dropout(self.ffn(self.norm_ffn(m)))
    #end forward
#end EncoderLayer


class DecoderLayer(nn.Module):
    """Section 4.1, pre-layer-norm with both attention sub-layers masked
    upper-triangularly, so decoder position t sees encoder outputs 0..t:

        M1 = X + Multihead(LayerNorm(X, X, X))
        M2 = M1 + Multihead(LayerNorm(M1), O^enc, O^enc)
        O  = M2 + FFN(LayerNorm(M2))
    """

    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_cross = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)
    #end __init__

    def forward(self, x, encoder_output):
        h = self.norm_self(x)
        attended = causal_attention(self.self_attn, h, h)
        m1 = x + self.dropout(attended)

        h2 = self.norm_cross(m1)
        crossed = causal_attention(self.cross_attn, h2, encoder_output)
        m2 = m1 + self.dropout(crossed)

        return m2 + self.dropout(self.ffn(self.norm_ffn(m2)))
    #end forward
#end DecoderLayer


class SaintPlus(nn.Module):
    def __init__(self, num_concepts, num_quizzes, quiz_category, max_seq_len, d_model=D_MODEL,
                 num_heads=NUM_HEADS, num_layers=NUM_LAYERS, d_ff=D_FF, dropout=DROPOUT,
                 elapsed_mode="continuous", lag_mode="categorical", log_tau=LOG_TAU):
        """quiz_category: (num_quizzes,) long, each bundle's part - 1
        (bundle_part.pkl)."""
        super().__init__()
        self.num_concepts = num_concepts
        self.max_seq_len = max_seq_len

        # quiz_ids == -1 (no quiz this step) maps to its own "no quiz" row in
        # both tables. It is a real token, not padding: steps without a quiz
        # still produce predictions.
        self.no_quiz = num_quizzes
        category = torch.cat([quiz_category.long(), torch.tensor([NUM_PARTS])])
        self.register_buffer("quiz_to_category", category, persistent=False)

        self.quiz_embedding = nn.Embedding(num_quizzes + 1, d_model)
        self.category_embedding = nn.Embedding(NUM_PARTS + 1, d_model)
        self.encoder_position = nn.Embedding(max_seq_len, d_model)

        # Sum of one embedding per (tag, event) active at a step; see the
        # module docstring.
        self.response_proj = nn.Linear(NUM_RESPONSE_SLOTS * num_concepts, d_model)
        self.start_token = nn.Parameter(torch.randn(d_model) * 0.02)  # S^e
        self.decoder_position = nn.Embedding(max_seq_len, d_model)
        self.elapsed_embedding = TemporalEmbedding(
            elapsed_mode, NUM_ELAPSED_BUCKETS, ELAPSED_START_BUCKET, ELAPSED_PAD_BUCKET,
            elapsed_time_bucket, MAX_ELAPSED_SECONDS, d_model)
        self.lag_embedding = TemporalEmbedding(
            lag_mode, NUM_LAG_BUCKETS, LAG_START_BUCKET, LAG_PAD_BUCKET,
            lag_time_bucket, MAX_LAG_MINUTES * 60.0, d_model)

        self.encoder_layers = nn.ModuleList(
            EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers))
        self.decoder_layers = nn.ModuleList(
            DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers))

        # Closing layer norm of the pre-LN stack, as in assistments_saint_plus.py.
        self.norm_out = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, num_concepts)

        self.dropout = nn.Dropout(dropout)

        # Score of the INCORRECT_SLOT answer and soft-min temperature, used
        # by gkt.answer_scores exactly as for GKTModel.
        self.incorrect_bias = nn.Parameter(torch.zeros(1))
        # log tau, fixed at --tau rather than learned. A buffer so it
        # still follows the model's device and is saved in its state_dict.
        self.register_buffer("log_tau", torch.full((1,), float(log_tau)))
    #end __init__

    def encode_responses(self, interaction):
        """interaction (B, T, N) long bits -> (B, T, 4N) multi-hot with slot
        s * N + k set iff tag k had event s (correct, incorrect, studied,
        feedback) at that step."""
        B, T, N = interaction.shape
        x = torch.stack([
            (interaction & CORRECT_BIT) != 0,
            (interaction & INCORRECT_BIT) != 0,
            (interaction & STUDIED_BIT) != 0,
            (interaction & FEEDBACK_BIT) != 0,
        ], dim=2)  # (B, T, 4, N)
        return x.reshape(B, T, NUM_RESPONSE_SLOTS * N).to(self.output.weight.dtype)
    #end encode_responses

    def forward(self, interaction, quiz_ids, timing):
        """interaction: (T, B, N) long, see gkt.build_interactions.
        quiz_ids: (T, B) long, the bundle given at each step (-1 = none).
        timing: (T, B, 2) float, elapsed and lag seconds (gkt.ELAPSED/LAG).

        Returns logits (T, B, N) where logits[t] sees bundles 0..t and
        interactions (and their timings) 0..t-1."""
        interaction = interaction.transpose(0, 1)  # (B, T, N)
        quiz = quiz_ids.transpose(0, 1)
        timing = timing.transpose(0, 1)  # (B, T, 2)
        quiz = torch.where(quiz < 0, torch.full_like(quiz, self.no_quiz), quiz)

        B, T = quiz.shape
        positions = torch.arange(T, device=quiz.device).unsqueeze(0).expand(B, -1)

        encoder_input = self.dropout(
            self.quiz_embedding(quiz)
            + self.category_embedding(self.quiz_to_category[quiz])
            + self.encoder_position(positions)
        )

        # R^e = [S^e, R^e_0, ..., R^e_{T-2}], and the timings likewise.
        responses = self.response_proj(self.encode_responses(interaction[:, :-1]))
        start = self.start_token.view(1, 1, -1).expand(B, 1, -1)
        is_start = positions == 0
        shifted = torch.cat([timing.new_zeros(B, 1, 2), timing[:, :-1]], dim=1)
        decoder_input = self.dropout(
            torch.cat([start, responses], dim=1)
            + self.decoder_position(positions)
            + self.elapsed_embedding(shifted[..., ELAPSED], is_start)
            + self.lag_embedding(shifted[..., LAG], is_start)
        )

        encoded = encoder_input
        for layer in self.encoder_layers:
            encoded = layer(encoded)
        #end for

        decoded = decoder_input
        for layer in self.decoder_layers:
            decoded = layer(decoded, encoded)
        #end for

        return self.output(self.norm_out(decoded)).transpose(0, 1)  # (T, B, N)
    #end forward
#end SaintPlus


def max_trace_length(data):
    """The longest trace over every split of prepare_data's output, which the
    positional tables must cover."""
    return max(s["quiz_ids"].shape[0] for split in data[3:] for s in split.students)
#end max_trace_length


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = prepare_data(args, device)
    num_tags, _, answer_mask = data[:3]

    model = SaintPlus(
        num_tags, answer_mask.shape[0], load_pickle("bundle_part.pkl"), max_trace_length(data),
        d_model=args.d_model, num_heads=args.num_heads, num_layers=args.num_layers,
        d_ff=args.d_ff if args.d_ff > 0 else 4 * args.d_model, dropout=args.dropout,
        elapsed_mode=args.elapsed_embedding, lag_mode=args.lag_embedding, log_tau=args.tau,
    ).to(device)

    fit_and_test(model, data, args, device, MODEL_PATH)
#end main


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train SAINT+ (arXiv:2010.12042) on preprocess_ednet.py's EdNet-KT3 data.")
    add_shared_args(parser, MODEL_PATH)
    parser.set_defaults(lr=LR)
    parser.add_argument(
        "--d-model", "--hidden-size", dest="d_model", type=int, default=D_MODEL,
        help="Model (hidden) width of every embedding and Transformer layer. --hidden-size is an "
             f"alias, for consistency with the other training scripts. Default: {D_MODEL} "
             "(the paper uses 512).")
    parser.add_argument("--num-heads", type=int, default=NUM_HEADS)
    parser.add_argument("--num-layers", type=int, default=NUM_LAYERS,
                        help=f"Default: {NUM_LAYERS} (the paper uses 4).")
    parser.add_argument(
        "--d-ff", type=int, default=0,
        help="Feed-forward width. Default (0): 4 * --d-model. Not specified by the paper.")
    parser.add_argument("--dropout", type=float, default=DROPOUT,
                        help=f"Default: {DROPOUT} (the paper uses 0.0).")
    parser.add_argument(
        "--elapsed-embedding", choices=["continuous", "categorical"], default="continuous",
        help="Elapsed time embedding (paper section 4.2.1). Its Table 3 finds continuous best.")
    parser.add_argument(
        "--lag-embedding", choices=["continuous", "categorical"], default="categorical",
        help="Lag time embedding (paper section 4.2.2). Its Table 3 finds categorical best.")
    return parser.parse_args()
#end parse_args


if __name__ == "__main__":
    main()
#end if
