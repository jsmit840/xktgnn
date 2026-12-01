import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gkt import (LOG_TAU, CORRECT, INCORRECT, STUDIED, FEEDBACK, STUDIED_FEEDBACK, PROFILE_SIZE, add_shared_args,
                  prepare_data, fit_and_test)
from .concept_space import model_path as default_model_path

# SAINT+ (Shin, Shim, Yu, Lee, Kim & Choi, "SAINT+: Integrating Temporal
# Features for EdNet Correctness Prediction", LAK21,
# https://arxiv.org/pdf/2010.12042), adapted from
# assistments/assistments_saint_plus.py to the synthetic data produced by
# generate_xktsim.py, using gkt.py's data, objective and training loop so the
# numbers are directly comparable with GKT's.
#
# A Transformer encoder-decoder that processes exercise information and
# student response information in separate streams:
#
#   encoder input   E^e_t = quiz embedding + quiz category embedding +
#                   position embedding. The "exercise" at step t is the quiz
#                   given then (or a "no quiz" token), and its category is the
#                   sphere third that quiz covers (generate_xktsim tests
#                   SPHERE_THIRDS[i // 2] in quiz i), standing in for EdNet's
#                   "part". When quizzes happen is fixed by the course, not by
#                   the student, so step t's quiz is visible at step t.
#   decoder input   R^e = [S^e, R^e_0, ..., R^e_{T-2}], the *shifted*
#                   response sequence. R^e_t is everything the student did at
#                   step t -- the correct / incorrect / studied / feedback
#                   events of every active concept, from
#                   gkt.build_interactions -- as a multi-hot through a linear
#                   layer, i.e. the sum of one embedding per (concept, event),
#                   plus a position embedding. STUDIED_FEEDBACK sets both the
#                   studied and the feedback slot, as GKTModel._step sums its
#                   studied and feedback embeddings. This is the
#                   multi-concept analogue of the paper's single correctness
#                   embedding.
#
# The shift keeps gkt.py's convention: logits[t] may see the quiz at step t
# but only interactions 0..t-1, so it predicts labels[t] and scores step t's
# quiz answers before the student's responses at t are folded in.
#
# Differences from assistments/assistments_saint_plus.py:
#   * Output is one logit per concept (every misconception and sphere, in
#     labels' mis-then-sphere order) at every step instead of one logit for
#     the current exercise, trained on gkt.py's answer loss (plus the
#     calc_labels BCE with --base-loss) rather than next-response BCE.
#   * Every student is one T-step window (generate_xktsim.TIMESTEPS), so there
#     is no windowing and no padding.
#   * Training uses gkt.train: AdamW with ReduceLROnPlateau and early stopping
#     on validation loss, not the paper's 4000-step warmup schedule with
#     selection on AUC -- the whole training split is a handful of batches
#     per epoch, so a 4000-step warmup would span hundreds of epochs.
#   * Model sizes default far below the paper's (section 5.3: d_model 512,
#     4 layers, dropout 0.0), which is sized for EdNet's 600K+ students; the
#     paper's values are still available through the flags.
#   * Every encoder and decoder FFN also takes the student profile (see
#     gkt.prepare_data), concatenated to its layer-normed input. The residual
#     stream stays d_model wide. --no-profile drops it.
#
# WHAT IS MISSING RELATIVE TO THE PAPER
# -------------------------------------
# As with ASSISTments, SAINT+'s two temporal features -- elapsed time
# (section 4.2.1) and lag time (section 4.2.2) -- cannot be computed:
# generate_xktsim.py produces ordered timesteps with no notion of how long a
# step took or how much time passed between them. Both embeddings are
# therefore absent and this file is, exactly, SAINT (Choi et al.,
# arXiv:2002.07033). The class keeps the name SaintPlus so it lines up with
# the ASSISTments and Junyi counterparts of this file.

D_MODEL = 64
NUM_LAYERS = 2
NUM_HEADS = 4
D_FF = 4 * D_MODEL
DROPOUT = 0.1

# Section 5.3: "we use Adam optimizer with lr = 0.001".
LR = 0.001

# generate_xktsim.py's quiz i covers SPHERE_THIRDS[i // 2].
QUIZZES_PER_CATEGORY = 2

# Per-concept slots of the decoder's response multi-hot: correct, incorrect,
# studied, feedback. See SaintPlus.encode_responses.
NUM_RESPONSE_SLOTS = 4

MODEL_PATH = default_model_path("saint_plus.pt")


class FeedForward(nn.Module):
    """FFN(x) = ReLU([x, p] W1 + b1) W2 + b2 (section 4.1), with the student
    profile p appended to the input."""

    def __init__(self, d_model, d_ff, dropout, profile_size):
        super().__init__()
        self.fc1 = nn.Linear(d_model + profile_size, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    #end __init__

    def forward(self, x, profile):
        return self.fc2(self.dropout(F.relu(self.fc1(torch.cat([x, profile], dim=-1)))))
    #end forward
#end FeedForward


class EncoderLayer(nn.Module):
    """Section 4.1, pre-layer-norm with an upper triangular mask:

        M = X + Multihead(LayerNorm(X, X, X))
        O = M + FFN(LayerNorm(M), profile)
    """

    def __init__(self, d_model, num_heads, d_ff, dropout, profile_size):
        super().__init__()
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout, profile_size)
        self.dropout = nn.Dropout(dropout)
    #end __init__

    def forward(self, x, mask, profile):
        h = self.norm_attn(x)
        attended, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        m = x + self.dropout(attended)
        return m + self.dropout(self.ffn(self.norm_ffn(m), profile))
    #end forward
#end EncoderLayer


class DecoderLayer(nn.Module):
    """Section 4.1, pre-layer-norm with both attention sub-layers masked
    upper-triangularly, so decoder position t sees encoder outputs 0..t:

        M1 = X + Multihead(LayerNorm(X, X, X))
        M2 = M1 + Multihead(LayerNorm(M1), O^enc, O^enc)
        O  = M2 + FFN(LayerNorm(M2), profile)
    """

    def __init__(self, d_model, num_heads, d_ff, dropout, profile_size):
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_cross = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout, profile_size)
        self.dropout = nn.Dropout(dropout)
    #end __init__

    def forward(self, x, encoder_output, mask, profile):
        h = self.norm_self(x)
        attended, _ = self.self_attn(h, h, h, attn_mask=mask, need_weights=False)
        m1 = x + self.dropout(attended)

        h2 = self.norm_cross(m1)
        crossed, _ = self.cross_attn(h2, encoder_output, encoder_output,
                                     attn_mask=mask, need_weights=False)
        m2 = m1 + self.dropout(crossed)

        return m2 + self.dropout(self.ffn(self.norm_ffn(m2), profile))
    #end forward
#end DecoderLayer


class SaintPlus(nn.Module):
    def __init__(self, num_concepts, num_quizzes, max_seq_len, d_model=D_MODEL, num_heads=NUM_HEADS,
                 num_layers=NUM_LAYERS, d_ff=D_FF, dropout=DROPOUT, answer_head="product",
                 profile_size=PROFILE_SIZE, log_tau=LOG_TAU):
        super().__init__()
        self.num_concepts = num_concepts
        self.max_seq_len = max_seq_len
        self.answer_head = answer_head

        # quiz_ids == -1 (no quiz this step) maps to its own "no quiz" row in
        # both tables. It is a real token, not padding: steps without a quiz
        # still produce predictions.
        num_categories = -(-num_quizzes // QUIZZES_PER_CATEGORY)
        self.no_quiz = num_quizzes
        category = torch.cat([
            torch.arange(num_quizzes) // QUIZZES_PER_CATEGORY,
            torch.tensor([num_categories]),
        ])
        self.register_buffer("quiz_to_category", category, persistent=False)

        self.quiz_embedding = nn.Embedding(num_quizzes + 1, d_model)
        self.category_embedding = nn.Embedding(num_categories + 1, d_model)
        self.encoder_position = nn.Embedding(max_seq_len, d_model)

        # Sum of one embedding per (concept, event) active at a step; see the
        # module docstring. Misconceptions are never studied and never get
        # feedback, so those columns go unused.
        self.response_proj = nn.Linear(NUM_RESPONSE_SLOTS * num_concepts, d_model)
        self.start_token = nn.Parameter(torch.randn(d_model) * 0.02)  # S^e
        self.decoder_position = nn.Embedding(max_seq_len, d_model)

        self.encoder_layers = nn.ModuleList(
            EncoderLayer(d_model, num_heads, d_ff, dropout, profile_size) for _ in range(num_layers))
        self.decoder_layers = nn.ModuleList(
            DecoderLayer(d_model, num_heads, d_ff, dropout, profile_size) for _ in range(num_layers))

        # Closing layer norm of the pre-LN stack, as in assistments_saint_plus.py.
        self.norm_out = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, num_concepts)

        self.dropout = nn.Dropout(dropout)

        # Score of the "I don't know" answer slot and soft-min temperature,
        # used by gkt.answer_scores exactly as for GKTModel. log tau is fixed
        # at --tau (a buffer, not trained).
        self.idk_bias = nn.Parameter(torch.zeros(1))
        self.register_buffer("log_tau", torch.full((1,), float(log_tau)))
    #end __init__

    def causal_mask(self, seq_len, device):
        """True above the diagonal = disallowed, for nn.MultiheadAttention's
        boolean attn_mask (section 4.1)."""
        return torch.ones((seq_len, seq_len), dtype=torch.bool, device=device).triu(diagonal=1)
    #end causal_mask

    def encode_responses(self, interaction):
        """interaction (B, T, N) long -> (B, T, 4N) multi-hot with slot
        s * N + k set iff concept k had event s (correct, incorrect, studied,
        feedback) at that step. STUDIED_FEEDBACK sets both studied and
        feedback; INACTIVE sets nothing."""
        B, T, N = interaction.shape
        x = torch.stack([
            interaction == CORRECT,
            interaction == INCORRECT,
            (interaction == STUDIED) | (interaction == STUDIED_FEEDBACK),
            (interaction == FEEDBACK) | (interaction == STUDIED_FEEDBACK),
        ], dim=2)  # (B, T, 4, N)
        return x.reshape(B, T, NUM_RESPONSE_SLOTS * N).to(self.output.weight.dtype)
    #end encode_responses

    def forward(self, interaction, quiz_ids, profile):
        """interaction: (T, B, N) long, see gkt.build_interactions.
        quiz_ids: (T, B) long, the quiz given at each step (-1 = none).
        profile: (T, B, P) float, the student profile (gkt.prepare_data).

        Returns logits (T, B, N) where logits[t] sees quizzes 0..t and
        interactions 0..t-1."""
        interaction = interaction.transpose(0, 1)  # (B, T, N)
        quiz = quiz_ids.transpose(0, 1)
        profile = profile.transpose(0, 1)  # (B, T, P)
        quiz = torch.where(quiz < 0, torch.full_like(quiz, self.no_quiz), quiz)

        B, T = quiz.shape
        positions = torch.arange(T, device=quiz.device).unsqueeze(0).expand(B, -1)
        mask = self.causal_mask(T, quiz.device)

        encoder_input = self.dropout(
            self.quiz_embedding(quiz)
            + self.category_embedding(self.quiz_to_category[quiz])
            + self.encoder_position(positions)
        )

        # R^e = [S^e, R^e_0, ..., R^e_{T-2}].
        responses = self.response_proj(self.encode_responses(interaction[:, :-1]))
        start = self.start_token.view(1, 1, -1).expand(B, 1, -1)
        decoder_input = self.dropout(
            torch.cat([start, responses], dim=1)
            + self.decoder_position(positions)
        )

        encoded = encoder_input
        for layer in self.encoder_layers:
            encoded = layer(encoded, mask, profile)
        #end for

        decoded = decoder_input
        for layer in self.decoder_layers:
            decoded = layer(decoded, encoded, mask, profile)
        #end for

        return self.output(self.norm_out(decoded)).transpose(0, 1)  # (T, B, N)
    #end forward
#end SaintPlus


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = prepare_data(args, device)
    num_mis, num_sphere, _, answer_mask, train_tensors = data[:5]
    max_seq_len = train_tensors[0].shape[1]

    model = SaintPlus(
        num_mis + num_sphere, answer_mask.shape[0], max_seq_len,
        d_model=args.d_model, num_heads=args.num_heads, num_layers=args.num_layers,
        d_ff=args.d_ff if args.d_ff > 0 else 4 * args.d_model, dropout=args.dropout,
        answer_head=args.answer_head, profile_size=train_tensors[-1].shape[-1], log_tau=args.tau,
    ).to(device)

    fit_and_test(model, data, args, device, MODEL_PATH)
#end main


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train SAINT (arXiv:2010.12042's SAINT+ without its two temporal features, which "
                    "generate_xktsim.py cannot supply -- see the module docstring) on "
                    "generate_xktsim.py's synthetic data.")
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
    return parser.parse_args()
#end parse_args


if __name__ == "__main__":
    main()
#end if
