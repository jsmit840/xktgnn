import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gkt import (
    EXPOSURE_FEATURE, FEEDBACK_FEATURE, DISPLAYED_FEATURE, MIS_DISPLAYED_FEATURE, MIS_ASKED_FEATURE,
    LOG_TAU, PROFILE_SIZE, add_shared_args, prepare_data, fit_and_test,
)
from .concept_space import model_path as default_model_path

# DKT+ (Yeung & Yeung, "Addressing Two Problems in Deep Knowledge Tracing via
# Prediction-Consistent Regularization", L@S 2018, https://arxiv.org/pdf/1806.02180),
# adapted from assistments/assistments_dkt_plus.py to the synthetic data
# produced by generate_xktsim.py, using gkt.py's data, objective and training
# loop so the numbers are directly comparable with GKT's.
#
# Differences from assistments/assistments_dkt_plus.py:
#   * Concepts are every misconception and sphere (NUM_MIS + NUM_SPHERE, in
#     the same mis-then-sphere order as `labels`), and any number of spheres
#     can be active in one step. The paper's compressed one-hot over
#     (concept, correct) becomes the concatenation of three boolean vectors
#     (see build_inputs):
#       displayed     (N):          concept k was displayed at a quiz at t.
#       not displayed (N):          concept k was asked about at a quiz at t
#                                   but not displayed.
#       exposed       (NUM_SPHERE): sphere s was exposed or received quiz
#                                   feedback at t.
#       feedback      (NUM_SPHERE): sphere s received quiz feedback at t.
#     Unlike gkt.build_interactions, a sphere quizzed at t can also be
#     exposed at t, so the slots are not mutually exclusive.
#   * logits[t] predicts labels[t] from the LSTM state *before* step t's
#     interactions are folded in (gkt.py's convention): logits[0] comes from
#     the learned initial state and logits[t] from the LSTM output after step
#     t-1. The paper's y_t, the output after consuming interaction t, is
#     therefore logits[t+1].
#   * The paper's l-loss (predict the next interaction) is replaced by
#     gkt.py's objective: the cross-entropy over picked quiz answers, plus the
#     calc_labels BCE with --base-loss. The paper's regularizers are kept and
#     added to it during training (see regularization):
#       r-loss:  y_t at every sphere quizzed at step t vs whether it was
#                answered correctly -- the output should reconstruct the
#                interaction it was just given.
#       w1-loss: mean_t ||y_{t+1} - y_t||_1 over all concepts.
#       w2-loss: mean_t ||y_{t+1} - y_t||_2^2 over all concepts.
#     Validation loss and early stopping use the shared objective only, as for
#     GKT.
#   * The output layer also takes the student profile (see
#     gkt.prepare_data), concatenated to the LSTM state. --no-profile drops
#     it.

HIDDEN_SIZE = 100
DROPOUT = 0.2

# The paper's own reported hyperparameters (section 5.2, ASSISTments2009):
# lambda_r = 0.1, lambda_w1 = 0.003, lambda_w2 = 3.0.
LAMBDA_R = 0.1
LAMBDA_W1 = 0.003
LAMBDA_W2 = 3.0

MODEL_PATH = default_model_path("dkt_plus.pt")


def build_inputs(sphere_input, mis_input, asked):
    """sphere_input: (S, T, NUM_SPHERE, F) and mis_input (S, T, NUM_MIS, F')
    from generate_xktsim.build_inputs; asked: (S, T, NUM_SPHERE) from
    generate_xktsim.compute_asked.

    Returns (S, T, 2 * (NUM_MIS + NUM_SPHERE) + 2 * NUM_SPHERE) float: the
    concatenated [displayed, asked but not displayed, exposed, feedback] boolean
    vectors described in the module docstring, the first two in
    mis-then-sphere order."""
    sphere_asked = asked > 0
    sphere_displayed = (sphere_input[..., DISPLAYED_FEATURE] > 0) & sphere_asked
    mis_asked = mis_input[..., MIS_ASKED_FEATURE] > 0
    mis_displayed = (mis_input[..., MIS_DISPLAYED_FEATURE] > 0) & mis_asked

    displayed = torch.cat([mis_displayed, sphere_displayed], dim=2)
    not_displayed = torch.cat([mis_asked, sphere_asked], dim=2) & ~displayed
    feedback = sphere_input[..., FEEDBACK_FEATURE] > 0
    exposed = (sphere_input[..., EXPOSURE_FEATURE] > 0) | feedback

    return torch.cat([displayed, not_displayed, exposed, feedback], dim=2).float()
#end build_inputs


class DKTPlusModel(nn.Module):
    """Single-layer LSTM over build_inputs' multi-hot inputs, with a linear
    output layer over [LSTM state, student profile] producing one logit per
    concept at every step."""

    def __init__(self, num_concepts, num_sphere, hidden_size=HIDDEN_SIZE, dropout=DROPOUT, answer_head="product",
                 lambda_r=LAMBDA_R, lambda_w1=LAMBDA_W1, lambda_w2=LAMBDA_W2, profile_size=PROFILE_SIZE,
                 log_tau=LOG_TAU):
        super().__init__()
        self.num_concepts = num_concepts
        self.hidden_size = hidden_size
        self.answer_head = answer_head
        self.lambda_r = lambda_r
        self.lambda_w1 = lambda_w1
        self.lambda_w2 = lambda_w2

        self.lstm = nn.LSTM(2 * num_concepts + 2 * num_sphere, hidden_size)
        # Learned initial hidden/cell state, as in assistments_dkt_plus.py.
        self.h0_init = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.01)
        self.c0_init = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.01)

        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_size + profile_size, num_concepts)

        # Score of the "I don't know" answer slot and soft-min temperature,
        # used by gkt.answer_scores exactly as for GKTModel. log tau is fixed
        # at --tau (a buffer, not trained).
        self.idk_bias = nn.Parameter(torch.zeros(1))
        self.register_buffer("log_tau", torch.full((1,), float(log_tau)))
    #end __init__

    def forward(self, interaction, quiz_ids, profile):
        """interaction: (T, B, 2N + 2 * NUM_SPHERE) float, see build_inputs.
        quiz_ids is unused; it is accepted so every xktsim model
        shares gkt.py's call. profile: (T, B, P) float, see
        gkt.prepare_data. Returns logits (T, B, N) where logits[t] is
        computed from the state after steps 0..t-1."""
        B = interaction.shape[1]

        h0 = self.h0_init.expand(-1, B, -1).contiguous()
        c0 = self.c0_init.expand(-1, B, -1).contiguous()
        out, _ = self.lstm(interaction, (h0, c0))  # out[t]: after step t

        # Step t's prediction sees only steps 0..t-1: the initial state, then
        # every output but the last.
        h = torch.cat([h0, out[:-1]], dim=0)
        return self.out_proj(torch.cat([self.dropout(h), profile], dim=-1))
    #end forward

    def regularization(self, logits, interaction):
        """lambda_r * r-loss + lambda_w1 * w1-loss + lambda_w2 * w2-loss (see
        the module docstring), added to the shared objective by
        gkt.train_one_epoch. y_t, the output after consuming step t, is
        logits[t+1], so the last step's interactions have no y_t to
        reconstruct them and are skipped."""
        N = self.num_concepts
        y_logits = logits[1:]  # (T-1, B, N): y_0 .. y_{T-2}
        displayed = interaction[:-1, :, :N]
        not_displayed = interaction[:-1, :, N:2 * N]

        # r-loss: y_t at each concept quizzed at step t vs whether it was
        # displayed.
        quizzed = displayed + not_displayed
        r_bce = F.binary_cross_entropy_with_logits(y_logits, displayed, reduction='none')
        r_loss = (r_bce * quizzed).sum() / (quizzed.sum() + 1e-8)

        # w1/w2-loss: frame-to-frame movement of the full predicted-mastery
        # vector y_t, averaged over consecutive pairs and concepts.
        y = torch.sigmoid(y_logits)
        diff = y[1:] - y[:-1]
        w1_loss = diff.abs().mean()
        w2_loss = (diff ** 2).mean()

        return self.lambda_r * r_loss + self.lambda_w1 * w1_loss + self.lambda_w2 * w2_loss
    #end regularization
#end DKTPlusModel


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = prepare_data(args, device, build_input=build_inputs)
    num_mis, num_sphere, _, _, train_tensors = data[:5]

    model = DKTPlusModel(
        num_mis + num_sphere, num_sphere, args.hidden_size, args.dropout, answer_head=args.answer_head,
        lambda_r=args.lambda_r, lambda_w1=args.lambda_w1, lambda_w2=args.lambda_w2,
        profile_size=train_tensors[-1].shape[-1], log_tau=args.tau).to(device)

    fit_and_test(model, data, args, device, MODEL_PATH)
#end main


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a DKTPlusModel (Yeung & Yeung 2018, DKT+) on generate_xktsim.py's synthetic data.")
    add_shared_args(parser, MODEL_PATH)
    parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument(
        "--lambda-r", type=float, default=LAMBDA_R,
        help=f"Weight of the reconstruction regularization term (r-loss). Default: {LAMBDA_R}.")
    parser.add_argument(
        "--lambda-w1", type=float, default=LAMBDA_W1,
        help=f"Weight of the L1 waviness regularization term (w1-loss). Default: {LAMBDA_W1}.")
    parser.add_argument(
        "--lambda-w2", type=float, default=LAMBDA_W2,
        help=f"Weight of the L2 waviness regularization term (w2-loss). Default: {LAMBDA_W2}.")
    return parser.parse_args()
#end parse_args


if __name__ == "__main__":
    main()
#end if
