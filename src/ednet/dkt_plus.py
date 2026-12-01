import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_float32_matmul_precision('high')

from .gkt import (
    EXPOSURE_FEATURE, FEEDBACK_FEATURE, DISPLAYED_FEATURE, ASKED_FEATURE, LOG_TAU, add_shared_args, prepare_data,
    fit_and_test,
)

# DKT+ (Yeung & Yeung, "Addressing Two Problems in Deep Knowledge Tracing via
# Prediction-Consistent Regularization", L@S 2018, https://arxiv.org/pdf/1806.02180),
# adapted from xktsim/dkt_plus.py to EdNet-KT3 as preprocessed by
# preprocess_ednet.py, using gkt.py's data, objective and training loop so the
# numbers are directly comparable with GKT's.
#
# Differences from xktsim/dkt_plus.py:
#   * Concepts are EdNet's tags, with no misconceptions, so every block of
#     build_inputs' multi-hot is N wide:
#       displayed     (N): some question on tag k was answered correctly at t.
#       not displayed (N): tag k was asked at t but every question on it was
#                          answered incorrectly.
#       exposed       (N): tag k had a lecture or an explanation at t.
#       feedback      (N): tag k had an explanation at t.
#   * The objective is gkt.py's EdNet one: cross-entropy over each question's
#     correct / incorrect answer slots, with no --base-loss. The paper's
#     regularizers are kept and added to it during training (see
#     regularization); the waviness terms skip the padding after a trace.
#   * There is no student profile.

HIDDEN_SIZE = 100
DROPOUT = 0.2

# The paper's own reported hyperparameters (section 5.2, ASSISTments2009):
# lambda_r = 0.1, lambda_w1 = 0.003, lambda_w2 = 3.0.
LAMBDA_R = 0.1
LAMBDA_W1 = 0.003
LAMBDA_W2 = 3.0

MODEL_PATH = os.path.join("data", "models", "ednet", "dkt_plus.pt")


def build_inputs(sphere):
    """sphere: (..., N, NUM_FEATURES) from gkt.sphere_features. Returns
    (..., 4N) float: the concatenated [displayed, asked but not displayed,
    exposed, feedback] boolean vectors described in the module docstring."""
    asked = sphere[..., ASKED_FEATURE] > 0
    displayed = (sphere[..., DISPLAYED_FEATURE] > 0) & asked
    not_displayed = asked & ~displayed
    feedback = sphere[..., FEEDBACK_FEATURE] > 0
    exposed = (sphere[..., EXPOSURE_FEATURE] > 0) | feedback

    return torch.cat([displayed, not_displayed, exposed, feedback], dim=-1).float()
#end build_inputs


class DKTPlusModel(nn.Module):
    """Single-layer LSTM over build_inputs' multi-hot inputs, with a linear
    output layer producing one logit per tag at every step."""

    def __init__(self, num_concepts, hidden_size=HIDDEN_SIZE, dropout=DROPOUT,
                 lambda_r=LAMBDA_R, lambda_w1=LAMBDA_W1, lambda_w2=LAMBDA_W2, log_tau=LOG_TAU):
        super().__init__()
        self.num_concepts = num_concepts
        self.hidden_size = hidden_size
        self.lambda_r = lambda_r
        self.lambda_w1 = lambda_w1
        self.lambda_w2 = lambda_w2

        self.lstm = nn.LSTM(4 * num_concepts, hidden_size)
        # Learned initial hidden/cell state, as in assistments_dkt_plus.py.
        self.h0_init = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.01)
        self.c0_init = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.01)

        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_size, num_concepts)

        # Score of the INCORRECT_SLOT answer and soft-min temperature, used
        # by gkt.answer_scores exactly as for GKTModel.
        self.incorrect_bias = nn.Parameter(torch.zeros(1))
        # log tau, fixed at --tau rather than learned. A buffer so it
        # still follows the model's device and is saved in its state_dict.
        self.register_buffer("log_tau", torch.full((1,), float(log_tau)))
    #end __init__

    def forward(self, interaction, quiz_ids, timing):
        """interaction: (T, B, 4N) float, see build_inputs. quiz_ids and
        timing are unused; they are accepted so every EdNet model shares
        gkt.py's call. Returns logits (T, B, N) where logits[t] is computed
        from the state after steps 0..t-1."""
        B = interaction.shape[1]

        h0 = self.h0_init.expand(-1, B, -1).contiguous()
        c0 = self.c0_init.expand(-1, B, -1).contiguous()
        out, _ = self.lstm(interaction, (h0, c0))  # out[t]: after step t

        # Step t's prediction sees only steps 0..t-1: the initial state, then
        # every output but the last.
        h = torch.cat([h0, out[:-1]], dim=0)
        return self.out_proj(self.dropout(h))
    #end forward

    def regularization(self, logits, interaction, step_mask):
        """lambda_r * r-loss + lambda_w1 * w1-loss + lambda_w2 * w2-loss (see
        xktsim/dkt_plus.py), added to the shared objective by
        gkt.train_one_epoch. y_t, the output after consuming step t, is
        logits[t+1], so the last step's interactions have no y_t to
        reconstruct them and are skipped. step_mask (T, B) marks each trace's
        own steps; the waviness terms only compare y_t with y_{t+1} where
        step t+1 is one of them."""
        N = self.num_concepts
        y_logits = logits[1:]  # (T-1, B, N): y_0 .. y_{T-2}
        displayed = interaction[:-1, :, :N]
        not_displayed = interaction[:-1, :, N:2 * N]

        # r-loss: y_t at each tag quizzed at step t vs whether it was
        # displayed. Padding has no quizzed tags.
        quizzed = displayed + not_displayed
        r_bce = F.binary_cross_entropy_with_logits(y_logits, displayed, reduction='none')
        r_loss = (r_bce * quizzed).sum() / (quizzed.sum() + 1e-8)

        # w1/w2-loss: frame-to-frame movement of the full predicted-mastery
        # vector y_t, averaged over consecutive real pairs and tags.
        y = torch.sigmoid(y_logits)
        diff = y[1:] - y[:-1]  # (T-2, B, N): y_{t+1} - y_t
        pair = step_mask[1:-1].unsqueeze(-1).to(diff.dtype)
        denom = pair.sum() * N + 1e-8
        w1_loss = (diff.abs() * pair).sum() / denom
        w2_loss = (diff ** 2 * pair).sum() / denom

        return self.lambda_r * r_loss + self.lambda_w1 * w1_loss + self.lambda_w2 * w2_loss
    #end regularization
#end DKTPlusModel


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = prepare_data(args, device, build_input=build_inputs)
    num_tags = data[0]

    model = DKTPlusModel(
        num_tags, args.hidden_size, args.dropout,
        lambda_r=args.lambda_r, lambda_w1=args.lambda_w1, lambda_w2=args.lambda_w2, log_tau=args.tau).to(device)

    fit_and_test(model, data, args, device, MODEL_PATH)
#end main


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a DKTPlusModel (Yeung & Yeung 2018, DKT+) on preprocess_ednet.py's EdNet-KT3 data.")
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
