import argparse
import copy
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import TensorDataset, DataLoader

from .assistments_train import (
    select_and_split_students, sort_by_trace_length, PATIENCE,
    halve_students, latter_half_mask, minority_f1, HALF_HELP, OOD_HELP, ood_path,
)

# DKT+ (Yeung & Yeung, "Addressing Two Problems in Deep Knowledge Tracing via
# Prediction-Consistent Regularization", L@S 2018, https://arxiv.org/pdf/1806.02180).
#
# Concepts are ASSISTments "topics", i.e. skills (matching
# assistments_model.py's/gkt.py's granularity).
# At each time step the student answers exactly one topic; DKT+ encodes that
# single (topic, correct) interaction as a compressed one-hot vector and feeds
# the sequence through a single LSTM -- there is no graph/adjacency of any
# kind involved (unlike assistments_model.py's RGCN-augmented recurrence or GKT's
# per-step neighbor aggregation), so, unlike those, the whole sequence can be
# processed with one batched nn.LSTM call rather than a Python-level
# per-timestep loop.
#
# The sigmoid of the LSTM's per-step output layer, y_t in R^num_topics, is
# trained with the paper's four-term objective (loss_func below):
#   l-loss:  y_t^{q_{t+1}} vs a_{t+1}  -- the standard DKT next-interaction
#            prediction task.
#   r-loss:  y_t^{q_t} vs a_t          -- "reconstruction": y_t should also
#            be consistent with the very interaction (q_t, a_t) that was just
#            fed in to produce it (this is the paper's fix for DKT's failure
#            to reconstruct the input it was just given).
#   w1-loss: mean_t ||y_{t+1} - y_t||_1 over all topics -- L1 waviness
#            regularization, penalizing large frame-to-frame swings in the
#            predicted mastery of topics the student didn't just touch.
#   w2-loss: mean_t ||y_{t+1} - y_t||_2^2 over all topics -- L2 waviness
#            regularization (same motivation as w1-loss, squared).

print(f"TRAINING WITH CUDA: {torch.cuda.is_available()}", flush=True)

HIDDEN_SIZE = 100
DROPOUT = 0.2

# The paper's own reported hyperparameters (section 5.2, ASSISTments2009):
# lambda_r = 0.1, lambda_w1 = 0.003, lambda_w2 = 3.0.
LAMBDA_R = 0.1
LAMBDA_W1 = 0.003
LAMBDA_W2 = 3.0

EPOCHS = 200
LR = 0.01
BATCH_SIZE = 32

# See assistments_train.py's MAX_SEQ_LEN comment: ASSISTments per-student
# sequence lengths are extremely long-tailed. DKT+'s single nn.LSTM call has no
# quadratic-in-seq cost the way assistments_model.py's causal attention does, but
# every sequence in a split is still padded to its longest member, so one
# uncapped outlier still wastes a lot of compute/memory across the whole
# batch.
MAX_SEQ_LEN = 200

MODEL_PATH = os.path.join("data", "models", "assistments", "assistments_dkt_plus.pt")
TRACES_PATH = os.path.join("data", "assistments", "traces.pt")


class DKTPlusModel(nn.Module):
    """Single-layer LSTM over compressed (topic, correct) one-hot inputs,
    with a linear output layer producing one logit per topic at every step
    (sigmoid(logit) is the paper's y_t). qa_idx = topic + num_topics *
    correct is the paper's compressed input encoding (2 * num_topics
    possible interactions); a padded step (topic == -1) gets the zero
    vector rather than a bogus one-hot for topic 0.
    """

    def __init__(self, num_topics, hidden_size=HIDDEN_SIZE, dropout=DROPOUT):
        super().__init__()
        self.num_topics = num_topics
        self.hidden_size = hidden_size
        self.input_size = 2 * num_topics

        self.lstm = nn.LSTM(self.input_size, hidden_size)
        # Learned initial hidden/cell state, mirroring assistments_model.py's
        # xKTGNNModel/GKTModel's learned-init convention rather than
        # nn.LSTM's implicit all-zeros default.
        self.h0_init = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.01)
        self.c0_init = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.01)

        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_size, num_topics)
    #end __init__

    def forward(self, concept, correct):
        """concept: (T, B) long, topic answered at each step (-1 = padding).
        correct: (T, B) long/bool, whether that step's answer was correct
        (any value at padded steps -- masked out below by concept == -1).

        Returns logits (T, B, num_topics): logits[t] is produced from the
        hidden state after consuming interaction t, i.e. the paper's y_t
        (pre-sigmoid) -- used both to predict interaction t+1 (l-loss) and
        to reconstruct interaction t itself (r-loss); see loss_func.
        """
        T, B = concept.shape
        N = self.num_topics

        concept_clamped = concept.clamp(min=0)
        correct_clamped = correct.long().clamp(min=0, max=1)
        qa_idx = concept_clamped + N * correct_clamped  # (T, B) in [0, 2N)

        x = F.one_hot(qa_idx, num_classes=2 * N).to(dtype=self.out_proj.weight.dtype)
        valid_mask = (concept != -1).unsqueeze(-1).to(dtype=x.dtype)
        x = x * valid_mask

        h0 = self.h0_init.expand(-1, B, -1).contiguous()
        c0 = self.c0_init.expand(-1, B, -1).contiguous()
        out, _ = self.lstm(x, (h0, c0))  # (T, B, H)
        out = self.dropout(out)

        return self.out_proj(out)  # (T, B, N)
    #end forward
#end DKTPlusModel


def build_padded_tensors(students, student_ids, max_seq_len: Optional[int] = MAX_SEQ_LEN):
    """Right-pads each selected student's (concept, correct) sequence to the
    split's longest member (capped at max_seq_len, truncating from the
    start -- see assistments_train.build_padded_tensors for why).

    Unlike gkt.py's build_padded_tensors, this does not pre-shift into
    separate target_concept/target_correct tensors: DKT+'s loss needs both
    the current-step view (r-loss, waviness) and the next-step view
    (l-loss) of the same (concept, correct, valid) triple, so the shift is
    done on the fly in loss_func/next_step_targets instead.

    Returns:
      concept: (max_len, batch) long -- topic answered at each step, -1 at
        padded steps (read from traces.pt's per-step `concept` field, exactly
        one topic per step -- mirrors
        assistments_answer_train.build_answer_tensors).
      correct: (max_len, batch) long -- 0/1, whether that step's answer was
        correct (traces.pt's per-step labels_correct).
      valid: (max_len, batch) bool -- True at real (non-padded) steps.
    """
    seqs = [students[sid] for sid in student_ids]
    batch = len(seqs)
    max_len = max((s["exposure"].shape[0] for s in seqs), default=0)
    if max_seq_len is not None:
        max_len = min(max_len, max_seq_len)
    #end if

    concept = torch.full((max_len, batch), -1, dtype=torch.long)
    correct = torch.zeros((max_len, batch), dtype=torch.long)
    valid = torch.zeros((max_len, batch), dtype=torch.bool)

    for i, s in enumerate(seqs):
        T = min(s["exposure"].shape[0], max_len)
        concept[:T, i] = s["concept"][:T]
        correct[:T, i] = s["labels_correct"][:T].long()
        valid[:T, i] = True
    #end for

    return concept, correct, valid
#end build_padded_tensors


def gather_topic_logit(logits, concept):
    """logits: (T, B, N). Gathers logits[t, b, concept[t, b]] for every
    (t, b) (concept clamped to a valid index first -- callers mask out
    padded/invalid steps separately)."""
    concept_clamped = concept.clamp(min=0)
    return torch.gather(logits, 2, concept_clamped.unsqueeze(-1)).squeeze(-1)
#end gather_topic_logit


def next_step_targets(concept, correct, valid):
    """Shifts (concept, correct, valid) one step into the future: element t
    of the returned tensors describes interaction t+1. next_valid[t] is
    True only when both step t and step t+1 are real (non-padded)
    interactions, i.e. there's an actual "next" answer for step t's output
    to be scored against."""
    return concept[1:], correct[1:], valid[1:] & valid[:-1]
#end next_step_targets


def loss_func(logits, concept, correct, valid, lambda_r=LAMBDA_R, lambda_w1=LAMBDA_W1, lambda_w2=LAMBDA_W2,
              scored=None):
    """DKT+'s four-term objective (see module docstring). Returns
    (total, l_loss, r_loss, w1_loss, w2_loss); l_loss/r_loss are means of
    per-step binary cross-entropy (via BCE-with-logits, numerically
    equivalent to the paper's l(y, a) with y = sigmoid(logit)) over valid
    steps, w1_loss/w2_loss are means over valid consecutive-step pairs *and*
    topics.

    scored: optional (T, B) bool (--half's latter_half_mask, step_offset 0)
    -- restricts every term to the steps whose target interaction is marked:
    interaction t+1 for the l-loss and waviness pairs, interaction t for the
    r-loss."""
    next_concept, next_correct, next_valid = next_step_targets(concept, correct, valid)
    if scored is not None:
        valid = valid & scored
        next_valid = next_valid & scored[1:]
    #end if

    # l-loss: y_t^{q_{t+1}} vs a_{t+1}.
    next_logit = gather_topic_logit(logits[:-1], next_concept)
    l_bce = F.binary_cross_entropy_with_logits(next_logit, next_correct.float(), reduction='none')
    next_valid_f = next_valid.float()
    l_loss = (l_bce * next_valid_f).sum() / (next_valid_f.sum() + 1e-8)

    # r-loss: y_t^{q_t} vs a_t.
    cur_logit = gather_topic_logit(logits, concept)
    r_bce = F.binary_cross_entropy_with_logits(cur_logit, correct.float(), reduction='none')
    valid_f = valid.float()
    r_loss = (r_bce * valid_f).sum() / (valid_f.sum() + 1e-8)

    # w1/w2-loss: frame-to-frame movement of the full predicted-mastery
    # vector y_t, averaged over topics too (not just over valid t).
    y = torch.sigmoid(logits)
    diff = y[1:] - y[:-1]  # (T-1, B, N)
    wavy_mask = next_valid_f.unsqueeze(-1)  # (T-1, B, 1)
    wavy_denom = wavy_mask.sum() * logits.shape[-1] + 1e-8
    w1_loss = (diff.abs() * wavy_mask).sum() / wavy_denom
    w2_loss = ((diff ** 2) * wavy_mask).sum() / wavy_denom

    total = l_loss + lambda_r * r_loss + lambda_w1 * w1_loss + lambda_w2 * w2_loss
    return total, l_loss, r_loss, w1_loss, w2_loss
#end loss_func


def evaluation(next_logit, next_correct, next_valid):
    pred = (next_logit > 0)[next_valid]
    gold = next_correct[next_valid].bool()

    TP = (pred & gold).sum()
    FP = (pred & ~gold).sum()
    FN = (~pred & gold).sum()
    TN = (~pred & ~gold).sum()

    acc = (TP + TN) / (TP + FP + FN + TN)
    p, r, f1 = minority_f1(TP, FP, FN, TN)
    return acc, p, r, f1
#end evaluation


def evaluate_in_batches(model, students, student_ids, max_seq_len, batch_size, device, lambdas, half=False):
    """Runs model forward passes over student_ids in chunks, building each
    chunk's padded tensors independently (via build_padded_tensors) rather
    than pre-padding the whole split to one shared max length. student_ids
    is sorted by trace length first (sort_by_trace_length) so each chunk
    pads only to its own (similar) longest member instead of the split's
    longest overall -- see assistments_train.evaluate_in_batches for why.

    Accuracy/P/R/F1 are computed on the l-loss's next-step prediction task
    (the actual knowledge-tracing task), not the reconstruction/waviness
    terms.

    half: --half's evaluation -- whole traces in, but loss and metrics only
    over latter-half targets (see loss_func's scored)."""
    model.eval()
    loss_sum = 0.0
    loss_weight_sum = 0.0
    TP = FP = FN = TN = 0.0

    sorted_ids = sort_by_trace_length(students, student_ids)
    lambda_r, lambda_w1, lambda_w2 = lambdas

    with torch.no_grad():
        for start in range(0, len(sorted_ids), batch_size):
            chunk_ids = sorted_ids[start:start + batch_size]
            concept_b, correct_b, valid_b = build_padded_tensors(students, chunk_ids, max_seq_len)
            if device.type == "cuda":
                concept_b = concept_b.pin_memory()
                correct_b = correct_b.pin_memory()
                valid_b = valid_b.pin_memory()
            #end if
            concept_b = concept_b.to(device, non_blocking=True)
            correct_b = correct_b.to(device, non_blocking=True)
            valid_b = valid_b.to(device, non_blocking=True)

            scored = None
            if half:
                scored = latter_half_mask(students, chunk_ids, "exposure", concept_b.shape[0]).to(device)
            #end if

            logits = model(concept_b, correct_b)
            total, l_loss, r_loss, w1_loss, w2_loss = loss_func(
                logits, concept_b, correct_b, valid_b, lambda_r, lambda_w1, lambda_w2, scored=scored)

            next_concept, next_correct, next_valid = next_step_targets(concept_b, correct_b, valid_b)
            if scored is not None:
                next_valid = next_valid & scored[1:]
            #end if
            next_logit = gather_topic_logit(logits[:-1], next_concept)

            weight = next_valid.float().sum().item()
            loss_sum += total.item() * weight
            loss_weight_sum += weight

            pred = (next_logit > 0)[next_valid]
            gold = next_correct[next_valid].bool()
            TP += (pred & gold).sum().item()
            FP += (pred & ~gold).sum().item()
            FN += (~pred & gold).sum().item()
            TN += (~pred & ~gold).sum().item()
        #end for
    #end with

    valid_loss = loss_sum / (loss_weight_sum + 1e-8)

    # See assistments_train.evaluate_in_batches: converting to tensors here
    # reproduces evaluation()'s torch semantics (0/0 -> nan) for metrics
    # that are genuinely undefined on a given split, instead of crashing.
    TP, FP, FN, TN = (torch.tensor(x) for x in (TP, FP, FN, TN))
    acc = (TP + TN) / (TP + FP + FN + TN)
    p, r, f1 = minority_f1(TP, FP, FN, TN)
    return valid_loss, acc, p, r, f1
#end evaluate_in_batches


def train_one_epoch(model, loader, optimizer, device, lambdas):
    lambda_r, lambda_w1, lambda_w2 = lambdas
    total_loss = 0
    for concept, correct, valid in loader:
        concept = concept.transpose(0, 1).to(device, non_blocking=True)
        correct = correct.transpose(0, 1).to(device, non_blocking=True)
        valid = valid.transpose(0, 1).to(device, non_blocking=True)

        logits = model(concept, correct)
        loss, _, _, _, _ = loss_func(logits, concept, correct, valid, lambda_r, lambda_w1, lambda_w2)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()

        total_loss += loss.item()
    #end for
    return total_loss / len(loader)
#end train_one_epoch


def train(model, train_tensors, config, device, patience=PATIENCE):
    """Early stopping: validation loss and metrics are computed and printed
    every epoch, and the loss drives both the LR scheduler and early
    stopping. Training stops once `patience` consecutive epochs pass
    without a new best validation loss, and the returned state_dict is that
    best epoch's, not necessarily the last one run -- same scheme as
    assistments_train.train."""
    optimizer = optim.Adam(model.parameters(), lr=config["lr"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    lambdas = (config["lambda_r"], config["lambda_w1"], config["lambda_w2"])

    valid_students, valid_ids = config["valid_students"], config["valid_ids"]
    valid_loss, acc, p, r, f1 = evaluate_in_batches(
        model, valid_students, valid_ids, config["max_seq_len"], config["eval_batch_size"], device, lambdas,
        half=config["half"])
    scheduler.step(valid_loss)

    print("Initial values")
    print(f"Validation acc: {acc:.4f}, P: {p:.4f}, R: {r:.4f}, F1: {f1:.4f}")
    print(f"Validation loss: {valid_loss}")
    print("", flush=True)

    best_valid_loss = valid_loss
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    dataset = TensorDataset(*(t.transpose(0, 1) for t in train_tensors))
    loader = DataLoader(
        dataset, batch_size=config["batch_size"], shuffle=True,
        pin_memory=(device.type == "cuda"), num_workers=0)

    for epoch in range(config["epochs"]):
        model.train()
        train_loss = train_one_epoch(model, loader, optimizer, device, lambdas)

        valid_loss, acc, p, r, f1 = evaluate_in_batches(
            model, valid_students, valid_ids, config["max_seq_len"], config["eval_batch_size"], device, lambdas,
            half=config["half"])
        scheduler.step(valid_loss)

        print(f"Finished Epoch {epoch + 1}")
        print(f"Training loss (avg): {train_loss}")
        print(f"Validation acc: {acc:.4f}, P: {p:.4f}, R: {r:.4f}, F1: {f1:.4f}")
        print(f"Validation loss: {valid_loss}")
        print("", flush=True)

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(
                    f"Early stopping at epoch {epoch + 1}: no validation-loss "
                    f"improvement in {patience} epochs (best: {best_valid_loss:.4f}).",
                    flush=True,
                )
                break
            #end if
        #end if/else
    #end for

    return best_state
#end train


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    traces = torch.load(args.traces_path)
    students = traces["students"]
    num_topics = len(traces["topics"])

    train_ids, valid_ids, test_ids = select_and_split_students(students, args.num_students, args.ood)
    print(f"{len(train_ids)} train / {len(valid_ids)} valid / {len(test_ids)} test students", flush=True)

    if args.half:
        halve_students(students, train_ids, "exposure")
    #end if

    max_seq_len = args.max_seq_len if args.max_seq_len > 0 else None
    train_tensors = build_padded_tensors(students, train_ids, max_seq_len)

    # Left on CPU and moved to the GPU per minibatch (see train_one_epoch /
    # evaluate_in_batches) -- see assistments_train.py's main() for why.

    model = DKTPlusModel(num_topics, args.hidden_size, args.dropout).to(device)

    config = {
        "epochs": args.epochs, "lr": args.lr,
        "batch_size": args.batch_size, "eval_batch_size": args.eval_batch_size,
        "max_seq_len": max_seq_len,
        "lambda_r": args.lambda_r, "lambda_w1": args.lambda_w1, "lambda_w2": args.lambda_w2,
        "valid_students": students, "valid_ids": valid_ids, "half": args.half,
    }
    state_dict = train(model, train_tensors, config, device, patience=args.patience)

    model.load_state_dict(state_dict)
    lambdas = (args.lambda_r, args.lambda_w1, args.lambda_w2)
    test_loss, acc, p, r, f1 = evaluate_in_batches(
        model, students, test_ids, None, config["eval_batch_size"], device, lambdas, half=args.half)
    print(f"Test acc: {acc:.4f}, P: {p:.4f}, R: {r:.4f}, F1: {f1:.4f}")
    print(f"Test loss: {test_loss}", flush=True)

    model_path = args.model_path or ood_path(MODEL_PATH, args.ood)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(state_dict, model_path)
#end main


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a DKTPlusModel (Yeung & Yeung 2018, DKT+) on the preprocessed ASSISTments dataset.")
    parser.add_argument(
        "--num-students", type=int, default=None,
        help="Number of students to load from the dataset, split into train/valid/test using "
             "the same reproducible selection/split as assistments_train.py. Default: the entire dataset.",
    )
    parser.add_argument("--ood", action="store_true", help=OOD_HELP)
    parser.add_argument(
        "--max-seq-len", type=int, default=MAX_SEQ_LEN,
        help="Cap each student's trace to at most this many of their earliest interactions "
             "before padding. Pass 0 to disable capping. Default: {}.".format(MAX_SEQ_LEN),
    )
    parser.add_argument("--eval-batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument(
        "--patience", type=int, default=PATIENCE,
        help="Early stopping: training stops once this many consecutive epochs pass without "
             "a new best validation loss, and the best epoch's weights are tested/saved. "
             f"Default: {PATIENCE}.",
    )
    parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument(
        "--lambda-r", type=float, default=LAMBDA_R,
        help=f"Weight of the reconstruction regularization term (r-loss). Default: {LAMBDA_R}.",
    )
    parser.add_argument(
        "--lambda-w1", type=float, default=LAMBDA_W1,
        help=f"Weight of the L1 waviness regularization term (w1-loss). Default: {LAMBDA_W1}.",
    )
    parser.add_argument(
        "--lambda-w2", type=float, default=LAMBDA_W2,
        help=f"Weight of the L2 waviness regularization term (w2-loss). Default: {LAMBDA_W2}.",
    )
    parser.add_argument("--half", action="store_true", help=HALF_HELP)
    parser.add_argument("--traces-path", default=TRACES_PATH)
    parser.add_argument(
        "--model-path", default=None,
        help=f"Path to save the trained model's state_dict to. Default: {MODEL_PATH} "
             f"({ood_path(MODEL_PATH)} under --ood).",
    )
    return parser.parse_args()
#end parse_args


if __name__ == "__main__":
    main()
#end if
