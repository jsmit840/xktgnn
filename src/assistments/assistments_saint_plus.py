import argparse
import copy
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import TensorDataset, DataLoader

from .assistments_answer_train import compute_auc
from .assistments_train import select_and_split_students, halve_students, half_point, minority_f1, HALF_HELP, OOD_HELP, ood_path

# SAINT+ (Shin, Shim, Yu, Lee, Kim & Choi, "SAINT+: Integrating Temporal
# Features for EdNet Correctness Prediction", LAK21,
# https://arxiv.org/pdf/2010.12042).
#
# A Transformer encoder-decoder that processes exercise information and
# student response information in separate streams:
#
#   encoder input   E^e = [E^e_1, ..., E^e_T], each the sum of an exercise id
#                   embedding, an exercise category embedding and a position
#                   embedding
#   decoder input   R^e = [S^e, R^e_1, ..., R^e_{T-1}], the *shifted*
#                   response sequence, each the sum of a correctness
#                   embedding and a position embedding (S^e is the start
#                   token). This shift is what makes the model causal: the
#                   prediction at step t may see exercise t but only
#                   responses 1..t-1.
#
# ASSISTments' "topic" (skill) plays the role of EdNet's exercise category
# ("part"), matching the concept granularity the rest of this directory uses.
#
# WHAT IS MISSING RELATIVE TO THE PAPER
# -------------------------------------
# SAINT+'s contribution over SAINT (Choi et al., arXiv:2002.07033) is the two
# temporal features it adds to that decoder input: elapsed time (section
# 4.2.1, how long the student spent on the exercise) and lag time (section
# 4.2.2, the gap since the previous exercise was consumed). Both are derived
# from timestamps, and ASSISTments 2009-2010 has none -- only order_id, which
# orders interactions without measuring the gap between them (see
# preprocess_saint_plus.py). Neither feature can be computed, so both
# embeddings are absent here and this file is, exactly, SAINT. The class
# keeps the name SaintPlus so it lines up one-for-one with the Junyi
# counterpart of this file, which does carry them.

print(f"TRAINING WITH CUDA: {torch.cuda.is_available()}", flush=True)

# Section 5.3: "The window size, number of layers, dimension of the model,
# dropout rate and batch size is set to 100, 4, 512, 0.0 and 64".
MAX_SEQ_LEN = 100
NUM_LAYERS = 4
D_MODEL = 512
DROPOUT = 0.0
BATCH_SIZE = 64

# The paper does not state the head count or the feed-forward width. 8 heads
# is what SAINT (Choi et al., arXiv:2002.07033, the model SAINT+ extends)
# uses, and 4*d_model is the Transformer default for FFN(x) = ReLU(xW1 + b1)W2 + b2.
NUM_HEADS = 8
D_FF = 4 * D_MODEL

# Section 5.3: "we use Adam optimizer with lr = 0.001, beta_1 = 0.9,
# beta_2 = 0.999 and epsilon = 1e-8, and set warmup steps to 4000."
LR = 0.001
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
WARMUP_STEPS = 4000

EPOCHS = 100
PATIENCE = 10

MODEL_PATH = os.path.join("data", "models", "assistments", "saint_plus.pt")
SAINT_TRACES_PATH = os.path.join("data", "assistments", "saint_plus_traces.pt")

# Correctness embedding slots. Index 2 is the start token S^e of the shifted
# response sequence; index 3 only ever lands on padded positions, which the
# loss masks out.
RESPONSE_INCORRECT = 0
RESPONSE_CORRECT = 1
RESPONSE_START = 2
RESPONSE_PAD = 3
NUM_RESPONSE_SLOTS = 4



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
    """Section 4.1:

        M = X + Multihead(LayerNorm(X, X, X))
        O = M + FFN(LayerNorm(M))

    i.e. pre-layer-norm residual blocks ("we apply layer normalization and
    skip connection to every sub-layer"), with the upper triangular mask on
    the self-attention.
    """

    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)
    #end __init__

    def forward(self, x, mask):
        h = self.norm_attn(x)
        attended, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        m = x + self.dropout(attended)
        return m + self.dropout(self.ffn(self.norm_ffn(m)))
    #end forward
#end EncoderLayer


class DecoderLayer(nn.Module):
    """Section 4.1:

        M1 = X + Multihead(LayerNorm(X, X, X))
        M2 = M1 + Multihead(LayerNorm(M1), O^enc, O^enc)
        O  = M2 + FFN(LayerNorm(M2))

    Note that the encoder output is used as keys and values *without* a
    layer norm of its own, exactly as written above. Both attention
    sub-layers are masked upper-triangularly, so decoder position t attends
    to encoder outputs 1..t -- which includes exercise t, the one whose
    response is being predicted, and that is the point: the exercise is
    known before the student answers it.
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

    def forward(self, x, encoder_output, mask):
        h = self.norm_self(x)
        attended, _ = self.self_attn(h, h, h, attn_mask=mask, need_weights=False)
        m1 = x + self.dropout(attended)

        h2 = self.norm_cross(m1)
        crossed, _ = self.cross_attn(h2, encoder_output, encoder_output,
                                     attn_mask=mask, need_weights=False)
        m2 = m1 + self.dropout(crossed)

        return m2 + self.dropout(self.ffn(self.norm_ffn(m2)))
    #end forward
#end DecoderLayer


class SaintPlus(nn.Module):
    def __init__(self, num_exercises, num_topics, exercise_to_topic, max_seq_len,
                 d_model=D_MODEL, num_heads=NUM_HEADS, num_layers=NUM_LAYERS,
                 d_ff=D_FF, dropout=DROPOUT):
        super().__init__()
        self.num_exercises = num_exercises
        self.max_seq_len = max_seq_len

        # Padded positions get their own embedding row in every table, so no
        # real id's vector is polluted by gradient from padding.
        self.exercise_pad = num_exercises
        self.topic_pad = num_topics

        # exercise_to_topic[e] is exercise e's category, with the padding
        # exercise mapped to the padding category, so the category stream is
        # a lookup off the exercise ids rather than a second input tensor.
        lookup = torch.cat([
            exercise_to_topic.long(),
            torch.tensor([self.topic_pad], dtype=torch.long),
        ])
        self.register_buffer("exercise_to_topic", lookup)

        self.exercise_embedding = nn.Embedding(num_exercises + 1, d_model, padding_idx=self.exercise_pad)
        self.topic_embedding = nn.Embedding(num_topics + 1, d_model, padding_idx=self.topic_pad)
        self.encoder_position = nn.Embedding(max_seq_len, d_model)

        self.response_embedding = nn.Embedding(NUM_RESPONSE_SLOTS, d_model, padding_idx=RESPONSE_PAD)
        self.decoder_position = nn.Embedding(max_seq_len, d_model)

        self.encoder_layers = nn.ModuleList(
            EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers))
        self.decoder_layers = nn.ModuleList(
            DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers))

        # Not in the paper's equations, but the standard close of a pre-LN
        # stack: without it the residual stream reaching the output layer is
        # unnormalized and grows with depth.
        self.norm_out = nn.LayerNorm(d_model)
        # "The output of the last decoder layer is passed to a fully
        # connected layer to produce the final output of the model."
        self.output = nn.Linear(d_model, 1)

        self.dropout = nn.Dropout(dropout)
    #end __init__

    def causal_mask(self, seq_len, device):
        """"the masking mechanism overwrites the region above the diagonal of
        the matrix Q_i K_i^T with -inf so that the corresponding region of the
        softmax output becomes zero" (section 4.1). True = disallowed for
        nn.MultiheadAttention's boolean attn_mask.

        No key-padding mask is needed alongside it: padding only ever sits at
        the tail of a window, and this mask already stops every valid
        position from attending past itself.
        """
        return torch.ones((seq_len, seq_len), dtype=torch.bool, device=device).triu(diagonal=1)
    #end causal_mask

    def forward(self, exercise, response_in, is_pad):
        """exercise:    LongTensor  (B, T) exercise ids, padded with self.exercise_pad
        response_in:    LongTensor  (B, T) shifted correctness slots
        is_pad:         BoolTensor  (B, T) true on padded positions

        Returns logits (B, T) for P(c_t = 1 | I_1, ..., I_{t-1}, E_t).
        """
        batch_size, seq_len = exercise.shape
        positions = torch.arange(seq_len, device=exercise.device).unsqueeze(0).expand(batch_size, -1)
        mask = self.causal_mask(seq_len, exercise.device)

        topic = self.exercise_to_topic[exercise]
        encoder_input = self.dropout(
            self.exercise_embedding(exercise)
            + self.topic_embedding(topic)
            + self.encoder_position(positions)
        )

        decoder_input = self.dropout(
            self.response_embedding(response_in)
            + self.decoder_position(positions)
        )

        encoded = encoder_input
        for layer in self.encoder_layers:
            encoded = layer(encoded, mask)
        #end for

        decoded = decoder_input
        for layer in self.decoder_layers:
            decoded = layer(decoded, encoded, mask)
        #end for

        return self.output(self.norm_out(decoded)).squeeze(-1)
    #end forward
#end SaintPlus


def plan_windows(students, student_ids, max_seq_len, stride=None):
    """Every window's (student_id, begin, end) span, in the order
    build_windows stacks them into rows.

    Section 5.3 sets the window size to 100. Students with longer histories
    are covered by consecutive windows (stride defaults to max_seq_len, i.e.
    non-overlapping) rather than truncated, so no interactions are discarded.

    Split out of build_windows so that a caller which needs to know *which*
    interaction each (row, position) cell came from can recover that mapping
    without restating the windowing rule -- assistments_test.py reports
    per-instance predictions keyed on (student, step), and a second copy of
    this loop there would silently stop matching the moment either changed.
    """
    if stride is None:
        stride = max_seq_len
    #end if

    spans = []
    for student_id in student_ids:
        num_steps = students[student_id]["exercise"].numel()
        for begin in range(0, num_steps, stride):
            end = min(begin + max_seq_len, num_steps)
            if end == begin:
                break
            #end if
            spans.append((student_id, begin, end))
            if end == num_steps:
                break
            #end if
        #end for
    #end for

    return spans
#end plan_windows


def build_windows(students, student_ids, num_exercises, max_seq_len, stride=None):
    """Cut each student's interaction sequence into windows of at most
    `max_seq_len` steps and stack them into padded (N, T) tensors.

    The response shift is applied *within* each window, so every
    window starts from the start token S^e and is self-contained. The paper
    does not specify how windows carry over, and this keeps a window's inputs
    independent of which window it happens to be.

    Returns a tuple of tensors, all (N, max_seq_len):
        exercise    int32  exercise id, padded with num_exercises
        response_in int8   shifted correctness slot
        is_pad      bool   true on the padded tail
        label       bool   the correctness being predicted at each position
    """
    # Two passes: plan every window's (student, begin, end) span first, so
    # the output can be allocated once and filled by slicing. Allocating a
    # handful of small tensors per window and stacking them at the end costs
    # far more than the slicing itself.
    spans = plan_windows(students, student_ids, max_seq_len, stride)

    if not spans:
        raise ValueError("No interactions in this split -- nothing to build windows from.")
    #end if

    num_windows = len(spans)
    exercise = torch.full((num_windows, max_seq_len), num_exercises, dtype=torch.int32)
    response_in = torch.full((num_windows, max_seq_len), RESPONSE_PAD, dtype=torch.int8)
    is_pad = torch.ones((num_windows, max_seq_len), dtype=torch.bool)
    label = torch.zeros((num_windows, max_seq_len), dtype=torch.bool)

    for row, (student_id, begin, end) in enumerate(spans):
        student = students[student_id]
        width = end - begin

        exercise[row, :width] = student["exercise"][begin:end].to(torch.int32)
        label[row, :width] = student["correct"][begin:end]
        is_pad[row, :width] = False

        # R^e = [S^e, R^e_1, ..., R^e_{T-1}]: position 0 is the start token,
        # position i > 0 carries interaction i-1's response.
        response_in[row, 0] = RESPONSE_START
        if width > 1:
            previous = student["correct"][begin:end - 1]
            response_in[row, 1:width] = torch.where(
                previous,
                torch.full_like(previous, RESPONSE_CORRECT, dtype=torch.int8),
                torch.full_like(previous, RESPONSE_INCORRECT, dtype=torch.int8),
            )
        #end if
    #end for

    return exercise, response_in, is_pad, label
#end build_windows


def latter_half_windows(students, student_ids, max_seq_len, stride=None):
    """--half's scoring mask for build_windows' rows: (N, max_seq_len) bool,
    True where the window position's interaction (span begin + position)
    lies in its student's latter half (>= assistments_train.half_point of
    the whole trace). Padded positions fall past the trace end and are
    excluded separately by is_pad."""
    spans = plan_windows(students, student_ids, max_seq_len, stride)
    begin = torch.tensor([span[1] for span in spans], dtype=torch.long)
    boundary = torch.tensor(
        [half_point(students[span[0]]["exercise"].numel()) for span in spans], dtype=torch.long)
    step = begin.unsqueeze(1) + torch.arange(max_seq_len, dtype=torch.long).unsqueeze(0)
    return step >= boundary.unsqueeze(1)
#end latter_half_windows


def split_students_by_recency(students, num_test_students, seed_ids=None):
    """The paper's own split (section 5.1): "We use interaction logs of the
    most recent 100K students as test set and 80% (resp. 20%) of the
    remaining dataset are used as training (resp. validation) set."

    Recency is by the student's first interaction, which
    preprocess_saint_plus.build_sequences stores as "start" -- for ASSISTments
    that is their first order_id rather than a timestamp, since the dataset
    has none. order_id increases monotonically across the whole dataset, so it
    ranks students in time exactly as a first-interaction date would, which is
    all this function needs. ASSISTments is far smaller than EdNet (~4K
    students), so `num_test_students` is a fraction of the population here
    rather than a literal 100K.
    """
    ordered = sorted(students.keys(), key=lambda sid: (students[sid]["start"], sid))
    if seed_ids is not None:
        keep = set(seed_ids)
        ordered = [sid for sid in ordered if sid in keep]
    #end if

    num_test = min(num_test_students, max(len(ordered) - 2, 0))
    test_ids = ordered[len(ordered) - num_test:] if num_test else []
    remaining = ordered[:len(ordered) - num_test]

    num_train = int(0.8 * len(remaining))
    return remaining[:num_train], remaining[num_train:], test_ids
#end split_students_by_recency


def loss_func(logits, label, is_pad):
    """Binary cross entropy over the valid (non-padded) positions -- the
    model estimates P[c_t = 1 | I_1, ..., I_{t-1}, E_t] (section 3)."""
    valid = ~is_pad
    if not valid.any():
        return logits.sum() * 0.0
    #end if
    return F.binary_cross_entropy_with_logits(logits[valid], label[valid].float())
#end loss_func


def make_loader(tensors, batch_size, shuffle, device):
    dataset = TensorDataset(*tensors)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      pin_memory=(device.type == "cuda"), num_workers=0)
#end make_loader


def run_model(model, batch, device):
    exercise, response_in, is_pad, label = (
        t.to(device, non_blocking=True) for t in batch)
    logits = model(exercise.long(), response_in.long(), is_pad)
    return logits, label, is_pad
#end run_model


def evaluate(model, tensors, batch_size, device, scored=None):
    """Section 5.3: "We use the accuracy (ACC) and the area under the
    receiver operating characteristic curve (AUC) as the performance
    metric."

    P/R/F1 are also reported, as in the DKT+ scripts, for the minority
    class (assistments_train.minority_f1).

    Scores and labels are pooled across the whole split before computing
    AUC, since AUC is a rank statistic over the split and not an average of
    per-batch AUCs. They are kept on the CPU so that a large test split does
    not have to fit in GPU memory alongside the model.

    scored: optional (N, T) bool over the same windows (--half's
    latter_half_windows) -- only those non-padded positions count towards
    loss and metrics.
    """
    model.eval()
    loss_sum = 0.0
    count = 0.0
    scores = []
    labels = []

    if scored is not None:
        tensors = (*tensors, scored)
    #end if
    loader = make_loader(tensors, batch_size, False, device)
    with torch.no_grad():
        for batch in loader:
            logits, label, is_pad = run_model(model, batch[:4], device)
            valid = ~is_pad
            if scored is not None:
                valid = valid & batch[4].to(device, non_blocking=True)
            #end if
            num_valid = valid.sum().item()
            if num_valid == 0:
                continue
            #end if

            loss_sum += loss_func(logits, label, ~valid).item() * num_valid
            count += num_valid
            scores.append(logits[valid].float().cpu())
            labels.append(label[valid].cpu())
        #end for
    #end with

    scores = torch.cat(scores)
    labels = torch.cat(labels)

    loss = loss_sum / (count + 1e-8)
    acc = ((scores > 0) == labels).float().mean().item()
    auc = compute_auc(scores, labels.long())

    pred = scores > 0
    gold = labels.bool()
    TP = (pred & gold).sum().double()
    FP = (pred & ~gold).sum().double()
    FN = (~pred & gold).sum().double()
    TN = (~pred & ~gold).sum().double()
    p, r, f1 = (x.item() for x in minority_f1(TP, FP, FN, TN))

    return loss, acc, auc, p, r, f1
#end evaluate


def make_scheduler(optimizer, warmup_steps):
    """Linear warmup over `warmup_steps` followed by inverse-square-root
    decay -- the Transformer schedule the "set warmup steps to 4000" of
    section 5.3 refers to, normalized so that the peak learning rate at the
    end of warmup is exactly the configured lr."""
    def factor(step):
        step = max(step, 1)
        return min(step / warmup_steps, math.sqrt(warmup_steps / step))
    #end factor
    return optim.lr_scheduler.LambdaLR(optimizer, factor)
#end make_scheduler


def train(model, train_tensors, valid_tensors, config, device, patience=PATIENCE, valid_scored=None):
    """Section 5.3: "We pick the weight with the best validation AUC and
    evaluate them on the test set." So AUC, not loss, is what both the
    returned checkpoint and early stopping track -- unlike gkt.py and
    assistments_train.py, which select on validation loss.

    valid_scored: --half's latter_half_windows mask for valid_tensors (see
    evaluate), or None.
    """
    optimizer = optim.Adam(model.parameters(), lr=config["lr"],
                           betas=ADAM_BETAS, eps=ADAM_EPS)
    scheduler = make_scheduler(optimizer, config["warmup_steps"])

    valid_loss, acc, auc, p, r, f1 = evaluate(
        model, valid_tensors, config["eval_batch_size"], device, scored=valid_scored)
    print("Initial values")
    print(f"Validation ACC: {acc:.4f}, AUC: {auc:.4f}, P: {p:.4f}, R: {r:.4f}, F1: {f1:.4f}")
    print(f"Validation loss: {valid_loss}")
    print("", flush=True)

    best_auc = auc
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    loader = make_loader(train_tensors, config["batch_size"], True, device)

    for epoch in range(config["epochs"]):
        model.train()
        total_loss = 0.0
        for batch in loader:
            logits, label, is_pad = run_model(model, batch, device)
            loss = loss_func(logits, label, is_pad)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
        #end for
        train_loss = total_loss / len(loader)

        valid_loss, acc, auc, p, r, f1 = evaluate(
            model, valid_tensors, config["eval_batch_size"], device, scored=valid_scored)

        print(f"Finished Epoch {epoch + 1}")
        print(f"Training loss (avg): {train_loss}")
        print(f"Validation ACC: {acc:.4f}, AUC: {auc:.4f}, P: {p:.4f}, R: {r:.4f}, F1: {f1:.4f}")
        print(f"Validation loss: {valid_loss}")
        print("", flush=True)

        if auc > best_auc:
            best_auc = auc
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(
                    f"Early stopping at epoch {epoch + 1}: no validation-AUC "
                    f"improvement in {patience} epochs (best: {best_auc:.4f}).",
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
    num_exercises = len(traces["exercises"])
    num_topics = len(traces["topics"])

    if args.ood and args.split == "recency":
        raise SystemExit("--ood is a split of its own, so it can't be combined with --split recency.")
    #end if

    if args.split == "recency":
        # --num-students subsampling and the paper's recency split are
        # different notions of "which students", so when both are asked for,
        # keep the most recent --num-students and split those.
        seed_ids = None
        if args.num_students is not None:
            ordered = sorted(students.keys(), key=lambda sid: (students[sid]["start"], sid))
            seed_ids = ordered[-args.num_students:]
        #end if
        train_ids, valid_ids, test_ids = split_students_by_recency(
            students, args.num_test_students, seed_ids)
    else:
        # Default: the same reproducible 70/20/10 split as assistments_train.py,
        # gkt.py and the rest of this directory, so SAINT+ numbers are
        # directly comparable with the other models here. Pass
        # --split recency for the paper's own protocol instead.
        train_ids, valid_ids, test_ids = select_and_split_students(students, args.num_students, args.ood)
    #end if/else

    print(f"{len(train_ids)} train / {len(valid_ids)} valid / {len(test_ids)} test students", flush=True)

    if args.half:
        halve_students(students, train_ids, "exercise")
    #end if

    train_tensors = build_windows(students, train_ids, num_exercises, args.max_seq_len, args.stride)
    valid_tensors = build_windows(students, valid_ids, num_exercises, args.max_seq_len, args.stride)
    test_tensors = build_windows(students, test_ids, num_exercises, args.max_seq_len, args.stride)
    print(f"{train_tensors[0].shape[0]} train / {valid_tensors[0].shape[0]} valid / "
          f"{test_tensors[0].shape[0]} test windows of {args.max_seq_len} steps", flush=True)

    valid_scored = test_scored = None
    if args.half:
        valid_scored = latter_half_windows(students, valid_ids, args.max_seq_len, args.stride)
        test_scored = latter_half_windows(students, test_ids, args.max_seq_len, args.stride)
    #end if

    model = SaintPlus(
        num_exercises, num_topics, traces["exercise_to_topic"], args.max_seq_len,
        d_model=args.d_model, num_heads=args.num_heads, num_layers=args.num_layers,
        d_ff=args.d_ff if args.d_ff > 0 else 4 * args.d_model, dropout=args.dropout,
    ).to(device)

    config = {
        "epochs": args.epochs, "lr": args.lr, "warmup_steps": args.warmup_steps,
        "batch_size": args.batch_size, "eval_batch_size": args.eval_batch_size,
    }
    state_dict = train(model, train_tensors, valid_tensors, config, device, patience=args.patience,
                       valid_scored=valid_scored)

    model.load_state_dict(state_dict)
    test_loss, acc, auc, p, r, f1 = evaluate(
        model, test_tensors, config["eval_batch_size"], device, scored=test_scored)
    print(f"Test ACC: {acc:.4f}, AUC: {auc:.4f}, P: {p:.4f}, R: {r:.4f}, F1: {f1:.4f}")
    print(f"Test loss: {test_loss}", flush=True)

    model_path = args.model_path or ood_path(MODEL_PATH, args.ood)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(state_dict, model_path)
#end main


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train SAINT (arXiv:2010.12042's SAINT+ without its two temporal "
                    "features, which ASSISTments cannot supply -- see the module docstring) on "
                    "the ASSISTments dataset preprocessed by preprocess_saint_plus.py.")
    parser.add_argument(
        "--num-students", type=int, default=None,
        help="Number of students to use, split into train/valid/test using the same "
             "reproducible selection/split as assistments_train.py. Default: the entire dataset.")
    parser.add_argument("--ood", action="store_true", help=OOD_HELP + " Not with --split recency.")
    parser.add_argument(
        "--split", choices=["shared", "recency"], default="shared",
        help="'shared' (default) uses assistments_train.select_and_split_students, the split every "
             "other model in this directory uses, so results are comparable. 'recency' uses "
             "the paper's own protocol: the most recent --num-test-students as the test set, "
             "then 80/20 of the rest as train/validation.")
    parser.add_argument(
        "--num-test-students", type=int, default=400,
        help="With --split recency, how many of the most recent students to hold out as the "
             "test set. The paper uses 100K out of EdNet's 678K; ASSISTments has ~4K students "
             "in total, so this is capped to the population.")
    parser.add_argument(
        "--max-seq-len", type=int, default=MAX_SEQ_LEN,
        help=f"Window size. The paper uses {MAX_SEQ_LEN}.")
    parser.add_argument(
        "--stride", type=int, default=None,
        help="Step between consecutive windows of one student. Default: --max-seq-len, i.e. "
             "non-overlapping windows covering the whole history.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--eval-batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument(
        "--patience", type=int, default=PATIENCE,
        help="Stop after this many consecutive epochs without a new best validation AUC. "
             "The saved/tested state_dict is the best epoch's, not necessarily the last. "
             f"Default: {PATIENCE}.")
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    parser.add_argument(
        "--d-model", "--hidden-size", dest="d_model", type=int, default=D_MODEL,
        help="Model (hidden) width of every embedding and Transformer layer. "
             "--hidden-size is an alias, for consistency with the other "
             f"training scripts. Default: {D_MODEL}.")
    parser.add_argument("--num-heads", type=int, default=NUM_HEADS)
    parser.add_argument("--num-layers", type=int, default=NUM_LAYERS)
    parser.add_argument(
        "--d-ff", type=int, default=0,
        help="Feed-forward width. Default (0): 4 * --d-model. Not specified by the paper.")
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--half", action="store_true", help=HALF_HELP)
    parser.add_argument("--traces-path", default=SAINT_TRACES_PATH)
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
