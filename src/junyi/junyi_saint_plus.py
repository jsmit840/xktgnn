import argparse
import copy
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import TensorDataset, DataLoader

from .junyi_answer_train import compute_auc
from .junyi_train import select_and_split_students, halve_students, half_point, minority_f1, HALF_HELP, OOD_HELP, ood_path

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
#                   embedding, a position embedding, an elapsed time
#                   embedding and a lag time embedding (S^e is the start
#                   token). This shift is what makes the model causal: the
#                   prediction at step t may see exercise t but only
#                   responses 1..t-1.
#
# Junyi's "topic" plays the role of EdNet's exercise category ("part"),
# matching the concept granularity the rest of this directory uses. The two
# temporal features come from preprocess_saint_plus.py, which stores them in
# seconds already capped at the paper's limits; the categorical/continuous
# embedding choice (paper section 4.2, ablated in its Table 3) is made here.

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

MODEL_PATH = os.path.join("data", "models", "junyi", "saint_plus.pt")
SAINT_TRACES_PATH = os.path.join("data", "junyi", "saint_plus_traces.pt")

# Correctness embedding slots. Index 2 is the start token S^e of the shifted
# response sequence; index 3 only ever lands on padded positions, which the
# loss masks out.
RESPONSE_INCORRECT = 0
RESPONSE_CORRECT = 1
RESPONSE_START = 2
RESPONSE_PAD = 3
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


def elapsed_time_bucket(elapsed_seconds):
    """Categorical elapsed time (section 4.2.1): one bucket per integer
    second, 0..300. Input is already capped at 300 by
    preprocess_saint_plus.compute_elapsed_seconds; the clamp here is
    defensive."""
    seconds = elapsed_seconds.floor().clamp_(0.0, MAX_ELAPSED_SECONDS)
    return seconds.long()
#end elapsed_time_bucket


def lag_time_bucket(lag_seconds):
    """Categorical lag time (section 4.2.2): integer minutes 0, 1, 2, 3, 4,
    5, then 10, 20, 30, ..., 1440. A lag falls into the largest bucket value
    not exceeding it, so 0-5 minutes get their own bucket, 6-9 minutes share
    the "5" bucket, 10-19 share "10", and anything from a day onwards
    saturates at "1440".

    Index layout: bucket i is minute i for i <= 5, and minute (i - 5) * 10
    for i > 5, giving indices 0..149.
    """
    minutes = (lag_seconds / 60.0).floor().clamp_(0.0, MAX_LAG_MINUTES).long()
    # For minutes > 5 this is 5 + minutes//10, which also happens to give the
    # right answer (5) for minutes 6..9, so only minutes <= 5 need the
    # identity branch.
    coarse = 5 + torch.div(minutes, 10, rounding_mode="floor").clamp_(max=144)
    return torch.where(minutes <= 5, minutes, coarse)
#end lag_time_bucket


class TemporalEmbedding(nn.Module):
    """Elapsed time or lag time as a latent vector, in either of the paper's
    two modes (section 4.2):

      continuous   v = value * w, for a single learnable vector w
                   ("v_et = et . w_elapsed_time, where w_elapsed_time is a
                   single learnable vector")
      categorical  one learnable vector per discretized bucket

    The paper's best configuration (its Table 3) is continuous elapsed time
    with categorical lag time, which is what this file defaults to.

    One deviation in continuous mode: the raw value is divided by its cap
    first, so w is multiplied by something in [0, 1] rather than by up to
    300 (elapsed) or 86400 (lag). Feeding raw seconds into a 512-dimensional
    residual stream would swamp the id/position embeddings it is summed with
    at initialization. This is a pure rescaling of w, so it does not change
    what the model can represent.
    """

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
            # The start token has no elapsed/lag value of its own (et_S / lt_S
            # in the paper's Figure 2), so it gets a vector rather than a
            # scaled value.
            self.start = nn.Parameter(torch.randn(d_model) * (d_model ** -0.5))
        #end if/else
    #end __init__

    def forward(self, values, is_start, is_pad):
        """values: FloatTensor (B, T) in seconds. is_start/is_pad: BoolTensor
        (B, T) marking the shifted sequence's start token and the padded
        tail."""
        if self.mode == "categorical":
            buckets = self.bucket_fn(values)
            buckets = torch.where(is_start, torch.full_like(buckets, self.start_bucket), buckets)
            buckets = torch.where(is_pad, torch.full_like(buckets, self.pad_bucket), buckets)
            return self.embedding(buckets)
        #end if

        scaled = (values / self.scale).clamp(0.0, 1.0).unsqueeze(-1)
        out = scaled * self.weight
        out = torch.where(is_start.unsqueeze(-1), self.start.expand_as(out), out)
        return torch.where(is_pad.unsqueeze(-1), torch.zeros_like(out), out)
    #end forward
#end TemporalEmbedding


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
                 d_ff=D_FF, dropout=DROPOUT,
                 elapsed_mode="continuous", lag_mode="categorical"):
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

    def forward(self, exercise, response_in, elapsed_in, lag_in, is_start, is_pad):
        """exercise:    LongTensor  (B, T) exercise ids, padded with self.exercise_pad
        response_in:    LongTensor  (B, T) shifted correctness slots
        elapsed_in:     FloatTensor (B, T) shifted elapsed time, seconds
        lag_in:         FloatTensor (B, T) shifted lag time, seconds
        is_start:       BoolTensor  (B, T) true only at the start token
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
            + self.elapsed_embedding(elapsed_in, is_start, is_pad)
            + self.lag_embedding(lag_in, is_start, is_pad)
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
    without restating the windowing rule -- junyi_test.py reports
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
    `max_seq_len` steps (see plan_windows) and stack them into padded (N, T)
    tensors.

    The response/elapsed/lag shift is applied *within* each window, so every
    window starts from the start token S^e and is self-contained. The paper
    does not specify how windows carry over, and this keeps a window's inputs
    independent of which window it happens to be.

    Returns a tuple of tensors, all (N, max_seq_len):
        exercise    int32  exercise id, padded with num_exercises
        response_in int8   shifted correctness slot
        elapsed_in  float32 shifted elapsed time, seconds
        lag_in      float32 shifted lag time, seconds
        is_start    bool   true at position 0 of every window
        is_pad      bool   true on the padded tail
        label       bool   the correctness being predicted at each position
    """
    # Two passes: plan every window's (student, begin, end) span first, so
    # the output can be allocated once and filled by slicing. The full Junyi
    # log is ~25M interactions, i.e. ~250K windows at the paper's window size
    # -- allocating six small tensors per window and stacking them at the end
    # costs far more than the slicing itself.
    spans = plan_windows(students, student_ids, max_seq_len, stride)

    if not spans:
        raise ValueError("No interactions in this split -- nothing to build windows from.")
    #end if

    num_windows = len(spans)
    exercise = torch.full((num_windows, max_seq_len), num_exercises, dtype=torch.int32)
    response_in = torch.full((num_windows, max_seq_len), RESPONSE_PAD, dtype=torch.int8)
    elapsed_in = torch.zeros((num_windows, max_seq_len), dtype=torch.float32)
    lag_in = torch.zeros((num_windows, max_seq_len), dtype=torch.float32)
    is_pad = torch.ones((num_windows, max_seq_len), dtype=torch.bool)
    label = torch.zeros((num_windows, max_seq_len), dtype=torch.bool)

    for row, (student_id, begin, end) in enumerate(spans):
        student = students[student_id]
        width = end - begin

        exercise[row, :width] = student["exercise"][begin:end].to(torch.int32)
        label[row, :width] = student["correct"][begin:end]
        is_pad[row, :width] = False

        # R^e = [S^e, R^e_1, ..., R^e_{T-1}]: position 0 is the start token,
        # position i > 0 carries interaction i-1's response and that
        # interaction's two temporal features.
        response_in[row, 0] = RESPONSE_START
        if width > 1:
            previous = student["correct"][begin:end - 1]
            response_in[row, 1:width] = torch.where(
                previous,
                torch.full_like(previous, RESPONSE_CORRECT, dtype=torch.int8),
                torch.full_like(previous, RESPONSE_INCORRECT, dtype=torch.int8),
            )
            elapsed_in[row, 1:width] = student["elapsed"][begin:end - 1]
            lag_in[row, 1:width] = student["lag"][begin:end - 1]
        #end if
    #end for

    is_start = torch.zeros_like(is_pad)
    is_start[:, 0] = True

    return exercise, response_in, elapsed_in, lag_in, is_start, is_pad, label
#end build_windows


def latter_half_windows(students, student_ids, max_seq_len, stride=None):
    """--half's scoring mask for build_windows' rows: (N, max_seq_len) bool,
    True where the window position's interaction (span begin + position)
    lies in its student's latter half (>= junyi_train.half_point of the
    whole trace). Padded positions fall past the trace end and are excluded
    separately by is_pad."""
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
    preprocess_saint_plus.build_sequences stores as "start". Junyi is far
    smaller than EdNet, so `num_test_students` is a fraction of the
    population here rather than a literal 100K.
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
    exercise, response_in, elapsed_in, lag_in, is_start, is_pad, label = (
        t.to(device, non_blocking=True) for t in batch)
    logits = model(exercise.long(), response_in.long(), elapsed_in, lag_in, is_start, is_pad)
    return logits, label, is_pad
#end run_model


def evaluate(model, tensors, batch_size, device, scored=None):
    """Section 5.3: "We use the accuracy (ACC) and the area under the
    receiver operating characteristic curve (AUC) as the performance
    metric."

    P/R/F1 are also reported, as in the DKT+ scripts, for the minority
    class (junyi_train.minority_f1).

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
            logits, label, is_pad = run_model(model, batch[:7], device)
            valid = ~is_pad
            if scored is not None:
                valid = valid & batch[7].to(device, non_blocking=True)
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
    junyi_train.py, which select on validation loss.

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
        # Default: the same reproducible 70/20/10 split as junyi_train.py,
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
        elapsed_mode=args.elapsed_embedding, lag_mode=args.lag_embedding,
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
        description="Train SAINT+ (arXiv:2010.12042) on the Junyi dataset preprocessed by "
                    "preprocess_saint_plus.py.")
    parser.add_argument(
        "--num-students", type=int, default=None,
        help="Number of students to use, split into train/valid/test using the same "
             "reproducible selection/split as junyi_train.py. Default: the entire dataset.")
    parser.add_argument("--ood", action="store_true", help=OOD_HELP + " Not with --split recency.")
    parser.add_argument(
        "--split", choices=["shared", "recency"], default="shared",
        help="'shared' (default) uses junyi_train.select_and_split_students, the split every "
             "other model in this directory uses, so results are comparable. 'recency' uses "
             "the paper's own protocol: the most recent --num-test-students as the test set, "
             "then 80/20 of the rest as train/validation.")
    parser.add_argument(
        "--num-test-students", type=int, default=10000,
        help="With --split recency, how many of the most recent students to hold out as the "
             "test set. The paper uses 100K out of EdNet's 678K; Junyi is much smaller.")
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
    parser.add_argument("--d-model", type=int, default=D_MODEL)
    parser.add_argument("--num-heads", type=int, default=NUM_HEADS)
    parser.add_argument("--num-layers", type=int, default=NUM_LAYERS)
    parser.add_argument(
        "--d-ff", type=int, default=0,
        help="Feed-forward width. Default (0): 4 * --d-model. Not specified by the paper.")
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument(
        "--elapsed-embedding", choices=["continuous", "categorical"], default="continuous",
        help="Elapsed time embedding (paper section 4.2.1). Its Table 3 finds continuous best.")
    parser.add_argument(
        "--lag-embedding", choices=["continuous", "categorical"], default="categorical",
        help="Lag time embedding (paper section 4.2.2). Its Table 3 finds categorical best.")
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
