import argparse
import copy
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import TensorDataset, DataLoader

from typing import Optional

from .gkt_preprocess import build_transition_graph
from .junyi_train import (
    LengthBucketSampler, select_and_split_students,
    halve_students, latter_half_mask, minority_f1, HALF_HELP, OOD_HELP, ood_path,
)

# Graph-based Knowledge Tracing (Nakagawa, Iwasawa & Matsuo, "Graph-based
# Knowledge Tracing: Modeling Student Proficiency Using Graph Neural
# Network", RLGM @ ICLR 2019, https://rlgm.github.io/papers/70.pdf).
#
# Concepts are Junyi "topics" (matching junyi_model.py's granularity). At
# each time step the student answers exactly one concept i; GKT (1)
# aggregates node features for i and every other concept k, (2) updates
# every concept's hidden knowledge state via a self/neighbor message
# followed by an erase-add gate and a GRU, and (3) predicts the student's
# next-step correctness on every concept. Only node i's message uses the
# just-answered (concept, correct) pair -- every other node k's message
# uses its static concept embedding -- so information only flows out from
# the answered concept along the (statistics-based) transition graph,
# giving the O(N) per-step cost the paper reports (section 2.2) rather
# than the O(N^2) of scoring every pair of concepts.

print(f"TRAINING WITH CUDA: {torch.cuda.is_available()}", flush=True)

EMBED_SIZE = 16
HIDDEN_SIZE = 16
MLP_HIDDEN_SIZE = 16
DROPOUT = 0.5

EPOCHS = 200
LR = 0.01
BATCH_SIZE = 16
PATIENCE = 10

# See junyi_train.py's MAX_SEQ_LEN comment: Junyi per-student sequence
# lengths are extremely long-tailed, and GKT.forward runs one Python-level
# step per time step (each step touching every one of the N concept
# nodes), so an uncapped outlier sequence dominates a whole batch's cost.
MAX_SEQ_LEN = 200

MODEL_PATH = os.path.join("data", "models", "junyi", "gkt.pt")
GKT_TRACES_PATH = os.path.join("data", "junyi", "gkt_traces.pt")
# Ground-truth prerequisite graph, as used by junyi_model.py/junyi_train.py --
# adjacency[i, j] = True means topic i requires topic j as a prerequisite.
PREREQUISITE_PATH = os.path.join("data", "junyi", "prerequisite.pt")


NORM_KINDS = ("batch", "layer", "none")


def make_norm(kind, size):
    """The MLPs' output normalization (--norm). "batch" is the paper's
    (Appendix B: "apply batch normalization for the output layers"), but it
    reduces over every row of the batch, forward and backward, at every
    timestep -- reductions torch.compile can't fuse into the surrounding
    elementwise ops. "layer" normalizes each row on its own (fusable);
    "none" drops normalization. The attribute holding it keeps the name
    `bn`/`bn_out`/`bn_in` whatever its kind, so BatchNorm checkpoints'
    keys don't change."""
    if kind == "batch":
        return nn.BatchNorm1d(size)
    elif kind == "layer":
        return nn.LayerNorm(size)
    elif kind == "none":
        return nn.Identity()
    #end if/elif
    raise ValueError(f"unknown norm {kind!r}, expected one of {NORM_KINDS}")
#end make_norm


def infer_gkt_norm(state_dict, prefix=""):
    """Which make_norm kind a GKTModel state_dict was saved with: BatchNorm
    has running stats, LayerNorm only weight/bias, Identity nothing."""
    if f"{prefix}f_self.bn.running_mean" in state_dict:
        return "batch"
    elif f"{prefix}f_self.bn.weight" in state_dict:
        return "layer"
    #end if/elif
    return "none"
#end infer_gkt_norm


class MLP(nn.Module):
    """Linear -> ReLU -> dropout -> Linear -> norm (BatchNorm by default),
    matching the paper's Appendix B implementation notes ("apply dropout
    from the hidden vectors to the output vectors ... and apply batch
    normalization for the output layers")."""

    def __init__(self, in_size, hidden_size, out_size, dropout, norm="batch"):
        super().__init__()
        self.fc1 = nn.Linear(in_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, out_size)
        self.dropout = nn.Dropout(dropout)
        self.bn = make_norm(norm, out_size)
    #end __init__

    def forward(self, x):
        h = self.dropout(F.relu(self.fc1(x)))
        return self.bn(self.fc2(h))
    #end forward

    def input_term(self, tail, head_size):
        """fc1's contribution (bias included) from input columns
        [head_size:], for when those columns are known ahead of time --
        see forward_split."""
        return F.linear(tail, self.fc1.weight[:, head_size:], self.fc1.bias)
    #end input_term

    def forward_split(self, head, tail_term):
        """forward(cat([head, tail])), given tail_term = input_term(tail,
        head.shape[-1])."""
        h = F.linear(head, self.fc1.weight[:, :head.shape[-1]]) + tail_term
        return self.bn(self.fc2(self.dropout(F.relu(h))))
    #end forward_split
#end MLP


class NeighborMLPs(nn.Module):
    """f_outgo and f_income -- two MLPs of the same shape as MLP above, each
    applied to the pair [h'_i, h'_k] for every concept k -- computed without
    materializing that (B, N, 2(H+e)) pair tensor.

    Since fc1([a, b]) = W_a a + W_b b + bias, fc1 is split by input column:
    the h'_i part is computed once per student, the h_k part once per node,
    and the E_c(k) part of h'_k is constant across timesteps, so the caller
    computes it once per forward() via concept_term(). Both MLPs' fc1 share
    one Linear (rows [:mlp_hidden] are f_outgo's, [mlp_hidden:] f_income's).
    The math is identical to two separate MLP(2(H+e), ...) modules;
    GKTModel._load_from_state_dict converts checkpoints saved in that form.

    fc1's input columns are laid out [h_i | E_x(x_t) | h_k | E_c(k)]. Only
    the h_i/h_k columns depend on the recurrence; input_terms computes the
    E_x(x_t) columns' contribution for every timestep at once, before the
    loop.
    """

    def __init__(self, hidden_size, embed_size, mlp_hidden_size, dropout, norm="batch"):
        super().__init__()
        self.hidden_size = hidden_size
        self.node_size = hidden_size + embed_size
        self.mlp_hidden_size = mlp_hidden_size

        self.fc1 = nn.Linear(2 * self.node_size, 2 * mlp_hidden_size)
        self.fc2_out = nn.Linear(mlp_hidden_size, hidden_size)
        self.fc2_in = nn.Linear(mlp_hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.bn_out = make_norm(norm, hidden_size)
        self.bn_in = make_norm(norm, hidden_size)
    #end __init__

    def concept_term(self, c_embed_all):
        """fc1's contribution from h'_k's E_c(k) half, for every k: (N, 2*mlp_hidden)."""
        return F.linear(c_embed_all, self.fc1.weight[:, self.node_size + self.hidden_size:])
    #end concept_term

    def input_terms(self, x_embed, c_term_i):
        """The input-only parts of fc1, for any leading shape (e.g. (T, B)):
        x_embed = E_x(x_t), c_term_i = concept_term()[i] for the answered
        concept i. Returns (src_x, delta), each (..., 2*mlp_hidden):
          - src_x: the E_x(x_t) column of h'_i, plus fc1's bias -- added to
            every node k's pre-activation.
          - delta: node k = i's h'_k is [h_i, E_x(x_t)] rather than
            [h_i, E_c(i)], so its pre-activation gets the E_x(x_t) term in
            place of the E_c(i) one."""
        H, D = self.hidden_size, self.node_size
        src_x = F.linear(x_embed, self.fc1.weight[:, H:D], self.fc1.bias)
        delta = F.linear(x_embed, self.fc1.weight[:, D + H:]) - c_term_i
        return src_x, delta
    #end input_terms

    def forward(self, h, h_i, src_x, delta, onehot_i, c_term):
        """h: (B, N, H) hidden state, h_i: (B, H) answered concept's slice of
        it, src_x/delta: this step's input_terms (B, 2*mlp_hidden),
        onehot_i: (B, N) float one-hot of the answered concept, c_term:
        concept_term()'s output. Returns (out_msg, inc_msg), each (B, N, H)."""
        B, N, H = h.shape
        D = self.node_size

        src = F.linear(h_i, self.fc1.weight[:, :H]) + src_x  # (B, 2*mlp_hidden)
        # Elementwise one-hot correction rather than an index_put at node i,
        # so torch.compile can fuse it into the adds (and there's no scatter
        # in the backward pass).
        pre = (F.linear(h, self.fc1.weight[:, D:D + H]) + c_term + src.unsqueeze(1)
               + onehot_i.unsqueeze(-1) * delta.unsqueeze(1))  # (B, N, 2*mlp_hidden)

        hid = self.dropout(F.relu(pre))
        mh = self.mlp_hidden_size
        out_msg = self.bn_out(self.fc2_out(hid[..., :mh]).reshape(B * N, H)).reshape(B, N, H)
        inc_msg = self.bn_in(self.fc2_in(hid[..., mh:]).reshape(B * N, H)).reshape(B, N, H)
        return out_msg, inc_msg
    #end forward
#end NeighborMLPs


class EraseAddGate(nn.Module):
    """Gea from the paper (section 2.1), credited to the erase-add write
    mechanism of DKVMN (Zhang et al., 2016). The paper gives no equation for
    Gea beyond the citation, so this follows DKVMN's write operation applied
    directly to the aggregated message m: an erase gate zeroes out part of
    m, then an add vector is written in.
    """

    def __init__(self, hidden_size):
        super().__init__()
        self.erase = nn.Linear(hidden_size, hidden_size)
        self.add = nn.Linear(hidden_size, hidden_size)
    #end __init__

    def forward(self, m):
        e = torch.sigmoid(self.erase(m))
        a = torch.tanh(self.add(m))
        return m * (1 - e) + a
    #end forward
#end EraseAddGate


class GKTModel(nn.Module):
    """Statistics-based GKT (section 2.2): fneighbor uses a fixed adjacency
    matrix (e.g. gkt_preprocess.py's transition graph) rather than a learned
    attention/VAE edge model.
    """

    def __init__(self, num_concepts, embed_size=EMBED_SIZE, hidden_size=HIDDEN_SIZE,
                 mlp_hidden_size=MLP_HIDDEN_SIZE, dropout=DROPOUT, use_compile=True, norm="batch"):
        super().__init__()
        self.num_concepts = num_concepts
        self.embed_size = embed_size
        self.hidden_size = hidden_size

        self.concept_embed = nn.Embedding(num_concepts, embed_size)  # E_c
        self.interaction_embed = nn.Embedding(2 * num_concepts, embed_size)  # E_x

        # norm: see make_norm / --norm.
        self.f_self = MLP(hidden_size + embed_size, mlp_hidden_size, hidden_size, dropout, norm)
        self.f_neighbor = NeighborMLPs(hidden_size, embed_size, mlp_hidden_size, dropout, norm)  # f_outgo, f_income

        self.erase_add = EraseAddGate(hidden_size)
        self.gru_cell = nn.GRUCell(hidden_size, hidden_size)

        self.h_init = nn.Parameter(torch.randn(hidden_size))

        self.out_proj = nn.Linear(hidden_size, 1, bias=False)
        self.out_bias = nn.Parameter(torch.zeros(num_concepts))

        # Compile only the per-timestep body, not all of forward(): forward's
        # `for t in range(T)` loop is a plain Python loop over up to
        # MAX_SEQ_LEN steps (uncapped for eval, see build_padded_tensors),
        # so compiling the whole method would make Dynamo unroll the
        # MLP+GRUCell subgraph once per timestep. Compiling _step instead
        # gives Dynamo a single graph (shape depends only on batch, since N
        # is fixed per model) that's reused every timestep and recompiled
        # only when batch size changes -- mirrors junyi_model.xKTGNNModel.
        self._step = torch.compile(self._step, dynamic=True) if use_compile else self._step
    #end __init__

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Checkpoints from before NeighborMLPs stored f_outgo/f_income as two
        # MLP modules; stack their fc1s and rename fc2/bn to load them as-is.
        if prefix + "f_outgo.fc1.weight" in state_dict:
            for p in ("weight", "bias"):
                state_dict[f"{prefix}f_neighbor.fc1.{p}"] = torch.cat([
                    state_dict.pop(f"{prefix}f_outgo.fc1.{p}"),
                    state_dict.pop(f"{prefix}f_income.fc1.{p}"),
                ], dim=0)
            #end for
            for old, new in (("f_outgo", "out"), ("f_income", "in")):
                for key in [k for k in state_dict if k.startswith(f"{prefix}{old}.")]:
                    layer, param = key[len(prefix) + len(old) + 1:].split(".", 1)  # e.g. "bn", "running_mean"
                    state_dict[f"{prefix}f_neighbor.{layer}_{new}.{param}"] = state_dict.pop(key)
                #end for
            #end for
        #end if
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
    #end _load_from_state_dict

    def _step(self, h, i, target_t, onehot_i, a_out, a_in, src_x, delta, self_x, bias_t,
              c_term, batch_idx):
        """One timestep. h (B, N, H) is the hidden state entering this step;
        everything else is this step's slice of an input-only tensor
        forward() precomputes for all timesteps at once:
          i, target_t (B,): the concept answered now / at the next step.
          onehot_i (B, N): float one-hot of i.
          a_out, a_in (B, N): A[i, k] (outgoing i -> k) / A[k, i] (incoming).
          src_x, delta (B, 2*mlp_hidden): f_neighbor.input_terms.
          self_x (B, mlp_hidden): f_self.input_term of E_x(x_t).
          bias_t (B,): out_bias[target_t].
        Returns the updated hidden state and the logit (B,) for target_t
        only -- the other N - 1 concepts' predictions are never scored, so
        they're not projected or kept."""
        B, N, H = h.shape[0], self.num_concepts, self.hidden_size

        h_i = h[batch_idx, i]  # (B, H)

        # fneighbor(h'_i, h'_k) for every k, vectorized: only node i is
        # ever a "source", so this is O(N) per step rather than O(N^2).
        out_msg, inc_msg = self.f_neighbor(h, h_i, src_x, delta, onehot_i, c_term)
        m = a_out.unsqueeze(-1) * out_msg + a_in.unsqueeze(-1) * inc_msg  # (B, N, H)

        m_self = self.f_self.forward_split(h_i, self_x)  # (B, H), f_self([h_i, E_x(x_t)])
        m = torch.where(onehot_i.unsqueeze(-1) > 0, m_self.unsqueeze(1), m)

        m_tilde = self.erase_add(m.reshape(B * N, H))
        h_new = self.gru_cell(m_tilde, h.reshape(B * N, H)).reshape(B, N, H)

        h_target = h_new[batch_idx, target_t]  # (B, H)
        pred = self.out_proj(h_target).squeeze(-1) + bias_t  # (B,)
        return h_new, pred
    #end _step

    def forward(self, concept, correct, target_concept, adjacency):
        """concept: (T, B) long, concept answered at each step (padding may
        be any value -- padded steps are excluded from the loss by the
        caller's `valid` mask, so their contribution here is discarded, not
        masked out internally).
        correct: (T, B) long/bool, 0/1 whether that answer was correct.
        target_concept: (T, B) long, the concept answered at step t+1
        (build_padded_tensors' target_concept; padding may be any value).
        adjacency: (N, N) float, adjacency[i, j] = statistics-based
        transition weight from concept i to concept j.

        Returns logits (T, B): logits[t, b] is the predicted logit that
        student b answers target_concept[t, b] correctly at step t+1 (read
        from the hidden state h^{t+1} in the paper's notation).
        """
        T, B = concept.shape
        N, H = self.num_concepts, self.hidden_size
        device = concept.device
        batch_idx = torch.arange(B, device=device)

        h = self.h_init.view(1, 1, H).expand(B, N, H).contiguous()

        all_concepts = torch.arange(N, device=device)
        c_embed_all = self.concept_embed(all_concepts)  # (N, e)
        # Static across timesteps -- hoisted out of the loop.
        c_term = self.f_neighbor.concept_term(c_embed_all)  # (N, 2*mlp_hidden)

        concept_clamped = concept.clamp(min=0, max=N - 1)  # (T, B)
        correct_clamped = correct.long().clamp(min=0, max=1)  # (T, B)
        target_clamped = target_concept.clamp(min=0, max=N - 1)  # (T, B)

        # Everything that depends only on the inputs, not on h, computed for
        # all T timesteps in one batched op each rather than once per step.
        x_embed = self.interaction_embed(concept_clamped + N * correct_clamped)  # (T, B, e)
        src_x, delta = self.f_neighbor.input_terms(x_embed, c_term[concept_clamped])  # (T, B, 2*mlp_hidden)
        self_x = self.f_self.input_term(x_embed, H)  # (T, B, mlp_hidden)
        onehot = F.one_hot(concept_clamped, N).to(x_embed.dtype)  # (T, B, N)
        a_out = adjacency[concept_clamped]      # (T, B, N): A[i, k], outgoing i -> k
        a_in = adjacency.t()[concept_clamped]   # (T, B, N): A[k, i], incoming k -> i
        bias = self.out_bias[target_clamped]    # (T, B)

        outputs = []
        for t in range(T):
            h, pred = self._step(
                h, concept_clamped[t], target_clamped[t], onehot[t], a_out[t], a_in[t],
                src_x[t], delta[t], self_x[t], bias[t], c_term, batch_idx)
            outputs.append(pred)
        #end for

        return torch.stack(outputs, dim=0)  # (T, B)
    #end forward
#end GKTModel


def build_graph_tensor(adjacency):
    return adjacency.float()
#end build_graph_tensor


def build_padded_tensors(students, student_ids, max_seq_len: Optional[int] = MAX_SEQ_LEN):
    """Right-pads each selected student's (concept, correct) sequence to the
    split's longest member (capped at max_seq_len, truncating from the
    start -- see junyi_train.build_padded_tensors for why).

    Returns:
      concept, correct: (max_len, batch) long -- the input sequence.
      target_concept, target_correct: (max_len, batch) long -- concept/
        correct shifted one step into the future (target_concept[t] =
        concept[t+1]), i.e. the paper's y^t ~ x^{t+1}.
      valid: (max_len, batch) bool -- True at (t, b) iff both step t and
        step t+1 are real (non-padded) interactions for student b, so
        there's an actual next answer to supervise against.
    """
    seqs = [students[sid] for sid in student_ids]
    batch = len(seqs)
    max_len = max((s["concept"].shape[0] for s in seqs), default=0)
    if max_seq_len is not None:
        max_len = min(max_len, max_seq_len)
    #end if

    concept = torch.full((max_len, batch), -1, dtype=torch.long)
    correct = torch.zeros((max_len, batch), dtype=torch.long)
    target_concept = torch.full((max_len, batch), -1, dtype=torch.long)
    target_correct = torch.zeros((max_len, batch), dtype=torch.long)
    valid = torch.zeros((max_len, batch), dtype=torch.bool)

    for i, s in enumerate(seqs):
        T = min(s["concept"].shape[0], max_len)
        concept[:T, i] = s["concept"][:T]
        correct[:T, i] = s["correct"][:T].long()

        if T > 1:
            target_concept[:T - 1, i] = s["concept"][1:T]
            target_correct[:T - 1, i] = s["correct"][1:T].long()
            valid[:T - 1, i] = True
        #end if
    #end for

    return concept, correct, target_concept, target_correct, valid
#end build_padded_tensors


def make_loader(tensors, batch_size, device, shuffle, bucket=True):
    """DataLoader over build_padded_tensors' (T, n) tensors, yielding
    batch-first (B, T) slices."""
    dataset = TensorDataset(*(t.transpose(0, 1) for t in tensors))
    pin = device.type == "cuda"
    if bucket:
        lengths = (tensors[0] >= 0).sum(dim=0)  # concept is padded with -1
        return DataLoader(dataset, batch_sampler=LengthBucketSampler(lengths, batch_size, shuffle),
                          pin_memory=pin, num_workers=0)
    #end if
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=pin, num_workers=0)
#end make_loader


def trim_batch(batch, device):
    """Cuts a batch-first (B, T) batch down to its own longest student
    (build_padded_tensors pads to the whole split's), then moves it to
    `device` as time-first (T_b, B). Computed on the CPU tensors, so no
    GPU sync. Padded steps were already excluded by `valid`, so this changes
    no prediction, only how many GKTModel._step calls a batch costs."""
    T_b = max(int((batch[0] >= 0).sum(dim=1).max()), 1)
    return [x[:, :T_b].transpose(0, 1).to(device, non_blocking=True) for x in batch]
#end trim_batch


def loss_func(pred, target_correct, valid):
    """pred: (T, B) logits from GKTModel.forward."""
    bce = F.binary_cross_entropy_with_logits(pred, target_correct.float(), reduction='none')
    mask = valid.float()
    return (bce * mask).sum() / (mask.sum() + 1e-8)
#end loss_func


def evaluation(pred, target, valid):
    pred = pred[valid] > 0
    gold = target[valid].bool()

    TP = (pred & gold).sum()
    FP = (pred & ~gold).sum()
    FN = (~pred & gold).sum()
    TN = (~pred & ~gold).sum()

    acc = (TP + TN) / (TP + FP + FN + TN)
    p, r, f1 = minority_f1(TP, FP, FN, TN)
    return acc, p, r, f1
#end evaluation


def evaluate_in_batches(model, concept, correct, target_concept, target_correct, valid,
                         adjacency, batch_size, device):
    """Chunks the (concept, correct, ...) tensors along the batch dimension
    via a pinned-memory DataLoader, moving one chunk to the GPU at a time --
    see junyi_train.evaluate_in_batches for why (bounds peak CUDA memory to
    one chunk regardless of split size). Chunks are length-bucketed and
    trimmed (see trim_batch); the order doesn't affect the summed metrics.
    Loss and confusion counts accumulate on the device and are read back
    once at the end, rather than syncing with the GPU every chunk."""
    model.eval()
    bce_sum = torch.zeros((), device=device)
    mask_sum = torch.zeros((), device=device)
    counts = torch.zeros(4, dtype=torch.long, device=device)  # TP, FP, FN, TN

    loader = make_loader(
        (concept, correct, target_concept, target_correct, valid), batch_size, device, shuffle=False)

    with torch.no_grad():
        for batch in loader:
            concept_b, correct_b, tgt_c_b, tgt_r_b, valid_b = trim_batch(batch, device)

            pred = model(concept_b, correct_b, tgt_c_b, adjacency)
            mask = valid_b.float().sum()
            bce_sum += loss_func(pred, tgt_r_b, valid_b) * mask
            mask_sum += mask

            # Masking with `& valid_b` rather than indexing by it, which
            # would need a GPU sync to size the result.
            pred_b = pred > 0
            gold_b = tgt_r_b.bool()
            counts += torch.stack([
                (pred_b & gold_b & valid_b).sum(),
                (pred_b & ~gold_b & valid_b).sum(),
                (~pred_b & gold_b & valid_b).sum(),
                (~pred_b & ~gold_b & valid_b).sum(),
            ])
        #end for
    #end with

    valid_loss = (bce_sum / (mask_sum + 1e-8)).item()

    # See junyi_train.evaluate_in_batches: keeping these as tensors
    # reproduces evaluation()'s torch semantics (0/0 -> nan) for metrics
    # that are genuinely undefined on a given split, instead of crashing.
    TP, FP, FN, TN = counts.float().cpu().unbind()
    acc = (TP + TN) / (TP + FP + FN + TN)
    p, r, f1 = minority_f1(TP, FP, FN, TN)
    return valid_loss, acc, p, r, f1
#end evaluate_in_batches


def train_one_epoch(model, loader, optimizer, adjacency, device):
    total_loss = 0
    for batch in loader:
        concept, correct, target_concept, target_correct, valid = trim_batch(batch, device)

        pred = model(concept, correct, target_concept, adjacency)
        loss = loss_func(pred, target_correct, valid)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()

        total_loss += loss.item()
    #end for
    return total_loss / len(loader)
#end train_one_epoch


def train(model, train_tensors, valid_tensors, adjacency, config, device, patience=PATIENCE):
    """Early stopping: validation loss and metrics are computed and printed
    every epoch, and the loss drives both the LR scheduler and early
    stopping. Training stops once `patience` consecutive epochs
    pass without a new best validation loss, and the returned state_dict is
    that best epoch's, not necessarily the last one run -- matching
    junyi_train.train/junyi_answer_train.main's early-stopping convention.
    """
    optimizer = optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["l2"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    valid_loss, acc, p, r, f1 = evaluate_in_batches(
        model, *valid_tensors, adjacency, config["eval_batch_size"], device)
    scheduler.step(valid_loss)

    print("Initial values")
    print(f"Validation acc: {acc:.4f}, P: {p:.4f}, R: {r:.4f}, F1: {f1:.4f}")
    print(f"Validation loss: {valid_loss}")
    print("", flush=True)

    best_valid_loss = valid_loss
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    loader = make_loader(train_tensors, config["batch_size"], device, shuffle=True,
                         bucket=config["length_buckets"])

    for epoch in range(config["epochs"]):
        model.train()
        train_loss = train_one_epoch(model, loader, optimizer, adjacency, device)

        valid_loss, acc, p, r, f1 = evaluate_in_batches(
            model, *valid_tensors, adjacency, config["eval_batch_size"], device)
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

    # Before the transition graph, so it is built from the first halves the
    # model trains on.
    if args.half:
        halve_students(students, train_ids, "concept")
    #end if

    if args.adjacency_source == "prerequisite":
        # Ground-truth prerequisite graph (junyi_model.py/junyi_train.py),
        # rather than gkt_preprocess.py's statistics-based transition graph.
        # Derived from exercise metadata, not student behavior, so there's
        # no leakage risk regardless of split order.
        graph = torch.load(args.prerequisite_path)
        adjacency = build_graph_tensor(graph["adjacency"]).to(device)
    else:
        # Built only from the training-split students, and only after the
        # split above -- computing this over the full (unsplit) population
        # would leak validation/test students' own transition statistics
        # into the fixed graph the model conditions on at eval time. See
        # gkt_preprocess.build_transition_graph.
        train_students = {sid: students[sid] for sid in train_ids}
        adjacency = build_graph_tensor(build_transition_graph(train_students, num_topics)).to(device)
    #end if/else

    max_seq_len = args.max_seq_len if args.max_seq_len > 0 else None
    train_tensors = build_padded_tensors(students, train_ids, max_seq_len)
    valid_tensors = build_padded_tensors(students, valid_ids, max_seq_len)
    test_tensors = build_padded_tensors(students, test_ids, None)

    # --half: whole traces in, but only targets in the latter half are
    # scored. valid[t] supervises interaction t+1, hence step_offset=1.
    if args.half:
        for ids, tensors in ((valid_ids, valid_tensors), (test_ids, test_tensors)):
            valid = tensors[4]
            valid &= latter_half_mask(students, ids, "concept", valid.shape[0], step_offset=1)
        #end for
    #end if

    # Left on CPU and moved to the GPU per minibatch (see train_one_epoch /
    # evaluate_in_batches) -- see junyi_train.py's main() for why.

    model = GKTModel(num_topics, args.embed_size, args.hidden_size, args.mlp_hidden_size, args.dropout,
                     norm=args.norm).to(device)

    config = {
        "epochs": args.epochs, "lr": args.lr, "l2": args.l2,
        "batch_size": args.batch_size, "eval_batch_size": args.eval_batch_size,
        "length_buckets": not args.no_length_buckets,
    }
    state_dict = train(model, train_tensors, valid_tensors, adjacency, config, device, patience=args.patience)

    model.load_state_dict(state_dict)
    test_loss, acc, p, r, f1 = evaluate_in_batches(
        model, *test_tensors, adjacency, config["eval_batch_size"], device)
    print(f"Test acc: {acc:.4f}, P: {p:.4f}, R: {r:.4f}, F1: {f1:.4f}")
    print(f"Test loss: {test_loss}", flush=True)

    model_path = args.model_path or ood_path(MODEL_PATH, args.ood)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(state_dict, model_path)
#end main


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a GKTModel (Graph-based Knowledge Tracing) on the preprocessed Junyi dataset.")
    parser.add_argument(
        "--num-students", type=int, default=None,
        help="Number of students to load from the dataset, split into train/valid/test using "
             "the same reproducible selection/split as junyi_train.py. Default: the entire dataset.",
    )
    parser.add_argument("--ood", action="store_true", help=OOD_HELP)
    parser.add_argument(
        "--max-seq-len", type=int, default=MAX_SEQ_LEN,
        help="Cap each student's trace to at most this many of their earliest interactions "
             "before padding. Pass 0 to disable capping. Default: {}.".format(MAX_SEQ_LEN),
    )
    parser.add_argument("--eval-batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--no-length-buckets", action="store_true",
        help="Draw training batches uniformly at random instead of grouping students of similar "
             "sequence length (LengthBucketSampler). Slower: each batch then runs as many steps "
             "as its longest student. Evaluation is always bucketed. Default: bucketed.",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument(
        "--patience", type=int, default=PATIENCE,
        help="Stop after this many consecutive epochs without a new best validation loss. "
             "The saved/tested state_dict is the best epoch's, not necessarily the last. "
             f"Default: {PATIENCE}.",
    )
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--l2", type=float, default=0.00)
    parser.add_argument("--embed-size", type=int, default=EMBED_SIZE)
    parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--mlp-hidden-size", type=int, default=MLP_HIDDEN_SIZE)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument(
        "--norm", choices=NORM_KINDS, default="batch",
        help="Output normalization of the f_self/f_outgo/f_income MLPs. 'batch' (default) is the "
             "paper's BatchNorm; 'layer' (LayerNorm) and 'none' are faster, since BatchNorm reduces "
             "over the whole batch at every timestep -- see make_norm.",
    )
    parser.add_argument(
        "--adjacency-source", choices=["transition", "prerequisite"], default="transition",
        help="'transition' (default) builds gkt_preprocess.py's statistics-based transition "
             "graph from the training-split students only, after the split (see main()). "
             "'prerequisite' uses the ground-truth prerequisite graph (--prerequisite-path), "
             "as used by junyi_model.py/junyi_train.py.",
    )
    parser.add_argument("--half", action="store_true", help=HALF_HELP)
    parser.add_argument("--traces-path", default=GKT_TRACES_PATH)
    parser.add_argument(
        "--model-path", default=None,
        help=f"Path to save the trained model's state_dict to. Default: {MODEL_PATH} "
             f"({ood_path(MODEL_PATH)} under --ood).",
    )
    parser.add_argument("--prerequisite-path", default=PREREQUISITE_PATH)
    return parser.parse_args()
#end parse_args


if __name__ == "__main__":
    main()
#end if
