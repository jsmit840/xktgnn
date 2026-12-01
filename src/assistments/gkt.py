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
from .assistments_train import (
    load_prerequisite_adjacency, select_and_split_students, TRANSITION_THRESHOLD,
    halve_students, latter_half_mask, minority_f1, HALF_HELP, OOD_HELP, ood_path,
)

# Graph-based Knowledge Tracing (Nakagawa, Iwasawa & Matsuo, "Graph-based
# Knowledge Tracing: Modeling Student Proficiency Using Graph Neural
# Network", RLGM @ ICLR 2019, https://rlgm.github.io/papers/70.pdf).
#
# Concepts are ASSISTments "topics" (matching assistments_model.py's granularity). At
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

# See assistments_train.py's MAX_SEQ_LEN comment: ASSISTments per-student sequence
# lengths are extremely long-tailed, and GKT.forward runs one Python-level
# step per time step (each step touching every one of the N concept
# nodes), so an uncapped outlier sequence dominates a whole batch's cost.
MAX_SEQ_LEN = 200

MODEL_PATH = os.path.join("data", "models", "assistments", "gkt.pt")
GKT_TRACES_PATH = os.path.join("data", "assistments", "gkt_traces.pt")
# The "prerequisite" graph assistments_model.py/assistments_train.py condition
# on -- adjacency[i, j] = True means topic i requires topic j. ASSISTments
# ships no prerequisite relations, so unless an external graph is supplied via
# --prerequisite-path this is derived from the training split (see
# assistments_train.build_prerequisite_adjacency), and None means "derive it".
PREREQUISITE_PATH = None


class MLP(nn.Module):
    """Linear -> ReLU -> dropout -> Linear -> BatchNorm, matching the
    paper's Appendix B implementation notes ("apply dropout from the hidden
    vectors to the output vectors ... and apply batch normalization for the
    output layers")."""

    def __init__(self, in_size, hidden_size, out_size, dropout):
        super().__init__()
        self.fc1 = nn.Linear(in_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, out_size)
        self.dropout = nn.Dropout(dropout)
        self.bn = nn.BatchNorm1d(out_size)
    #end __init__

    def forward(self, x):
        h = self.dropout(F.relu(self.fc1(x)))
        return self.bn(self.fc2(h))
    #end forward
#end MLP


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
                 mlp_hidden_size=MLP_HIDDEN_SIZE, dropout=DROPOUT, use_compile=True):
        super().__init__()
        self.num_concepts = num_concepts
        self.embed_size = embed_size
        self.hidden_size = hidden_size

        self.concept_embed = nn.Embedding(num_concepts, embed_size)  # E_c
        self.interaction_embed = nn.Embedding(2 * num_concepts, embed_size)  # E_x

        self.f_self = MLP(hidden_size + embed_size, mlp_hidden_size, hidden_size, dropout)
        self.f_outgo = MLP(2 * (hidden_size + embed_size), mlp_hidden_size, hidden_size, dropout)
        self.f_income = MLP(2 * (hidden_size + embed_size), mlp_hidden_size, hidden_size, dropout)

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
        # only when batch size changes -- mirrors assistments_model.xKTGNNModel.
        self._step = torch.compile(self._step, dynamic=True) if use_compile else self._step
    #end __init__

    def _step(self, i, correct_t, c_embed_all, h, adjacency, adjacency_t, batch_idx):
        """One timestep: i (B,) is the concept answered, correct_t (B,) is
        whether it was answered correctly, h (B, N, H) is the hidden state
        entering this step. Returns the updated hidden state and this step's
        logits (B, N)."""
        B, N, H = h.shape[0], self.num_concepts, self.hidden_size

        # x_embed = self.concept_embed(i)

        x_idx = i + N * correct_t
        x_embed = self.interaction_embed(x_idx)  # (B, e)

        # h'_k for every k defaults to [h_k, E_c(k)]; overwritten below
        # for k = i with [h_i, E_x(x_t)].
        h_prime = torch.cat([h, c_embed_all.unsqueeze(0).expand(B, -1, -1)], dim=-1)  # (B, N, H+e)

        h_i = h[batch_idx, i]  # (B, H)
        h_prime_i = torch.cat([h_i, x_embed], dim=-1)  # (B, H+e)
        h_prime = h_prime.index_put((batch_idx, i), h_prime_i)

        # fneighbor(h'_i, h'_k) for every k, vectorized: only node i is
        # ever a "source", so this is O(N) per step rather than O(N^2).
        h_prime_i_exp = h_prime_i.unsqueeze(1).expand(-1, N, -1)  # (B, N, H+e)
        pair_ik = torch.cat([h_prime_i_exp, h_prime], dim=-1).reshape(B * N, -1)  # [h'_i, h'_k]

        out_msg = self.f_outgo(pair_ik).reshape(B, N, H)
        inc_msg = self.f_income(pair_ik).reshape(B, N, H)

        a_out = adjacency[i]    # (B, N): A[i, k], outgoing i -> k
        a_in = adjacency_t[i]   # (B, N): A[k, i], incoming k -> i
        m = a_out.unsqueeze(-1) * out_msg + a_in.unsqueeze(-1) * inc_msg  # (B, N, H)

        m_self = self.f_self(h_prime_i)  # (B, H)
        m = m.index_put((batch_idx, i), m_self)

        m_tilde = self.erase_add(m.reshape(B * N, H)).reshape(B, N, H)
        h_new = self.gru_cell(m_tilde.reshape(B * N, H), h.reshape(B * N, H)).reshape(B, N, H)

        logits = self.out_proj(h_new).squeeze(-1) + self.out_bias.unsqueeze(0)  # (B, N)
        return h_new, logits
    #end _step

    def forward(self, concept, correct, adjacency):
        """concept: (T, B) long, concept answered at each step (padding may
        be any value -- padded steps are excluded from the loss by the
        caller's `valid` mask, so their contribution here is discarded, not
        masked out internally).
        correct: (T, B) long/bool, 0/1 whether that answer was correct.
        adjacency: (N, N) float, adjacency[i, j] = statistics-based
        transition weight from concept i to concept j.

        Returns logits (T, B, N): logits[t] predicts, for every concept k,
        the probability the student answers k correctly at step t+1 (i.e.
        it is produced from the hidden state h^{t+1} in the paper's
        notation).
        """
        T, B = concept.shape
        N, H = self.num_concepts, self.hidden_size
        device = concept.device
        batch_idx = torch.arange(B, device=device)

        h = self.h_init.view(1, 1, H).expand(B, N, H).contiguous()

        all_concepts = torch.arange(N, device=device)
        c_embed_all = self.concept_embed(all_concepts)  # (N, e)
        adjacency_t = adjacency.t()  # static across timesteps -- hoisted out of the loop

        concept_clamped = concept.clamp(min=0, max=N - 1)  # (T, B)
        correct_clamped = correct.long().clamp(min=0, max=1)  # (T, B)

        outputs = []
        for t in range(T):
            h, logits = self._step(
                concept_clamped[t], correct_clamped[t], c_embed_all, h, adjacency, adjacency_t, batch_idx)
            outputs.append(logits)
        #end for

        return torch.stack(outputs, dim=0)  # (T, B, N)
    #end forward
#end GKTModel


def build_graph_tensor(adjacency):
    return adjacency.float()
#end build_graph_tensor


def build_padded_tensors(students, student_ids, max_seq_len: Optional[int] = MAX_SEQ_LEN):
    """Right-pads each selected student's (concept, correct) sequence to the
    split's longest member (capped at max_seq_len, truncating from the
    start -- see assistments_train.build_padded_tensors for why).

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


def gather_next_step_predictions(logits, target_concept, target_correct):
    """logits: (T, B, N). Gathers logits[t, b, target_concept[t, b]] for
    every (t, b), i.e. the model's predicted logit for whichever concept was
    actually answered next."""
    target_concept_clamped = target_concept.clamp(min=0)
    pred = torch.gather(logits, 2, target_concept_clamped.unsqueeze(-1)).squeeze(-1)  # (T, B)
    return pred, target_correct.float()
#end gather_next_step_predictions


def loss_func(logits, target_concept, target_correct, valid):
    pred, target = gather_next_step_predictions(logits, target_concept, target_correct)
    bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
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
    see assistments_train.evaluate_in_batches for why (bounds peak CUDA memory to
    one chunk regardless of split size)."""
    model.eval()
    loss_sum = 0.0
    mask_sum = 0.0
    TP = FP = FN = TN = 0.0

    dataset = TensorDataset(
        concept.transpose(0, 1), correct.transpose(0, 1),
        target_concept.transpose(0, 1), target_correct.transpose(0, 1), valid.transpose(0, 1),
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        pin_memory=(device.type == "cuda"), num_workers=0)

    with torch.no_grad():
        for concept_b, correct_b, tgt_c_b, tgt_r_b, valid_b in loader:
            concept_b = concept_b.transpose(0, 1).to(device, non_blocking=True)
            correct_b = correct_b.transpose(0, 1).to(device, non_blocking=True)
            tgt_c_b = tgt_c_b.transpose(0, 1).to(device, non_blocking=True)
            tgt_r_b = tgt_r_b.transpose(0, 1).to(device, non_blocking=True)
            valid_b = valid_b.transpose(0, 1).to(device, non_blocking=True)

            logits = model(concept_b, correct_b, adjacency)
            loss = loss_func(logits, tgt_c_b, tgt_r_b, valid_b)
            mask = valid_b.float().sum().item()
            loss_sum += loss.item() * mask
            mask_sum += mask

            pred, target = gather_next_step_predictions(logits, tgt_c_b, tgt_r_b)
            pred_b = pred[valid_b] > 0
            gold_b = target[valid_b].bool()
            TP += (pred_b & gold_b).sum().item()
            FP += (pred_b & ~gold_b).sum().item()
            FN += (~pred_b & gold_b).sum().item()
            TN += (~pred_b & ~gold_b).sum().item()
        #end for
    #end with

    valid_loss = loss_sum / (mask_sum + 1e-8)

    # See assistments_train.evaluate_in_batches: converting to tensors here
    # reproduces evaluation()'s torch semantics (0/0 -> nan) for metrics
    # that are genuinely undefined on a given split, instead of crashing.
    TP, FP, FN, TN = (torch.tensor(x) for x in (TP, FP, FN, TN))
    acc = (TP + TN) / (TP + FP + FN + TN)
    p, r, f1 = minority_f1(TP, FP, FN, TN)
    return valid_loss, acc, p, r, f1
#end evaluate_in_batches


def train_one_epoch(model, loader, optimizer, adjacency, device):
    total_loss = 0
    for concept, correct, target_concept, target_correct, valid in loader:
        concept = concept.transpose(0, 1).to(device, non_blocking=True)
        correct = correct.transpose(0, 1).to(device, non_blocking=True)
        target_concept = target_concept.transpose(0, 1).to(device, non_blocking=True)
        target_correct = target_correct.transpose(0, 1).to(device, non_blocking=True)
        valid = valid.transpose(0, 1).to(device, non_blocking=True)

        logits = model(concept, correct, adjacency)
        loss = loss_func(logits, target_concept, target_correct, valid)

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
    assistments_train.train/assistments_answer_train.main's early-stopping convention.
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

    dataset = TensorDataset(*(t.transpose(0, 1) for t in train_tensors))
    loader = DataLoader(
        dataset, batch_size=config["batch_size"], shuffle=True,
        pin_memory=(device.type == "cuda"), num_workers=0)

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


def prepare_data(args, device):
    """Loads gkt_traces.pt, splits it and builds the adjacency and padded
    train/valid/test tensors -- everything main()/gkt_optuna.py need that
    doesn't depend on the model's hyperparameters. Returns
    (num_topics, adjacency, train_tensors, valid_tensors, test_tensors)."""
    traces = torch.load(args.traces_path)

    students = traces["students"]
    num_topics = len(traces["topics"])

    train_ids, valid_ids, test_ids = select_and_split_students(students, args.num_students, args.ood)
    print(f"{len(train_ids)} train / {len(valid_ids)} valid / {len(test_ids)} test students", flush=True)

    # Before the adjacency, so either source is built from the first halves
    # the model trains on.
    if args.half:
        halve_students(students, train_ids, "concept")
    #end if

    if args.adjacency_source == "prerequisite":
        # The same graph assistments_model.py/assistments_train.py condition
        # on. For ASSISTments that is itself derived from the training split's
        # transition statistics, so this differs from the branch below only in
        # being thresholded to 0/1 rather than carrying the continuous
        # transition strength -- unless --prerequisite-path supplies a real,
        # externally authored skill graph, in which case it is genuinely
        # independent of student behaviour. Either way it is built after the
        # split, so there is no leakage.
        adjacency = build_graph_tensor(load_prerequisite_adjacency(
            students, train_ids, num_topics, args.prerequisite_path,
            args.transition_threshold)).to(device)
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
    # evaluate_in_batches) -- see assistments_train.py's main() for why.
    return num_topics, adjacency, train_tensors, valid_tensors, test_tensors
#end prepare_data


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_topics, adjacency, train_tensors, valid_tensors, test_tensors = prepare_data(args, device)

    model =GKTModel(num_topics, args.embed_size, args.hidden_size, args.mlp_hidden_size, args.dropout).to(device)

    config = {
        "epochs": args.epochs, "lr": args.lr, "l2": args.l2,
        "batch_size": args.batch_size, "eval_batch_size": args.eval_batch_size,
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
    return build_parser().parse_args()
#end parse_args


def build_parser():
    """parse_args' parser, exposed so gkt_optuna.py can add its own flags on
    top of these."""
    parser = argparse.ArgumentParser(
        description="Train a GKTModel (Graph-based Knowledge Tracing) on the preprocessed ASSISTments dataset.")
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
        "--adjacency-source", choices=["transition", "prerequisite"], default="transition",
        help="'transition' (default) builds gkt_preprocess.py's statistics-based transition "
             "graph from the training-split students only, after the split (see main()). "
             "'prerequisite' uses the graph assistments_model.py/assistments_train.py "
             "condition on -- an external skill graph if --prerequisite-path names one, "
             "otherwise that same transition graph thresholded at "
             "--transition-threshold.",
    )
    parser.add_argument("--half", action="store_true", help=HALF_HELP)
    parser.add_argument("--traces-path", default=GKT_TRACES_PATH)
    parser.add_argument(
        "--model-path", default=None,
        help=f"Path to save the trained model's state_dict to. Default: {MODEL_PATH} "
             f"({ood_path(MODEL_PATH)} under --ood).",
    )
    parser.add_argument(
        "--prerequisite-path", default=PREREQUISITE_PATH,
        help="An external topic prerequisite graph, as a {\"topics\", \"adjacency\"} .pt, "
             "used by --adjacency-source prerequisite. ASSISTments ships none, so by default "
             "that source derives the graph from the training split instead.",
    )
    parser.add_argument(
        "--transition-threshold", type=float, default=TRANSITION_THRESHOLD,
        help="Transition strength above which the derived prerequisite graph keeps an edge, "
             "under --adjacency-source prerequisite without --prerequisite-path. "
             f"Default: {TRANSITION_THRESHOLD}.",
    )
    return parser
#end build_parser


if __name__ == "__main__":
    main()
#end if
