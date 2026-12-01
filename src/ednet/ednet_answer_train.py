import argparse
import copy
import os
from argparse import Namespace

import torch
import torch.nn.functional as F
from torch import optim

torch.set_float32_matmul_precision('high')

from .ednet_model import xKTGNNModel, GRUModelWithRGCN, add_xktgnn_args, xktgnn_kwargs
from .ednet_answer import QuizRankingWrapper
from . import gkt

# The EdNet counterpart of xktsim/xktsim_answer_train.py. EdNet has no
# ground-truth knowledge state, so there is no xktsim_train.py pretraining
# step and no --base-loss: the xKTGNN base model is trained from scratch,
# together with its answer head, on the BPR ranking loss over each question's
# correct / incorrect answer slots alone (--unfreeze-base is implied). The
# data, split and batching are gkt.prepare_data's, so every model in this
# directory sees the same students; training batches are length-bucketed
# (gkt.LengthBucketSampler) as gkt.train's are; the base model's input is
# the raw gkt.sphere_features.

NUM_RELATIONS = 1
NUM_BASES = 4

BATCH_SIZE = 5
EPOCHS = 500
LR = 1e-2
DROPOUT = 0.2
# Early stopping and the train/valid/test split, matching gkt.py.
PATIENCE = 10
TRAIN_FRAC = gkt.TRAIN_FRAC
VALID_FRAC = gkt.VALID_FRAC

ANSWER_MODEL_PATH_SOFTMIN = os.path.join("data", "models", "ednet", "ednet_answer_softmin.pt")


def gnn_out_path(path):
    """Default model path under --gnn-out: `path` with a _gnn_out suffix,
    since GRUModelWithRGCN's state_dict doesn't match xKTGNNModel's."""
    root, ext = os.path.splitext(path)
    return f"{root}_gnn_out{ext}"
#end gnn_out_path


def answer_model_path(gnn_out = False, ood = False):
    """The default wrapper checkpoint path: ANSWER_MODEL_PATH_SOFTMIN, its
    _gnn_out variant under --gnn-out, and gkt.ood_path's under --ood."""
    path = gnn_out_path(ANSWER_MODEL_PATH_SOFTMIN) if gnn_out else ANSWER_MODEL_PATH_SOFTMIN
    return gkt.ood_path(path, ood)
#end answer_model_path

MODEL_TYPES = ["xKTGNN"]
HEADS = ["softmin"]


def build_graph(adj_matrices):
    """Convert adjacency matrices to PyG-style edge_index and edge_type
    tensors, one relation type per matrix, as xktsim_train.build_graph.
    EdNet's single relation is the symmetric tag co-occurrence graph."""
    sources, targets, types = [], [], []
    for rel_idx, adj in enumerate(adj_matrices):
        src, dst = adj.nonzero(as_tuple=True)
        sources.append(src)
        targets.append(dst)
        types.append(torch.full_like(src, rel_idx))
    #end for
    edge_index = torch.stack([torch.cat(sources), torch.cat(targets)]).long()
    edge_type = torch.cat(types).long()
    return edge_index, edge_type
#end build_graph


def build_base_model(model_type, num_nodes, dropout = 0.0, model_kwargs = None):
    """model_kwargs: xKTGNNModel's options (ednet_model.xktgnn_kwargs).
    Its gnn_out (--gnn-out) swaps in GRUModelWithRGCN."""
    if model_type == "xKTGNN":
        model_kwargs = dict(model_kwargs or {})
        model_cls = GRUModelWithRGCN if model_kwargs.pop("gnn_out", False) else xKTGNNModel
        return model_cls(num_nodes, NUM_RELATIONS, NUM_BASES, dropout, **model_kwargs)
    #end if
    raise ValueError(f"Unknown model_type: {model_type}")
#end build_base_model


def build_wrapper(base_model, quiz_answer_mask, head, log_tau = gkt.LOG_TAU):
    """head == 'softmin': SoftminScorer, scoring each question's correct
    answer by a soft minimum of its tags' logits, with the
    fixed temperature exp(log_tau), and its incorrect answer by a learned
    bias."""
    if head == "softmin":
        return QuizRankingWrapper(base_model, quiz_answer_mask, log_tau)
    #end if
    raise ValueError(f"Unknown head: {head}")
#end build_wrapper


def sphere_input(sphere):
    """gkt.prepare_data's build_input for the base model: the
    gkt.sphere_features themselves, uint8 (the model converts them to
    float)."""
    return sphere
#end sphere_input


def bpr_ranking_loss(answer_scores, answer_idx):
    """Bayesian Personalized Ranking loss: push the other answer's score
    below the score of the answer the student picked.

    answer_scores: (T, B, Q, 2)
    answer_idx:    (T, B, Q) long -- the picked slot (gkt.CORRECT_SLOT /
                   INCORRECT_SLOT), -1 where there is no scored question
    """
    num_slots = answer_scores.shape[-1]
    valid = answer_idx != -1
    picked = answer_idx.clamp(min = 0)
    pos_score = torch.gather(answer_scores, -1, picked.unsqueeze(-1))  # (T, B, Q, 1)
    is_pos = F.one_hot(picked, num_classes = num_slots).bool()          # (T, B, Q, 2)

    diff = pos_score - answer_scores            # (T, B, Q, 2)
    loss_per_pair = F.softplus(-diff)            # -log(sigmoid(diff))

    neg_mask = (~is_pos) & valid.unsqueeze(-1)
    return (loss_per_pair * neg_mask).sum() / (neg_mask.sum() + 1e-8)
#end bpr_ranking_loss


def l_plus_loss(concept_logits, quiz_ids, answer_idx, answer_mask):
    """--l-plus: positive-only mastery loss, the EdNet counterpart of
    junyi_answer_train.l_plus_loss. For every (t, b) step, each tag of a
    question the student answered correctly (answer_idx == CORRECT_SLOT) has
    its logit pushed up. A tag shared by several such questions in the
    step's bundle counts once. Incorrect answers contribute nothing, and
    every term is BCE-with-logits against a target of 1 (= softplus(-logit)),
    which decreases monotonically in the logit, so this loss never pushes a
    logit down. EdNet's tag graph is symmetric co-occurrence, with no
    prerequisite direction, so unlike Junyi's version only the question's
    own tags are targeted.

    concept_logits: (T, B, N)
    quiz_ids:       (T, B) long, -1 where no bundle was submitted
    answer_idx:     (T, B, Q) long, -1 where there is no scored question
    answer_mask:    (NUM_BUNDLES, Q, 2, N) bool quiz bank
    Returns the mean over every selected (t, b, tag) entry, or 0 if the
    batch has no correct answers.
    """
    tags = answer_mask[quiz_ids.clamp(min = 0), :, gkt.CORRECT_SLOT]  # (T, B, Q, N)
    correct = (answer_idx == gkt.CORRECT_SLOT) & (quiz_ids != -1).unsqueeze(-1)  # (T, B, Q)
    mask = (tags & correct.unsqueeze(-1)).any(dim = 2)  # (T, B, N)

    if not mask.any():
        return concept_logits.new_zeros(())
    #end if

    return F.softplus(-concept_logits[mask]).mean()
#end l_plus_loss


INIT_INCORRECT_BIAS = 0.5


def init_incorrect_bias(wrapper, value = INIT_INCORRECT_BIAS):
    """Set wrapper.scorer.incorrect_bias to the constant value (0.5 by
    default). Returns the new bias."""
    with torch.no_grad():
        wrapper.scorer.incorrect_bias.fill_(value)
    #end with
    return float(wrapper.scorer.incorrect_bias)
#end init_incorrect_bias


def ranking_hits(answer_scores, answer_idx):
    """How many scored questions' top-scoring answer is the one the student
    picked, as a 0-d tensor on answer_scores' device (no host sync)."""
    valid = answer_idx != -1
    return ((answer_scores.argmax(dim = -1) == answer_idx) & valid).sum()
#end ranking_hits


def train_one_epoch(wrapper, loader, optimizer, edge_index, edge_type, device, l_plus = False):
    """Returns the epoch's mean BPR loss, each batch weighted by its scored
    question count: length-bucketed batches vary a lot in how many questions
    they hold, so a one-batch-one-vote mean would over/under-count buckets.
    As in gkt.train_one_epoch.

    l_plus: --l-plus, add l_plus_loss to every batch's BPR loss."""
    # Summed on the device and read once at the end: a .item() per batch
    # would make every batch wait for the GPU. Double, like the Python float
    # sum it replaces.
    total_loss = 0.0
    total_weight = 0
    for batch in loader:
        # Checked on the CPU copy, for the same reason.
        n = int((batch[2] != -1).sum())
        if n == 0:
            continue
        #end if
        sphere, quiz_ids, answer_idx, _, _ = loader.dataset.to_device(batch, device)

        concept_logits, answer_scores = wrapper(sphere, edge_index, edge_type, quiz_ids)
        loss = bpr_ranking_loss(answer_scores, answer_idx)
        if l_plus:
            loss = loss + l_plus_loss(concept_logits, quiz_ids, answer_idx, wrapper.scorer.answer_mask)
        #end if

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.detach().double() * n
        total_weight += n
    #end for
    return float(total_loss) / (total_weight + 1e-8)
#end train_one_epoch


def evaluate(wrapper, dataset, edge_index, edge_type, batch_size, device, on_batch = None):
    """(BPR loss, ranking accuracy) over every scored question of dataset.
    With two slots each scored question is one BPR pair, so weighting each
    batch's mean by its question count gives the split-wide mean. Students
    are batched longest trace first (StudentSet.loader's by_length) to pad
    as little as possible; the totals don't depend on the batching.
    on_batch (optional): as gkt.evaluate_in_batches' -- called as
    on_batch(rows, answer_scores, quiz_ids, answer_idx) for every batch with
    a scored question, rows being its students' dataset rows."""
    wrapper.eval()
    # loss_sum and hits stay on the device until the end, as in
    # train_one_epoch.
    loss_sum, hits, count = 0.0, 0, 0.0
    order = dataset.length_order()
    first = 0
    with torch.no_grad():
        for batch in dataset.loader(batch_size, pin_memory = (device.type == "cuda"), by_length = True):
            rows = order[first:first + batch[1].shape[0]]
            first += rows.shape[0]
            n = (batch[2] != -1).sum().item()  # CPU tensor: no sync.
            if n == 0:
                continue
            #end if
            sphere, quiz_ids, answer_idx, _, _ = dataset.to_device(batch, device)
            _, answer_scores = wrapper(sphere, edge_index, edge_type, quiz_ids)
            loss_sum += bpr_ranking_loss(answer_scores, answer_idx).double() * n
            hits += ranking_hits(answer_scores, answer_idx)
            count += n
            if on_batch is not None:
                on_batch(rows, answer_scores, quiz_ids, answer_idx)
            #end if
        #end for
    #end with
    return float(loss_sum) / (count + 1e-8), float(hits) / (count + 1e-8)
#end evaluate


def main(model_type = "xKTGNN", head = "softmin", lr = LR, base_lr = None, epochs = EPOCHS,
         patience = PATIENCE, l2 = 0.0, dropout = DROPOUT, model_kwargs = None, batch_size = BATCH_SIZE,
         eval_batch_size = BATCH_SIZE, ood = False, num_students = None, min_steps = 0, max_steps = None,
         length_buckets = True, log_tau = gkt.LOG_TAU, model_path = None, l_plus = False):
    """l_plus: --l-plus (see l_plus_loss). It is added to the training loss
    only. Validation, early stopping and the test score stay on the BPR loss
    alone, as in junyi_answer_train.py."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = gkt.prepare_data(Namespace(train_frac = TRAIN_FRAC, valid_frac = VALID_FRAC, ood = ood,
                                      num_students = num_students, min_steps = min_steps,
                                      max_steps = max_steps), device,
                            build_input = sphere_input)
    num_tags, adjacency, answer_mask, train_set, valid_set, test_set = data

    base_model = build_base_model(model_type, num_tags, dropout, model_kwargs)
    wrapper = build_wrapper(base_model, answer_mask, head, log_tau)
    wrapper.to(device)

    edge_index, edge_type = build_graph([adjacency])
    edge_index = edge_index.to(device)
    edge_type = edge_type.to(device)

    init_bias = init_incorrect_bias(wrapper)
    print(f"Initial incorrect_bias: {init_bias:.4f}", flush = True)

    loader = train_set.loader(batch_size, shuffle = True, pin_memory = (device.type == "cuda"),
                              bucket = length_buckets)

    init_loss, init_acc = evaluate(wrapper, valid_set, edge_index, edge_type, eval_batch_size, device)
    print(f"Initial validation loss: {init_loss:.4f}, accuracy: {init_acc:.4f}", flush = True)

    param_groups = [
        {"params": wrapper.scorer.parameters(), "lr": lr},
        {"params": wrapper.base_model.parameters(), "lr": base_lr if base_lr is not None else lr},
    ]
    # No weight decay by default: it would pull incorrect_bias toward 0. Same as gkt.py's --l2.
    optimizer = optim.AdamW(param_groups, weight_decay = l2)

    # Early stopping on validation loss, checked and printed every epoch:
    # training stops once `patience` consecutive epochs pass without
    # a new best, and the best epoch's weights are restored before testing
    # and saving. Same scheme as gkt.train.
    best_valid_loss = init_loss
    best_state = copy.deepcopy(wrapper.state_dict())
    epochs_without_improvement = 0

    for epoch in range(epochs):
        wrapper.train()
        train_loss = train_one_epoch(wrapper, loader, optimizer, edge_index, edge_type, device, l_plus = l_plus)

        v_loss, v_acc = evaluate(wrapper, valid_set, edge_index, edge_type, eval_batch_size, device)
        print(
            f"Epoch {epoch + 1}: train loss {train_loss:.4f}, "
            f"valid loss {v_loss:.4f}, valid acc {v_acc:.4f}",
            flush = True,
        )

        if v_loss < best_valid_loss:
            best_valid_loss = v_loss
            best_state = copy.deepcopy(wrapper.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(
                    f"Early stopping at epoch {epoch + 1}: no validation-loss "
                    f"improvement in {patience} epochs (best: {best_valid_loss:.4f}).",
                    flush = True,
                )
                break
            #end if
        #end if/else
    #end for

    wrapper.load_state_dict(best_state)

    test_loss, test_acc = evaluate(wrapper, test_set, edge_index, edge_type, eval_batch_size, device)
    print(f"Test loss: {test_loss:.4f}, accuracy: {test_acc:.4f}", flush = True)

    # The whole wrapper -- base model and head -- since both were trained here.
    model_path = model_path or answer_model_path((model_kwargs or {}).get("gnn_out", False), ood)
    os.makedirs(os.path.dirname(model_path), exist_ok = True)
    torch.save(wrapper.state_dict(), model_path)
#end main


def parse_args():
    parser = argparse.ArgumentParser(
        description = "Train a xKTGNN base model and its answer-scoring head from scratch on "
                      "preprocess_ednet.py's EdNet-KT3 data."
    )
    parser.add_argument(
        "--model-type", choices = MODEL_TYPES, default = "xKTGNN",
        help = "Base model architecture; only xKTGNN is ported. Default: %(default)s",
    )
    parser.add_argument(
        "--head", choices = HEADS, default = "softmin",
        help = "Answer-scoring head; only 'softmin' (soft minimum of each question's tag logits, "
               "temperature fixed by --tau) is ported. Default: %(default)s",
    )
    parser.add_argument("--tau", type = float, default = gkt.LOG_TAU, help = gkt.TAU_HELP)
    parser.add_argument("--lr", type = float, default = LR, help = "AdamW learning rate for the head. Default: %(default)s")
    parser.add_argument(
        "--base-lr", type = float, default = None,
        help = "AdamW learning rate for the base model. Default: same as --lr",
    )
    parser.add_argument(
        "--l2", type = float, default = 0.0,
        help = "AdamW weight decay, for the head and the base model. Default: %(default)s",
    )
    parser.add_argument("--epochs", type = int, default = EPOCHS, help = "Maximum training epochs. Default: %(default)s")
    parser.add_argument("--batch-size", type = int, default = BATCH_SIZE, help = "Training batch size (students). Default: %(default)s")
    parser.add_argument("--eval-batch-size", type = int, default = BATCH_SIZE,
                        help = "Evaluation batch size (students). Default: %(default)s")
    parser.add_argument(
        "--patience", type = int, default = PATIENCE,
        help = "Early stopping: stop once this many consecutive epochs pass without a new best "
               "validation loss; the best epoch's weights are tested and saved. Default: %(default)s",
    )
    parser.add_argument("--dropout", type = float, default = DROPOUT, help = "Base model dropout. Default: %(default)s")
    parser.add_argument("--ood", action = "store_true", help = gkt.OOD_HELP)
    parser.add_argument("--num-students", type = int, default = None, help = gkt.NUM_STUDENTS_HELP)
    parser.add_argument("--min-steps", type = int, default = 0, help = gkt.MIN_STEPS_HELP)
    parser.add_argument("--max-steps", type = int, default = None, help = gkt.MAX_STEPS_HELP)
    parser.add_argument("--no-length-buckets", action = "store_true", help = gkt.NO_LENGTH_BUCKETS_HELP)
    parser.add_argument(
        "--l-plus", action = "store_true",
        help = "Add l_plus_loss to the training loss: for each question the student answers "
               "correctly, push the logits of its tags (spheres) up, through BCE-with-logits "
               "against a target of 1. Incorrect answers add nothing. Training loss only; "
               "validation, early stopping and the test score stay on the BPR loss.",
    )
    parser.add_argument(
        "--model-path", default = None,
        help = "Path to save the trained wrapper's (base model and head) state_dict to. "
               f"Default: {answer_model_path()} (or {answer_model_path(gnn_out = True)} under "
               f"--gnn-out), with an _ood suffix under --ood.",
    )
    add_xktgnn_args(parser)
    return parser.parse_args()
#end parse_args

if __name__ == "__main__":
    args = parse_args()
    main(model_type = args.model_type, head = args.head, lr = args.lr, base_lr = args.base_lr,
         epochs = args.epochs, patience = args.patience, l2 = args.l2, dropout = args.dropout,
         model_kwargs = xktgnn_kwargs(args), batch_size = args.batch_size,
         eval_batch_size = args.eval_batch_size, ood = args.ood, num_students = args.num_students,
         min_steps = args.min_steps, max_steps = args.max_steps, length_buckets = not args.no_length_buckets,
         log_tau = args.tau, model_path = args.model_path, l_plus = args.l_plus)
#end if
