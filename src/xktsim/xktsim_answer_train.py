import argparse
import copy
import os
import pickle

import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import TensorDataset, DataLoader

from .xktsim_model import (
    GRUModel, GRUHMMModel, TransformerModel, TransformerHMMModel,
    RGCNOnlyModel, xKTGNNModel, RGCNLSTMModel, xKTGNNOutModel,
    GNN_HIDDEN_SHAPE, add_xktgnn_args, xktgnn_kwargs,
)
from .xktsim_answer import (
    QuizRankingWrapper, QuizRankingWrapperGNN, QuizRankingWrapperGNNGroundTruth, ProductScorer, SoftminScorer,
    build_answer_graph,
)
from .gkt import LOG_TAU, TAU_HELP, confusion, metrics
from .concept_space import (
    REQUIRED, DERIVED, NUM_MIS, NUM_SPHERE, NUM_CONCEPTS, add_cs1c_arg, load_data_pickle,
    model_path as default_model_path,
)

NUM_RELATIONS = 4
NUM_BASES = 4

BATCH_SIZE = 5
EPOCHS = 500
LR = 1e-2
# Early stopping and the train/valid/test split, matching gkt.py.
PATIENCE = 10
TRAIN_FRAC = 0.7
VALID_FRAC = 0.2

MODEL_PATH = default_model_path("xktsim.pt")
# xktsim_train.py --no-profile's base model, loaded with --no-profile.
MODEL_PATH_NO_PROFILE = default_model_path("xktsim_no_profile.pt")
ANSWER_MODEL_PATH = default_model_path("xktsim_answer.pt")
ANSWER_MODEL_PATH_GNN = default_model_path("xktsim_answer_gnn.pt")
ANSWER_MODEL_PATH_GNN_GT = default_model_path("xktsim_answer_gnn_gt.pt")
ANSWER_MODEL_PATH_PRODUCT = default_model_path("xktsim_answer_product.pt")
ANSWER_MODEL_PATH_SOFTMIN = default_model_path("xktsim_answer_softmin.pt")
FT_EXTENSION = "_post"

HEADS = ["scorer", "gnn", "gnn-gt", "product", "softmin"]


def build_graph(adj_matrices):
    """Convert adjacency matrices to PyG edge_index and edge_type tensors.
    Mirrors xktsim_train.build_graph so the frozen base model sees the same
    graph it was pretrained with."""
    sources, targets, types = [], [], []
    for rel_idx, adj in enumerate(adj_matrices):
        for i, row in enumerate(adj):
            for j, val in enumerate(row):
                if val:
                    sources.append(i)
                    targets.append(j)
                    types.append(rel_idx)
    edge_index = torch.tensor([sources, targets], dtype = torch.long)
    edge_type = torch.tensor(types, dtype = torch.long)
    return edge_index, edge_type
#end build_graph


def build_base_model(model_type, dropout = 0.0, model_kwargs = None):
    """Same model_type dispatch as xktsim_train.trial_train, needed to
    reconstruct the architecture before loading its pretrained state_dict.
    model_kwargs: xKTGNNModel's options (xktsim_model.xktgnn_kwargs), which
    must match xktsim_train.py's; ignored by the other model types."""
    if (model_kwargs or {}).get("no_profile") and model_type != "xKTGNN":
        # Only xKTGNNModel can drop the profile from its input.
        raise ValueError(f"--no-profile requires --model-type xKTGNN, got {model_type}.")
    #end if
    if model_type == "GRU":
        return GRUModel(dropout)
    elif model_type == "RGCNOnly":
        return RGCNOnlyModel(NUM_RELATIONS, NUM_BASES, dropout)
    elif model_type == "xKTGNN":
        return xKTGNNModel(NUM_RELATIONS, NUM_BASES, dropout, **(model_kwargs or {}))
    elif model_type == "RGCNLSTM":
        return RGCNLSTMModel(NUM_RELATIONS, NUM_BASES, dropout)
    elif model_type == "xKTGNNOut":
        return xKTGNNOutModel(NUM_RELATIONS, NUM_BASES, dropout)
    elif model_type == "Transformer":
        return TransformerModel(dropout)
    elif model_type == "TransformerHMM":
        return TransformerHMMModel(dropout)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
#end build_base_model


def build_wrapper(base_model, quiz_answer_mask, head, freeze_base = True, log_tau = LOG_TAU):
    """head == 'scorer': the closed-form QuizAnswerScorer head (no parameters,
    so only --base-loss can train its base model).
    head == 'gnn': the learned GCNScorer head fed by a frozen base model's
    predicted knowledge state (QuizRankingWrapperGNN).
    head == 'gnn-gt': the same GCNScorer head, but fed the true knowledge-state
    labels directly instead of a base model's predictions (QuizRankingWrapperGNNGroundTruth).
    head == 'product': ProductScorer, the soft product-of-probabilities version
    of 'scorer' (as in gkt.py), whose only learned parameter is the
    "I don't know" bias.
    head == 'softmin': SoftminScorer, the same but scoring each answer by a
    soft minimum of its concept logits times its concept count, with the
    fixed temperature exp(log_tau).
    freeze_base = False leaves the base model trainable (every head but
    'gnn-gt')."""
    if head == "scorer":
        return QuizRankingWrapper(base_model, quiz_answer_mask, freeze_base = freeze_base)
    elif head == "gnn":
        return QuizRankingWrapperGNN(base_model, GNN_HIDDEN_SHAPE, freeze_base)
    elif head == "gnn-gt":
        return QuizRankingWrapperGNNGroundTruth(GNN_HIDDEN_SHAPE)
    elif head == "product":
        return QuizRankingWrapper(base_model, quiz_answer_mask, ProductScorer(quiz_answer_mask), freeze_base)
    elif head == "softmin":
        return QuizRankingWrapper(base_model, quiz_answer_mask, SoftminScorer(quiz_answer_mask, log_tau), freeze_base)
    else:
        raise ValueError(f"Unknown head: {head}")
#end build_wrapper


def call_wrapper(wrapper, mis, sphere, edge_index, edge_type, quiz_ids, quiz_answer_mask, knowledge_state = None):
    """Dispatches to whichever wrapper `build_wrapper` constructed. Both GNN
    wrappers need a freshly built answer graph every call (it depends on
    quiz_ids, unlike the scorer head's precomputed answer_mask buffer), via
    build_answer_graph -- the concept-concept edges are the same edge_index
    passed to the frozen base model, with edge_type dropped since GCNConv (unlike
    the base model's RGCNConv) has no notion of relation type."""
    if isinstance(wrapper, QuizRankingWrapperGNNGroundTruth):
        answer_edge_index = build_answer_graph(edge_index, quiz_answer_mask, quiz_ids, NUM_CONCEPTS)
        return wrapper(knowledge_state, answer_edge_index, quiz_ids)
    if isinstance(wrapper, QuizRankingWrapperGNN):
        answer_edge_index = build_answer_graph(edge_index, quiz_answer_mask, quiz_ids, NUM_CONCEPTS)
        return wrapper(mis, sphere, edge_index, edge_type, answer_edge_index, quiz_ids)
    return wrapper(mis, sphere, edge_index, edge_type, quiz_ids)
#end call_wrapper


load_pickle = load_data_pickle


def bpr_ranking_loss(answer_scores, answer_idx, valid):
    """Bayesian Personalized Ranking loss: push every other answer's score
    below the score of the answer the student picked.

    answer_scores: (T, B, Q, A+1)
    answer_idx:    (T, B, Q) long -- index of the student's picked answer,
                   including the "I don't know" slot (A)
    valid:         (T, B) bool -- True where a quiz occurred at that step
    """
    num_slots = answer_scores.shape[-1]
    pos_score = torch.gather(answer_scores, -1, answer_idx.unsqueeze(-1))  # (T, B, Q, 1)
    is_pos = F.one_hot(answer_idx, num_classes = num_slots).bool()          # (T, B, Q, A+1)

    diff = pos_score - answer_scores            # (T, B, Q, A+1)
    loss_per_pair = F.softplus(-diff)            # -log(sigmoid(diff))

    neg_mask = (~is_pos) & valid.unsqueeze(-1).unsqueeze(-1)
    return (loss_per_pair * neg_mask).sum() / (neg_mask.sum() + 1e-8)
#end bpr_ranking_loss


def ranking_accuracy(answer_scores, answer_idx, valid):
    """Fraction of valid (t, b, question) triples where the top-scoring
    answer is the one the student picked."""
    pred_idx = answer_scores.argmax(dim = -1)
    hit = (pred_idx == answer_idx) & valid.unsqueeze(-1)
    return hit.sum().float() / (valid.unsqueeze(-1).expand_as(hit).sum().float() + 1e-8)
#end ranking_accuracy


def base_loss_func(preds, calc_labels):
    """Masked BCE against calc_labels (-1 = unknown, 0.5 = seen, both
    skipped), matching xktsim_train.loss_func with its default unweighted
    setting -- the loss the base model was pretrained with."""
    mask = ((calc_labels != -1) & (calc_labels != 0.5)).float()
    targets = calc_labels.clamp(min = 0.0)
    bce = F.binary_cross_entropy_with_logits(preds, targets, reduction = 'none')
    return (bce * mask).sum() / (mask.sum() + 1e-8)
#end base_loss_func


def concept_metrics(concept_logits, labels):
    """(acc, P, R, F1) of concept_logits > 0 against the ground-truth labels
    at every timestep -- overall ("full") and per sphere/mis -- matching
    gkt.evaluate_in_batches' reporting (and so dkt_plus.py's/saint_plus.py's)."""
    pred = concept_logits > 0
    gold = labels > 0
    return {
        "full": metrics(confusion(pred, gold).cpu()),
        "sphere": metrics(confusion(pred[..., NUM_MIS:], gold[..., NUM_MIS:]).cpu()),
        "mis": metrics(confusion(pred[..., :NUM_MIS], gold[..., :NUM_MIS]).cpu()),
    }
#end concept_metrics


def train_one_epoch(wrapper, loader, optimizer, edge_index, edge_type, quiz_answer_mask, use_base_loss = False):
    """Each batch is (mis, sphere, quiz_ids, answer_idx), plus calc_labels
    if use_base_loss or the knowledge state for 'gnn-gt' (never both)."""
    total_loss = 0.0
    for batch in loader:
        mis, sphere, quiz_ids, answer_idx, *rest = batch
        knowledge_state = calc_labels = None
        if rest and use_base_loss:
            calc_labels = rest[0].transpose(0, 1)
        elif rest:
            knowledge_state = rest[0].transpose(0, 1)
        #end if/elif
        mis = mis.transpose(0, 1)
        sphere = sphere.transpose(0, 1)
        quiz_ids = quiz_ids.transpose(0, 1)
        answer_idx = answer_idx.transpose(0, 1)

        concept_logits, answer_scores, valid = call_wrapper(
            wrapper, mis, sphere, edge_index, edge_type, quiz_ids, quiz_answer_mask, knowledge_state
        )
        loss = bpr_ranking_loss(answer_scores, answer_idx, valid)
        if use_base_loss:
            loss = loss + base_loss_func(concept_logits, calc_labels)
        #end if

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    #end for
    return total_loss / len(loader)
#end train_one_epoch


def main(model_type = "xKTGNN", head = "scorer", lr = LR, epochs = EPOCHS,
         unfreeze_base = False, base_lr = None, use_base_loss = False, patience = PATIENCE, no_profile = False,
         l2 = 0.0, dropout = 0.0, model_kwargs = None, batch_size = BATCH_SIZE,
         scratch = False, log_tau = LOG_TAU, model_path = None, base_model_path = None):
    if head == "gnn-gt" and (unfreeze_base or use_base_loss or scratch):
        # 'gnn-gt' has no base model at all.
        raise ValueError("--unfreeze-base/--base-loss/--scratch have no effect with head 'gnn-gt'.")
    #end if
    if head == "scorer" and (unfreeze_base or scratch) and not use_base_loss:
        # 'scorer' is a hard threshold with no gradient to the base model, so
        # only the base loss can train it.
        raise ValueError("--unfreeze-base/--scratch with head 'scorer' requires --base-loss.")
    #end if
    # The base loss only trains the base model's parameters, and a randomly
    # initialised (--scratch) base model is useless frozen, so both imply
    # unfreezing them.
    unfreeze_base = unfreeze_base or use_base_loss or scratch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mis_data = load_pickle("mis" + FT_EXTENSION + ".pkl")
    sphere_data = load_pickle("sphere" + FT_EXTENSION + ".pkl")
    quiz_ids = load_pickle("quiz_ids" + FT_EXTENSION + ".pkl")
    quiz_answer_mask = load_pickle("quiz_answer_mask.pkl").bool()
    quiz_answers = load_pickle("quiz_answers" + FT_EXTENSION + ".pkl")
    if no_profile:
        # Remove the student profile (rol, cre_om) features from the base
        # model's input, as xktsim_train.py --no-profile does for the base
        # model this loads.
        model_kwargs = {**(model_kwargs or {}), "no_profile": True}
    #end if

    # Put time as the first index, batch (student) as the second.
    mis_data = mis_data.transpose(0, 1)
    sphere_data = sphere_data.transpose(0, 1)
    quiz_ids = quiz_ids.transpose(0, 1)

    # Per-(t, b, question) index of the answer the student picked (A = "I
    # don't know"), -1 at non-quiz steps. clamp(min=0) is safe here only
    # because `valid` (derived from quiz_ids != -1 inside the wrapper/loss)
    # excludes every non-quiz step from the loss and accuracy.
    answer_idx = quiz_answers.transpose(0, 1).clamp(min = 0)  # (T, B, QUESTIONS_PER_QUIZ)

    calc_labels = None
    if use_base_loss:
        calc_labels = load_pickle("calc_labels" + FT_EXTENSION + ".pkl").float().transpose(0, 1).to(device)
    #end if

    # Ground-truth knowledge state, for the per-concept test metrics.
    labels = load_pickle("labels" + FT_EXTENSION + ".pkl").float().transpose(0, 1).to(device)

    # The ground-truth GNN head needs no frozen base model -- it consumes the
    # true knowledge-state labels directly instead of a base model's predictions.
    if head == "gnn-gt":
        base_model = None
        knowledge_state = labels
    else:
        base_model = build_base_model(model_type, dropout, model_kwargs)
        if not scratch:
            base_model_path = base_model_path or (MODEL_PATH_NO_PROFILE if no_profile else MODEL_PATH)
            base_model.load_state_dict(torch.load(base_model_path, map_location = device))
        #end if
        knowledge_state = None
    #end if/else

    wrapper = build_wrapper(base_model, quiz_answer_mask, head, freeze_base = not unfreeze_base, log_tau = log_tau)
    wrapper.to(device)

    edge_index, edge_type = build_graph([REQUIRED, REQUIRED.t(), DERIVED, DERIVED.t()])
    edge_index = edge_index.to(device)
    edge_type = edge_type.to(device)
    quiz_answer_mask = quiz_answer_mask.to(device)

    mis_data = mis_data.to(device)
    sphere_data = sphere_data.to(device)
    quiz_ids = quiz_ids.to(device)
    answer_idx = answer_idx.to(device)
    if knowledge_state is not None:
        knowledge_state = knowledge_state.to(device)
    #end if

    # generate_xktsim already shuffles students, so contiguous splits are
    # random (same split fractions as gkt.py).
    length = mis_data.shape[1]
    train_length = int(TRAIN_FRAC * length)
    valid_end = train_length + int(VALID_FRAC * length)
    splits = (slice(0, train_length), slice(train_length, valid_end), slice(valid_end, length))
    print(f"{train_length} train / {valid_end - train_length} valid / {length - valid_end} test students", flush = True)

    def split(t):
        """(train, valid, test) slices of a (T, B, ...) tensor along the
        student axis; (None, None, None) for None."""
        if t is None:
            return None, None, None
        #end if
        return tuple(t[:, s] for s in splits)
    #end split

    train_mis, valid_mis, test_mis = split(mis_data)
    train_sphere, valid_sphere, test_sphere = split(sphere_data)
    train_quiz_ids, valid_quiz_ids, test_quiz_ids = split(quiz_ids)
    train_answer, valid_answer, test_answer = split(answer_idx)
    train_calc, valid_calc, test_calc = split(calc_labels)
    train_knowledge, valid_knowledge, test_knowledge = split(knowledge_state)
    test_labels = split(labels)[2]

    tensors = [
        train_mis.transpose(0, 1),
        train_sphere.transpose(0, 1),
        train_quiz_ids.transpose(0, 1),
        train_answer.transpose(0, 1),
    ]
    if train_knowledge is not None:
        tensors.append(train_knowledge.transpose(0, 1))
    #end if
    if train_calc is not None:
        tensors.append(train_calc.transpose(0, 1))
    #end if
    dataset = TensorDataset(*tensors)
    loader = DataLoader(dataset, batch_size = batch_size, shuffle = True, num_workers = 0)

    def evaluate(mis, sphere, quiz_ids_split, answer, knowledge, calc = None, report = True, labels_split = None):
        """Returns (loss, accuracy); with use_base_loss, loss is the answer
        loss plus the base loss and, if report, the base loss alone is printed.
        If labels_split is given, also returns concept_metrics against it."""
        wrapper.eval()
        with torch.no_grad():
            concept_logits, scores, mask = call_wrapper(
                wrapper, mis, sphere, edge_index, edge_type, quiz_ids_split, quiz_answer_mask, knowledge,
            )
            results = None
            if labels_split is not None:
                results = concept_metrics(concept_logits, labels_split)
            #end if
        #end with
        loss = bpr_ranking_loss(scores, answer, mask)
        if use_base_loss:
            base = base_loss_func(concept_logits, calc)
            if report:
                print(f"  (answer loss {loss.item():.4f}, base loss {base.item():.4f})", flush = True)
            #end if
            loss = loss + base
        #end if
        acc = ranking_accuracy(scores, answer, mask)
        if labels_split is not None:
            return loss, acc, results
        #end if
        return loss, acc
    #end evaluate

    init_loss, init_acc = evaluate(valid_mis, valid_sphere, valid_quiz_ids, valid_answer, valid_knowledge, valid_calc)
    print(f"Initial validation loss: {init_loss.item():.4f}, accuracy: {init_acc.item():.4f}", flush = True)

    if head == "scorer" and not unfreeze_base:
        # QuizAnswerScorer ('scorer' head) is a fixed formula with no
        # learnable parameters -- without --base-loss there's nothing to
        # train, so just report its training/validation metrics directly.
        train_loss, train_acc = evaluate(train_mis, train_sphere, train_quiz_ids, train_answer, train_knowledge, train_calc)
        print(f"Training loss: {train_loss.item():.4f}, accuracy: {train_acc.item():.4f}", flush = True)
    else:
        # QuizAnswerScorer has no parameters, so 'scorer' (only trained under
        # --base-loss) gets no scorer group.
        scorer_params = list(wrapper.scorer.parameters())
        param_groups = [{"params": scorer_params, "lr": lr}] if scorer_params else []
        if unfreeze_base:
            param_groups.append({"params": wrapper.base_model.parameters(),
                                 "lr": base_lr if base_lr is not None else lr})
        #end if
        # No weight decay by default: it would pull idk_bias (initialised at
        # IDK_BIAS_INIT) toward 0. Same as gkt.py's --l2.
        optimizer = optim.AdamW(param_groups, weight_decay = l2)

        # Early stopping on validation loss, checked every epoch (printed
        # every 10th): training stops once `patience` consecutive epochs pass
        # without a new best, and the best epoch's weights -- scorer and,
        # under --unfreeze-base, base model -- are restored before testing
        # and saving. Same scheme as gkt.train.
        best_valid_loss = init_loss.item()
        best_state = copy.deepcopy(wrapper.state_dict())
        epochs_without_improvement = 0

        for epoch in range(epochs):
            wrapper.train()
            train_loss = train_one_epoch(wrapper, loader, optimizer, edge_index, edge_type, quiz_answer_mask, use_base_loss)

            report = (epoch + 1) % 10 == 0
            v_loss, v_acc = evaluate(valid_mis, valid_sphere, valid_quiz_ids, valid_answer, valid_knowledge, valid_calc, report)
            v_loss = v_loss.item()
            if report:
                print(
                    f"Epoch {epoch + 1}: train loss {train_loss:.4f}, "
                    f"valid loss {v_loss:.4f}, valid acc {v_acc.item():.4f}",
                    flush = True,
                )
            #end if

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
    #end if/else

    test_loss, test_acc, results = evaluate(
        test_mis, test_sphere, test_quiz_ids, test_answer, test_knowledge, test_calc, labels_split = test_labels)
    print(f"Test loss: {test_loss.item():.4f}, accuracy: {test_acc.item():.4f}", flush = True)
    # 'gnn-gt' is fed these same labels, so its concept metrics are trivially perfect.
    if head != "gnn-gt":
        for k, (acc, p, r, f1) in results.items():
            print(f"Test {k} acc: {acc:.4f}, P: {p:.4f}, R: {r:.4f}, F1: {f1:.4f}")
        #end for
        print("", flush = True)
    #end if

    if model_path:
        answer_model_path = model_path
    elif head == "scorer":
        answer_model_path = ANSWER_MODEL_PATH
    elif head == "gnn":
        answer_model_path = ANSWER_MODEL_PATH_GNN
    elif head == "product":
        answer_model_path = ANSWER_MODEL_PATH_PRODUCT
    elif head == "softmin":
        answer_model_path = ANSWER_MODEL_PATH_SOFTMIN
    else:
        answer_model_path = ANSWER_MODEL_PATH_GNN_GT
    #end if/elif/else
    if not model_path:
        if no_profile:
            answer_model_path = answer_model_path.replace(".pt", "_no_profile.pt")
        #end if
        if scratch:
            # Kept apart from the runs fine-tuned from the pretrained base model.
            answer_model_path = answer_model_path.replace(".pt", "_scratch.pt")
        #end if
    #end if
    os.makedirs(os.path.dirname(answer_model_path), exist_ok = True)
    torch.save(wrapper.scorer.state_dict(), answer_model_path)
    if unfreeze_base:
        # The fine-tuned base model is saved alongside, leaving MODEL_PATH's
        # pretrained weights untouched.
        # splitext, not replace(".pt", ...), so a --model-path without a
        # .pt extension can't make this overwrite the head checkpoint.
        root, ext = os.path.splitext(answer_model_path)
        torch.save(wrapper.base_model.state_dict(), f"{root}_base{ext}")
    #end if
#end main

MODEL_TYPES = ["GRU", "RGCNOnly", "xKTGNN", "RGCNLSTM", "xKTGNNOut", "Transformer", "TransformerHMM"]

def parse_args():
    parser = argparse.ArgumentParser(
        description = "Train a QuizRankingWrapper's answer-scoring head on top of a frozen, pretrained model."
    )
    parser.add_argument(
        "--model-type", choices = MODEL_TYPES, default = "xKTGNN",
        help = "Architecture of the pretrained model saved at MODEL_PATH (must match how it was trained in xktsim_train.py). Default: %(default)s",
    )
    parser.add_argument(
        "--head", choices = HEADS, default = "scorer",
        help = "Answer-scoring head to train: 'scorer' (closed-form QuizAnswerScorer), "
               "'gnn' (learned GCNScorer fed by a frozen pretrained model's predicted "
               "knowledge state), or 'gnn-gt' (the same GCNScorer fed the true "
               "knowledge-state labels directly, skipping the pretrained model entirely -- "
               "--model-type is ignored in this case), or 'product' (soft "
               "product-of-probabilities version of 'scorer' with a learned "
               "\"I don't know\" bias), or 'softmin' (soft minimum of each "
               "answer's concept logits times its concept count, temperature fixed by --tau). "
               "Default: %(default)s",
    )
    parser.add_argument("--tau", type = float, default = LOG_TAU, help = TAU_HELP)
    parser.add_argument("--lr", type = float, default = LR, help = "AdamW learning rate for the head. Default: %(default)s")
    parser.add_argument(
        "--l2", type = float, default = 0.0,
        help = "AdamW weight decay, for the head and (with --unfreeze-base/--base-loss) the base model. "
               "Default: %(default)s",
    )
    parser.add_argument("--epochs", type = int, default = EPOCHS, help = "Training epochs for the head. Default: %(default)s")
    parser.add_argument("--batch-size", type = int, default = BATCH_SIZE, help = "Training batch size (students). Default: %(default)s")
    parser.add_argument(
        "--patience", type = int, default = PATIENCE,
        help = "Early stopping: stop once this many consecutive epochs pass without a new best "
               "validation loss; the best epoch's weights are tested and saved. Default: %(default)s",
    )
    parser.add_argument(
        "--unfreeze-base", action = "store_true",
        help = "Train the pretrained base model together with the head ('gnn', 'product', 'softmin'; "
               "'scorer' only with --base-loss). The fine-tuned base model is saved next to the head as *_base.pt.",
    )
    parser.add_argument(
        "--base-lr", type = float, default = None,
        help = "AdamW learning rate for the base model with --unfreeze-base/--base-loss. Default: same as --lr",
    )
    parser.add_argument(
        "--base-loss", action = "store_true",
        help = "Also train the base model on xktsim_train's masked BCE against calc_labels, "
               "added to the answer loss (and early-stopped on with it). Implies --unfreeze-base. "
               "Works with every --model-type and every head but 'gnn-gt' (which has no base model); "
               "with 'scorer', whose hard threshold passes no gradient, it is the only training signal.",
    )
    parser.add_argument(
        "--no-profile", action = "store_true",
        help = "Remove the student profile (rol, cre_om) from the input. Loads the base model from "
               "MODEL_PATH_NO_PROFILE (pretrain it with xktsim_train.py --no-profile) and saves with a "
               "_no_profile suffix.",
    )
    parser.add_argument(
        "--scratch", action = "store_true",
        help = "Train the base model from a random initialisation instead of loading xktsim_train.py's "
               "pretrained checkpoint. Implies --unfreeze-base (with 'scorer' it also needs --base-loss); "
               "not valid with 'gnn-gt'. Saves with a _scratch suffix (head *_scratch.pt, base "
               "*_scratch_base.pt).",
    )
    parser.add_argument(
        "--dropout", type = float, default = 0.0,
        help = "Base model dropout (only matters with --unfreeze-base/--base-loss/--scratch). Default: %(default)s",
    )
    parser.add_argument(
        "--base-model-path", default = None,
        help = "Path to the pretrained base model's state_dict, loaded from unless --scratch is set "
               "(or the head is 'gnn-gt'). Never written to by this script. "
               f"Default: {MODEL_PATH} ({MODEL_PATH_NO_PROFILE} under --no-profile).",
    )
    parser.add_argument(
        "--model-path", default = None,
        help = "Path the trained answer head's state_dict is saved to; under --unfreeze-base/--base-loss/"
               "--scratch the trained base model is saved alongside it with a _base suffix. "
               f"Default: per --head ({ANSWER_MODEL_PATH} for 'scorer', {ANSWER_MODEL_PATH_GNN} for 'gnn', "
               f"{ANSWER_MODEL_PATH_PRODUCT} for 'product', {ANSWER_MODEL_PATH_SOFTMIN} for 'softmin', "
               f"{ANSWER_MODEL_PATH_GNN_GT} for 'gnn-gt'), with a _no_profile suffix under --no-profile "
               "and a _scratch suffix under --scratch.",
    )
    add_xktgnn_args(parser)
    add_cs1c_arg(parser)
    return parser.parse_args()
#end parse_args

if __name__ == "__main__":
    args = parse_args()
    main(model_type = args.model_type, head = args.head, lr = args.lr, epochs = args.epochs,
         unfreeze_base = args.unfreeze_base, base_lr = args.base_lr, use_base_loss = args.base_loss,
         patience = args.patience, no_profile = args.no_profile, l2 = args.l2,
         dropout = args.dropout, model_kwargs = xktgnn_kwargs(args), batch_size = args.batch_size,
         scratch = args.scratch, log_tau = args.tau,
         model_path = args.model_path, base_model_path = args.base_model_path)
#end if
