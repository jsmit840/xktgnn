import torch
import torch.nn.functional as F
from torch import optim
import argparse
import pickle
import copy
import os
from .xktsim_model import xKTGNNOutModel, CRFWrapper, GRUModel
from torch.utils.data import TensorDataset, DataLoader
from .concept_space import (
    REQUIRED, DERIVED, NUM_MIS, NUM_SPHERE, NUM_CONCEPTS as NUM_OUTPUTS, add_cs1c_arg, load_data_pickle,
    model_path as default_model_path,
)

print(f"TRAINING WITH CUDA: {torch.cuda.is_available()}", flush = True)

NUM_RELATIONS = 4
NUM_BASES = 4

BATCH_SIZE = 5

FT_EXTENSION = "_post"

MODEL_PATH = default_model_path("xktsim.pt")

def build_graph(adj_matrices):
    """Convert adjacency matrices to PyG edge_index and edge_type tensors.

    Each matrix corresponds to one relation type (0 = REQUIRED, 1 = DERIVED).

    Returns:
        edge_index: (2, num_edges) LongTensor
        edge_type: (num_edges,) LongTensor
    """
    sources, targets, types = [], [], []
    for rel_idx, adj in enumerate(adj_matrices):
        for i, row in enumerate(adj):
            for j, val in enumerate(row):
                if val:
                    sources.append(i)
                    targets.append(j)
                    types.append(rel_idx)
    edge_index = torch.tensor([sources, targets], dtype=torch.long)
    edge_type = torch.tensor(types, dtype=torch.long)
    return edge_index, edge_type
#end build_graph

def evaluation(pred, gold, debug = False):
    TP = ((pred == 1) & (gold == 1)).sum()
    FP = ((pred == 1) & (gold == 0)).sum()
    FN = ((pred == 0) & (gold == 1)).sum()
    TN = ((pred == 0) & (gold == 0)).sum()

    if debug:
        TPa_mis = ((pred == 1) & (gold == 1)).sum(dim = 1)[:, :NUM_MIS].sum(dim = 1)
        FPa_mis = ((pred == 1) & (gold == 0)).sum(dim = 1)[:, :NUM_MIS].sum(dim = 1)
        FNa_mis = ((pred == 0) & (gold == 1)).sum(dim = 1)[:, :NUM_MIS].sum(dim = 1)
        TNa_mis = ((pred == 0) & (gold == 0)).sum(dim = 1)[:, :NUM_MIS].sum(dim = 1)

        TPa_sphere = ((pred == 1) & (gold == 1)).sum(dim = 1)[:, NUM_MIS:].sum(dim = 1)
        FPa_sphere = ((pred == 1) & (gold == 0)).sum(dim = 1)[:, NUM_MIS:].sum(dim = 1)
        FNa_sphere = ((pred == 0) & (gold == 1)).sum(dim = 1)[:, NUM_MIS:].sum(dim = 1)
        TNa_sphere = ((pred == 0) & (gold == 0)).sum(dim = 1)[:, NUM_MIS:].sum(dim = 1)

        print((TPa_mis + TNa_mis) / (TPa_mis + FPa_mis + FNa_mis + TNa_mis))
        print((TPa_sphere + TNa_sphere) / (TPa_sphere + FPa_sphere + FNa_sphere + TNa_sphere))

    acc = (TP + TN) / (TP + FP + FN + TN)
    p = TP / (TP + FP)
    r = TP / (TP + FN)
    f1 = 2 * p * r / (p + r)
    return acc, p, r, f1
#end evaluation

def loss_func(preds, calc_labels, mis_input, sphere_input, pos_weight, source_weight, beta=0.1):
    # calc_labels: -1 = unknown, 0 = negative, 1 = positive
    mask = ((calc_labels != -1).long() & (calc_labels != 0.5).long()).float()
    seen_mask = (calc_labels == 0.5).float()
    targets = torch.clamp(calc_labels, min=0.0)

    # Per-element weight: positive targets get pos_weight, negatives get 1.0
    weight = torch.where(targets == 1.0, pos_weight, torch.ones_like(targets) - pos_weight) * source_weight

    bce = F.binary_cross_entropy_with_logits(preds, targets, reduction='none')
    loss_map = bce * weight

    loss = (loss_map * mask).sum() / ((mask * weight).sum() + 1e-8)

    if beta > 0.0:
        # Penalise label flips: beta * mean |sigma(y_t) - sigma(y_{t-1})| over consecutive pairs
        # where the predicted label (threshold 0.5) actually changes sign.
        probs = torch.sigmoid(preds)
        above = probs >= 0.5
        inv_mask = 1 - mask
        crossed = (above[:-1] != above[1:]).float()
        flip_mask = inv_mask[:-1] * inv_mask[1:] * crossed
        flip_penalty = flip_mask.sum() / inv_mask.sum()
        loss = loss + beta * flip_penalty

    return loss
#end loss_func

def combine_timesteps(mis, sphere, calc_labels, source_weight, combine_prob=0.3, max_timestep=None, max_shift=0):
    """Randomly combine consecutive timesteps per example.

    When t is combined with t+1, the inputs are summed along the feature dimension,
    the label from t+1 becomes the target for the combined position, and the label
    from t is dropped. All examples are right-padded to the same resulting length.

    Args:
        mis: (seq, batch, NUM_MIS, features)
        sphere: (seq, batch, NUM_SPHERE, features)
        calc_labels: (seq, batch, NUM_OUTPUTS)
        source_weight: (seq, batch, NUM_OUTPUTS)
        combine_prob: per-timestep probability of combining with the next step
        max_timestep: if given, only timesteps with index < max_timestep are eligible
        max_shift: if > 0, randomly skip up to this many leading timesteps per example,
                   preventing the model from memorising absolute quiz-timestep positions

    Returns:
        (mis, sphere, calc_labels, source_weight) with shape (new_seq, batch, ...)
        Padded positions use zeros for inputs and -1 for calc_labels.
    """
    seq, batch = mis.shape[0], mis.shape[1]
    device = mis.device

    batch_results = []
    max_new_seq = 0

    for b in range(batch):
        shift = int(torch.randint(0, max_shift + 1, (1,)).item()) if max_shift > 0 else 0
        t = 0
        b_mis, b_sphere, b_labels, b_weights = [], [], [], []

        while t < seq:
            eligible = t < seq + shift - 1 and (max_timestep is None or t < max_timestep)
            if eligible and torch.rand(1).item() < combine_prob:
                b_mis.append(mis[t, b] + mis[t + 1, b])
                b_sphere.append(sphere[t, b] + sphere[t + 1, b])
                b_labels.append(calc_labels[t + 1, b])
                b_weights.append(source_weight[t + 1, b])
                t += 2
            else:
                b_mis.append(mis[t, b])
                b_sphere.append(sphere[t, b])
                b_labels.append(calc_labels[t, b])
                b_weights.append(source_weight[t, b])
                t += 1
        #end while

        batch_results.append((b_mis, b_sphere, b_labels, b_weights))
        max_new_seq = seq + shift
    #end for

    new_mis = torch.zeros(max_new_seq, batch, *mis.shape[2:], device=device, dtype=mis.dtype)
    new_sphere = torch.zeros(max_new_seq, batch, *sphere.shape[2:], device=device, dtype=sphere.dtype)
    new_labels = torch.full((max_new_seq, batch, calc_labels.shape[2]), -1.0, device=device, dtype=calc_labels.dtype)
    new_weights = torch.zeros(max_new_seq, batch, *source_weight.shape[2:], device=device, dtype=source_weight.dtype)

    for b, (b_mis, b_sphere, b_labels, b_weights) in enumerate(batch_results):
        n = len(b_mis)
        new_mis[:n, b] = torch.stack(b_mis)
        new_sphere[:n, b] = torch.stack(b_sphere)
        new_labels[:n, b] = torch.stack(b_labels)
        new_weights[:n, b] = torch.stack(b_weights)
    #end for

    return new_mis, new_sphere, new_labels, new_weights
#end combine_timesteps

def train_one_epoch(model, loader, optimizer, pos_weight, edge_index, edge_type):
    total_loss = 0
    for batch in loader:
        mis, sphere, calc_labels, source_weight = batch

        mis = mis.transpose(0, 1)
        sphere = sphere.transpose(0, 1)
        calc_labels = calc_labels.transpose(0, 1)
        source_weight = source_weight.transpose(0, 1)

        mis, sphere, calc_labels, source_weight = combine_timesteps(
            mis, sphere, calc_labels, source_weight, combine_prob=0.0, max_shift=4
        )

        preds = model(mis, sphere, edge_index, edge_type)

        loss = loss_func(preds, calc_labels, mis, sphere, pos_weight, source_weight)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.crf.parameters(), 1)
        optimizer.step()

        total_loss += loss.item()
    #end for

    return total_loss / len(loader)
#end train_one_epoch

def train(model, mis_data, sphere_data, labels, calc_labels, calc_weights, edge_index, edge_type, config, weighted = False):
    # Only the CRF's pairwise potentials are trainable -- the wrapped sequence
    # model is frozen by CRFWrapper.
    optimizer = optim.Adam(model.crf.parameters(), weight_decay = config["l2"], lr = config["lr"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    length = mis_data.shape[1]
    train_length = int(0.8 * length)

    train_data_mis = mis_data[:, :train_length]
    valid_data_mis = mis_data[:, train_length:]

    train_data_sphere = sphere_data[:, :train_length]
    valid_data_sphere = sphere_data[:, train_length:]

    train_labels = labels[:, :train_length]
    valid_labels = labels[:, train_length:]

    train_calc = calc_labels[:, :train_length]
    valid_calc = calc_labels[:, train_length:]

    train_weights = torch.ones_like(train_calc) if not weighted else calc_weights[:, :train_length]
    valid_weights = torch.ones_like(valid_calc) if not weighted else calc_weights[:, train_length:]

    # Compute pos_weight: ratio of known-negative to known-positive labels
    if not weighted:
        pos_weight = 1
    else:
        known_mask = (train_calc != -1)
        n_pos = ((train_calc == 1) & known_mask).sum().float()
        n_neg = ((train_calc == 0) & known_mask).sum().float()
        pos_weight = (n_neg / (n_pos + n_neg))
    #end if/else

    ##########################
    # Initial Evaluation
    ##########################
    model.eval()
    with torch.no_grad():
        preds = model(valid_data_mis, valid_data_sphere, edge_index, edge_type)
    #end with

    valid_loss = loss_func(preds, valid_calc, valid_data_mis, valid_data_sphere, pos_weight, valid_weights)
    scheduler.step(valid_loss)

    print(f"Initial values")
    preds = preds > 0
    acc, p, r, f1 = evaluation(preds, valid_labels)
    print(f"Validation acc: {acc:.2f}, P: {p:.2f}, R: {r:.2f}, F1: {f1:.2f}")
    print(f"Validation loss: {valid_loss}")
    print("", flush = True)
    model.train()

    ##########################
    # Training
    ##########################

    print(f"Unweighted" if not weighted else f"  pos_weight = {pos_weight:.2f}  (known pos={n_pos.long()}, neg={n_neg.long()})")

    tensors = [
        train_data_mis.transpose(0, 1),
        train_data_sphere.transpose(0, 1),
        train_calc.transpose(0, 1),
        train_weights.transpose(0, 1),
    ]

    sample_sizes = [t.shape[0] for t in tensors]
    assert len(set(sample_sizes)) == 1, f"Tensor sample size mismatch: {sample_sizes}"

    dataset = TensorDataset(*tensors)
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True, pin_memory=False, num_workers = 0)

    for epoch in range(config["epochs"]):
        model.train()
        train_loss = train_one_epoch(model, loader, optimizer, pos_weight, edge_index, edge_type)

        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                preds = model(valid_data_mis, valid_data_sphere, edge_index, edge_type)
            #end with

            valid_loss = loss_func(preds, valid_calc, valid_data_mis, valid_data_sphere, pos_weight, valid_weights)
            scheduler.step(valid_loss)

            preds = preds > 0
            acc, p, r, f1 = evaluation(preds, valid_labels, debug = epoch == config["epochs"] - 1)
            print()
            acc_sphere, p_sphere, r_sphere, f1_sphere = evaluation(preds[:, :, NUM_MIS:], valid_labels[:, :, NUM_MIS:], debug = epoch == config["epochs"] - 1)
            acc_mis, p_mis, r_mis, f1_mis = evaluation(preds[:, :, :NUM_MIS], valid_labels[:, :, :NUM_MIS], debug = epoch == config["epochs"] - 1)

            print(f"Finished Epoch {epoch + 1}")
            print(f"Training loss (avg): {train_loss}")
            print(f"Validation full acc: {acc:.2f}, P: {p:.2f}, R: {r:.2f}, F1: {f1:.2f}")
            print(f"Validation sphere acc: {acc_sphere:.2f}, P: {p_sphere:.2f}, R: {r_sphere:.2f}, F1: {f1_sphere:.2f}")
            print(f"Validation mis acc: {acc_mis:.2f}, P: {p_mis:.2f}, R: {r_mis:.2f}, F1: {f1_mis:.2f}")
            print(f"Validation loss: {valid_loss}")
            print("", flush = True)
        #end if
    #end for

    return copy.deepcopy(model.state_dict()), valid_loss, f1
#end train

load_pickle = load_data_pickle

def main():
    # Load data
    mis_data = load_pickle("mis" + FT_EXTENSION + ".pkl")
    sphere_data = load_pickle("sphere" + FT_EXTENSION + ".pkl")
    labels = load_pickle("labels" + FT_EXTENSION + ".pkl")
    calc_labels = load_pickle("calc_labels" + FT_EXTENSION + ".pkl")
    calc_weights = load_pickle("calc_weights" + FT_EXTENSION + ".pkl")

    # Put time as the first index, batch on the second
    mis_data = mis_data.transpose(0, 1)
    sphere_data = sphere_data.transpose(0, 1)
    labels = labels.transpose(0, 1)
    calc_labels = calc_labels.transpose(0, 1)
    calc_weights = calc_weights.transpose(0, 1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mis_data = mis_data.to(device)
    sphere_data = sphere_data.to(device)
    labels = labels.to(device)
    calc_labels = calc_labels.to(device)
    calc_weights = calc_weights.to(device)

    edge_index, edge_type = build_graph([REQUIRED, REQUIRED.t(), DERIVED, DERIVED.t()])
    edge_index = edge_index.to(device)
    edge_type = edge_type.to(device)

    # Load the pretrained sequence model and wrap it with the constraint CRF.
    # CRFWrapper freezes the sequence model -- only the CRF's pairwise
    # potentials are trained.
    model = CRFWrapper(GRUModel, NUM_OUTPUTS, NUM_RELATIONS)
    model.seq_model.load_state_dict(torch.load(MODEL_PATH, map_location = "cpu"))
    model.to(device)

    config = {"epochs": 100, "lr": 0.001, "l2": 0.00, "batch_size": BATCH_SIZE}

    train(model, mis_data, sphere_data, labels, calc_labels, calc_weights, edge_index, edge_type, config, weighted = True)
#end main

def parse_args():
    parser = argparse.ArgumentParser(description = "Train a CRFWrapper's pairwise potentials on top of a frozen, pretrained model.")
    add_cs1c_arg(parser)
    return parser.parse_args()
#end parse_args

if __name__ == "__main__":
    args = parse_args()
    main()
#end if
