import torch
import torch.nn.functional as F
from torch import optim
import argparse
import pickle
import json
import copy
import os
import optuna
from .xktsim_model import GRUModel, RGCNOnlyModel, xKTGNNModel, RGCNLSTMModel, xKTGNNOutModel, \
    GRUHMMModel, TransformerModel, TransformerHMMModel, add_xktgnn_args, xktgnn_kwargs
from torch.utils.data import TensorDataset, DataLoader
from .concept_space import REQUIRED, DERIVED, NUM_MIS, NUM_SPHERE, add_cs1c_arg, load_data_pickle
from .concept_space import model_path as default_model_path

print(f"TRAINING WITH CUDA: {torch.cuda.is_available()}", flush = True)

NUM_RELATIONS = 4
NUM_BASES = 4

BATCH_SIZE = 5
DROPOUT = 0.2
EPOCHS = 200
LR = 0.01
L2 = 0.0

# Train/valid/test split fractions, matching gkt.py and xktsim_answer_train.py
# (so the answer-training test students are never seen by this base model).
TRAIN_FRAC = 0.7
VALID_FRAC = 0.2

# Early stopping: epochs without a new best validation loss before training
# stops, matching gkt.py and xktsim_answer_train.py.
PATIENCE = 10

MODEL_PATH = default_model_path("xktsim.pt")
# Base model pretrained with --no-profile, loaded by xktsim_answer_train.py --no-profile.
MODEL_PATH_NO_PROFILE = default_model_path("xktsim_no_profile.pt")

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

def model_forward(model, mis, sphere, edge_index, edge_type):
    if isinstance(model, (GRUModel, GRUHMMModel,
                          TransformerModel, TransformerHMMModel)):
        return model(mis, sphere)
    return model(mis, sphere, edge_index, edge_type)
#end model_forward

FT_EXTENSION = "_post"

def print_tensor(tensor):
    print("[")
    for row in tensor:
        print("\t" + str([round(t.item() * 100) / 100 for t in row]) + ",")
    print("]")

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

def loss_func(preds, calc_labels, mis_input, sphere_input, pos_weight, source_weight):
    # calc_labels: -1 = unknown, 0 = negative, 1 = positive
    # mask = ((calc_labels != -1).long() & (calc_labels != 0.5).long() & (source_weight != 0.05).long()).float()
    mask = ((calc_labels != -1).long() & (calc_labels != 0.5).long()).float()
    seen_mask = (calc_labels == 0.5).float()
    targets = torch.clamp(calc_labels, min=0.0)

    # Per-element weight: positive targets get pos_weight, negatives get 1.0
    weight = torch.where(targets == 1.0, pos_weight, torch.ones_like(targets) - pos_weight) # * source_weight

    # Focal loss (gamma=2): down-weights easy examples (e.g. early no-exposure negatives)
    bce = F.binary_cross_entropy_with_logits(preds, targets, reduction='none')
    # p_t = torch.exp(-bce)
    # loss_map = ((targets - p_t) ** 2) * bce * weight
    loss_map = bce * weight

    # Reconstruction target: exposure and feedback only (exclude displayed at index 6)
    # seen_loss = targets * F.logsigmoid(preds) * seen_mask
    loss = (loss_map * mask).sum() / ((mask * weight).sum() + 1e-8) 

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

        preds = model_forward(model, mis, sphere, edge_index, edge_type)

        loss = loss_func(preds, calc_labels, mis, sphere, pos_weight, source_weight)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()

        total_loss += loss.item()
    #end for

    return total_loss / len(loader)
#end train_one_epoch

def train(model, mis_data, sphere_data, labels, calc_labels, calc_weights, edge_index, edge_type, config, trial_num, weighted = False):
    optimizer = optim.Adam(model.parameters(), weight_decay = config["l2"], lr = config["lr"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    # generate_xktsim already shuffles students, so contiguous splits are random.
    length = mis_data.shape[1]
    train_length = int(TRAIN_FRAC * length)
    valid_end = train_length + int(VALID_FRAC * length)
    print(f"{train_length} train / {valid_end - train_length} valid / {length - valid_end} test students", flush = True)

    train_data_mis = mis_data[:, :train_length]
    valid_data_mis = mis_data[:, train_length:valid_end]
    test_data_mis = mis_data[:, valid_end:]

    train_data_sphere = sphere_data[:, :train_length]
    valid_data_sphere = sphere_data[:, train_length:valid_end]
    test_data_sphere = sphere_data[:, valid_end:]

    train_labels = labels[:, :train_length]
    valid_labels = labels[:, train_length:valid_end]
    test_labels = labels[:, valid_end:]

    train_calc = calc_labels[:, :train_length]
    valid_calc = calc_labels[:, train_length:valid_end]
    test_calc = calc_labels[:, valid_end:]

    train_weights = torch.ones_like(train_calc) if not weighted else calc_weights[:, :train_length]
    valid_weights = torch.ones_like(valid_calc) if not weighted else calc_weights[:, train_length:valid_end]
    test_weights = torch.ones_like(test_calc) if not weighted else calc_weights[:, valid_end:]

    # Compute pos_weight: ratio of known-negative to known-positive labels
    if not weighted:
        pos_weight = 0.5
    else:
        known_mask = (train_calc != -1)
        n_pos = ((train_calc == 1) & known_mask).sum().float()
        n_neg = 4 * ((train_calc == 0) & known_mask).sum().float()
        pos_weight = (n_neg / (n_pos + n_neg))
    #end if/else

    ##########################
    # Initial Evaluation
    ##########################
    model.eval()
    with torch.no_grad():
        preds = model_forward(model, valid_data_mis, valid_data_sphere, edge_index, edge_type)
    #end with

    valid_loss = loss_func(preds, valid_calc, valid_data_mis, valid_data_sphere, pos_weight, valid_weights)
    scheduler.step(valid_loss)

    print(f"Initial values - Trial {trial_num}")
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

    # Early stopping on validation loss, checked every epoch (printed every
    # 10th): training stops once `patience` consecutive epochs pass without a
    # new best, and the best epoch's weights are restored before testing and
    # returned. Same scheme as gkt.train.
    patience = config.get("patience", PATIENCE)
    best_valid_loss = valid_loss.item()
    best_f1 = f1
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(config["epochs"]):
        model.train()
        train_loss = train_one_epoch(model, loader, optimizer, pos_weight, edge_index, edge_type)

        model.eval()
        with torch.no_grad():
            preds = model_forward(model, valid_data_mis, valid_data_sphere, edge_index, edge_type)
        #end with

        valid_loss = loss_func(preds, valid_calc, valid_data_mis, valid_data_sphere, pos_weight, valid_weights)
        scheduler.step(valid_loss)

        report = (epoch + 1) % 10 == 0
        debug = report and epoch == config["epochs"] - 1
        preds = preds > 0
        acc, p, r, f1 = evaluation(preds, valid_labels, debug = debug)

        if report:
            print()
            print(f"Finished Epoch {epoch + 1} - Trial {trial_num}")
            print(f"Training loss (avg): {train_loss}")
            acc_sphere, p_sphere, r_sphere, f1_sphere = evaluation(preds[:, :, NUM_MIS:], valid_labels[:, :, NUM_MIS:], debug = debug)
            acc_mis, p_mis, r_mis, f1_mis= evaluation(preds[:, :, :NUM_MIS], valid_labels[:, :, :NUM_MIS], debug = debug)

            print(f"Validation full acc: {acc:.2f}, P: {p:.2f}, R: {r:.2f}, F1: {f1:.2f}")
            print(f"Validation sphere acc: {acc_sphere:.2f}, P: {p_sphere:.2f}, R: {r_sphere:.2f}, F1: {f1_sphere:.2f}")
            print(f"Validation mis acc: {acc_mis:.2f}, P: {p_mis:.2f}, R: {r_mis:.2f}, F1: {f1_mis:.2f}")
            print(f"Validation loss: {valid_loss}")
            print("", flush = True)
        #end if

        if valid_loss.item() < best_valid_loss:
            best_valid_loss = valid_loss.item()
            best_f1 = f1
            best_state = copy.deepcopy(model.state_dict())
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

    model.load_state_dict(best_state)

    ##########################
    # Test (best epoch's model, the one returned)
    ##########################
    model.eval()
    with torch.no_grad():
        preds = model_forward(model, test_data_mis, test_data_sphere, edge_index, edge_type)
    #end with

    test_loss = loss_func(preds, test_calc, test_data_mis, test_data_sphere, pos_weight, test_weights)

    print(f"Test results - Trial {trial_num}")
    preds = preds > 0
    test_results = {
        "full": evaluation(preds, test_labels),
        "sphere": evaluation(preds[:, :, NUM_MIS:], test_labels[:, :, NUM_MIS:]),
        "mis": evaluation(preds[:, :, :NUM_MIS], test_labels[:, :, :NUM_MIS]),
    }
    for k, (t_acc, t_p, t_r, t_f1) in test_results.items():
        print(f"Test {k} acc: {t_acc:.4f}, P: {t_p:.4f}, R: {t_r:.4f}, F1: {t_f1:.4f}")
    #end for
    print(f"Test loss: {test_loss}")
    print("", flush = True)

    # Return the best epoch's weights, validation loss and validation F1.
    return best_state, best_valid_loss, best_f1
#end train

def trial_train(trial, mis_data, sphere_data, labels, calc_labels, calc_weights, model_type="GRU",
                dropout=DROPOUT, model_kwargs=None, batch_size=BATCH_SIZE, epochs=EPOCHS, lr=LR, l2=L2):
    # model = GRUModel(trial.suggest_float('dropout', 0.0, 0.3))
    # model_kwargs: xKTGNNModel's options (xktsim_model.xktgnn_kwargs), ignored by the other model types.
    if model_type == "GRU":
        model = GRUModel(dropout)
    elif model_type == "RGCNOnly":
        model = RGCNOnlyModel(NUM_RELATIONS, NUM_BASES, dropout)
    elif model_type == "xKTGNN":
        model = xKTGNNModel(NUM_RELATIONS, NUM_BASES, dropout, **(model_kwargs or {}))
    elif model_type == "RGCNLSTM":
        model = RGCNLSTMModel(NUM_RELATIONS, NUM_BASES, dropout)
    elif model_type == "xKTGNNOut":
        model = xKTGNNOutModel(NUM_RELATIONS, NUM_BASES, dropout)
    elif model_type == "Transformer":
        model = TransformerModel(dropout)
    elif model_type == "TransformerHMM":
        model = TransformerHMMModel(dropout)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    #end if/else

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    model.to(device)

    edge_index, edge_type = build_graph([REQUIRED, REQUIRED.t(), DERIVED, DERIVED.t()])
    edge_index = edge_index.to(device)
    edge_type = edge_type.to(device)

    # config = {"epochs": 200, "lr": trial.suggest_float("lr", 0.001, 0.01), "l2": trial.suggest_float("l2", 0.0, 0.05), "batch_size": BATCH_SIZE}
    config = {"epochs": epochs, "lr": lr, "l2": l2, "batch_size": batch_size}

    state_dict, _, f1 = train(model, mis_data, sphere_data, labels, calc_labels, calc_weights, edge_index, edge_type, config, trial.number, weighted = False)
    return state_dict, f1
#end trial_train

def train_all(n, mis_data, sphere_data, labels, calc_labels, calc_weights, model_type="GRU", model_path=MODEL_PATH,
              dropout=DROPOUT, model_kwargs=None, batch_size=BATCH_SIZE, epochs=EPOCHS, lr=LR, l2=L2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mis_data = mis_data.to(device)
    sphere_data = sphere_data.to(device)
    labels = labels.to(device)
    calc_labels = calc_labels.to(device)
    calc_weights = calc_weights.to(device)

    state_dicts = {}

    def objective(trial):
        state_dict, f1 = trial_train(trial, mis_data, sphere_data, labels, calc_labels, calc_weights, model_type,
                                     dropout, model_kwargs, batch_size, epochs, lr, l2)
        state_dicts[trial.number] = state_dict
        return f1
    #end objective

    study = optuna.create_study(direction = "maximize")
    study.optimize(objective, n_trials = n, n_jobs = 1)

    print(study.best_params)
    print(study.best_value)

    os.makedirs(os.path.dirname(model_path), exist_ok = True)
    torch.save(state_dicts[study.best_trial.number], model_path)
#end train_all

load_pickle = load_data_pickle

def main(no_profile = False, dropout = DROPOUT, model_kwargs = None, batch_size = BATCH_SIZE,
         epochs = EPOCHS, lr = LR, l2 = L2, model_path = None):
    # Load data
    mis_data = load_pickle("mis" + FT_EXTENSION + ".pkl")
    sphere_data = load_pickle("sphere" + FT_EXTENSION + ".pkl")
    if no_profile:
        # Remove the student profile (rol, cre_om) features from the model's
        # input: xKTGNNModel's GRUs never see the first STUDENT_PROFILE_SIZE (4)
        # features, and this also leaves them off its MLP heads' input.
        model_kwargs = {**(model_kwargs or {}), "no_profile": True}
    #end if
    labels = load_pickle("labels" + FT_EXTENSION + ".pkl")
    calc_labels = load_pickle("calc_labels" + FT_EXTENSION + ".pkl")
    calc_weights = load_pickle("calc_weights" + FT_EXTENSION + ".pkl")

    # Put time as the first index, batch on the second
    mis_data = mis_data.transpose(0, 1)
    sphere_data = sphere_data.transpose(0, 1)
    labels = labels.transpose(0, 1)
    calc_labels = calc_labels.transpose(0, 1)
    calc_weights = calc_weights.transpose(0, 1)

    train_all(1, mis_data, sphere_data, labels, calc_labels, calc_weights, model_type = "xKTGNN",
              model_path = model_path or (MODEL_PATH_NO_PROFILE if no_profile else MODEL_PATH),
              dropout = dropout, model_kwargs = model_kwargs, batch_size = batch_size,
              epochs = epochs, lr = lr, l2 = l2)
#end main

def parse_args():
    parser = argparse.ArgumentParser(description = "Pretrain the xktsim base model with Optuna.")
    parser.add_argument(
        "--no-profile", action = "store_true",
        help = "Remove the student profile (rol, cre_om) from the input. Saves to MODEL_PATH_NO_PROFILE.",
    )
    parser.add_argument(
        "--model-path", default = None,
        help = f"Path to save the trained model's state_dict to. Default: {MODEL_PATH} "
               f"({MODEL_PATH_NO_PROFILE} under --no-profile).",
    )
    parser.add_argument("--dropout", type = float, default = DROPOUT, help = "Model dropout. Default: %(default)s")
    parser.add_argument("--batch-size", type = int, default = BATCH_SIZE, help = "Training batch size (students). Default: %(default)s")
    parser.add_argument("--lr", type = float, default = LR, help = "Adam learning rate. Default: %(default)s")
    parser.add_argument("--l2", type = float, default = L2, help = "Adam weight decay. Default: %(default)s")
    parser.add_argument(
        "--epochs", type = int, default = EPOCHS,
        help = "Maximum training epochs (early stopping may end sooner). Default: %(default)s",
    )
    add_xktgnn_args(parser)
    add_cs1c_arg(parser)
    return parser.parse_args()
#end parse_args

if __name__ == "__main__":
    args = parse_args()
    main(no_profile = args.no_profile, dropout = args.dropout, model_kwargs = xktgnn_kwargs(args),
         batch_size = args.batch_size, epochs = args.epochs, lr = args.lr, l2 = args.l2,
         model_path = args.model_path)
#end if
