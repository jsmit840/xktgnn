from .gkt import GKTModel, build_parser, prepare_data, train, evaluate_in_batches
from .optuna_parallel import add_optuna_args, run_study

# Optuna hyperparameter search over gkt.py's training: every trial trains
# --n-seeds differently seeded models (see optuna_parallel.run_study) and is
# scored by their mean best validation loss. Every gkt.py flag is accepted
# and fixed for the whole study; the hyperparameters in suggest() override
# theirs per trial. Nothing is saved but the study's results (see --output)
# -- retrain with the best parameters via gkt.py.

BATCH_SIZES = [8, 16, 32]
SIZES = [8, 16, 32]

# Per-worker-process cache: prepare_data's output depends only on the
# study-wide flags, never on a trial's hyperparameters.
_DATA = None


def suggest(trial, args):
    return {
        "lr": trial.suggest_float("lr", 1e-4, 5e-2, log=True),
        "l2": trial.suggest_float("l2", 1e-6, 1e-1, log=True),
        "batch_size": trial.suggest_categorical("batch_size", BATCH_SIZES),
        "embed_size": trial.suggest_categorical("embed_size", SIZES),
        "hidden_size": trial.suggest_categorical("hidden_size", SIZES),
        "mlp_hidden_size": trial.suggest_categorical("mlp_hidden_size", SIZES),
        "dropout": trial.suggest_float("dropout", 0.0, 0.6),
    }
#end suggest


def run_one(args, params, device):
    """One training run in a worker process (seeded by the caller); returns
    its best validation loss."""
    global _DATA
    if _DATA is None:
        _DATA = prepare_data(args, device)
    #end if
    num_topics, adjacency, train_tensors, valid_tensors, _ = _DATA

    model = GKTModel(
        num_topics, params["embed_size"], params["hidden_size"],
        params["mlp_hidden_size"], params["dropout"]).to(device)
    config = {
        "epochs": args.epochs, "lr": params["lr"], "l2": params["l2"],
        "batch_size": params["batch_size"], "eval_batch_size": args.eval_batch_size,
    }
    state_dict = train(model, train_tensors, valid_tensors, adjacency, config, device, patience=args.patience)

    # gkt.train returns only the best epoch's state, so its validation loss
    # is recomputed from it (eval mode, so deterministic).
    model.load_state_dict(state_dict)
    valid_loss, *_ = evaluate_in_batches(model, *valid_tensors, adjacency, args.eval_batch_size, device)
    return valid_loss
#end run_one


def main():
    parser = add_optuna_args(build_parser())
    parser.description = "Optuna hyperparameter search for gkt.py."
    args = parser.parse_args()

    run_study(args, run_one, suggest, "gkt_optuna")
#end main


if __name__ == "__main__":
    main()
#end if
