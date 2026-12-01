import copy

from .assistments_answer_train import build_parser, prepare_data, train_model, check_model_flags
from .assistments_train import check_concept_flags
from .optuna_parallel import add_optuna_args, run_study

# Optuna hyperparameter search over assistments_answer_train.py's training:
# every trial trains --n-seeds differently seeded models (see
# optuna_parallel.run_study) and is scored by their mean best validation
# loss (AUC under --maximize). Every assistments_answer_train.py flag is
# accepted and fixed for the whole study; the hyperparameters in suggest()
# override theirs per trial. Nothing is saved but the study's results (see
# --output) -- retrain with the best parameters via assistments_answer_train.py.
#
# Only training hyperparameters are searched unless --scratch is set: a
# pretrained --base-model-path checkpoint pins the base model's
# architecture (--hidden-size, --gnn-layers, ...), and --dropout only has
# an effect when some of the base model trains (--train-base/--full-train/
# --scratch).

BATCH_SIZES = [8, 16, 32]
HIDDEN_SIZES = [8, 16, 32]

# Per-worker-process cache: prepare_data's output depends only on the
# study-wide flags, never on a trial's hyperparameters.
_DATA = None


def suggest(trial, args):
    params = {
        "lr": trial.suggest_float("lr", 1e-4, 5e-2, log=True),
        "l2": trial.suggest_float("l2", 1e-6, 1e-1, log=True),
        "batch_size": trial.suggest_categorical("batch_size", BATCH_SIZES),
    }
    if args.train_base or args.full_train or args.scratch:
        params["dropout"] = trial.suggest_float("dropout", 0.0, 0.5)
    #end if
    if args.scratch:
        params["hidden_size"] = trial.suggest_categorical("hidden_size", HIDDEN_SIZES)
        params["mlp_layers"] = trial.suggest_int("mlp_layers", 1, 3)
        if not args.gru_only:
            params["gnn_layers"] = trial.suggest_int("gnn_layers", 1, 3)
        #end if
    #end if
    if args.steadiness:
        params["lambda_r"] = trial.suggest_float("lambda_r", 1e-3, 1.0, log=True)
        params["lambda_w1"] = trial.suggest_float("lambda_w1", 1e-3, 1.0, log=True)
        params["lambda_w2"] = trial.suggest_float("lambda_w2", 1e-3, 10.0, log=True)
    #end if
    return params
#end suggest


def run_one(args, params, device):
    """One training run in a worker process (seeded by the caller); returns
    its best validation loss (AUC under --maximize)."""
    global _DATA
    if _DATA is None:
        _DATA = prepare_data(args, device)
    #end if
    run_args = copy.copy(args)
    vars(run_args).update(params)
    return train_model(run_args, _DATA, device)["best_valid_metric"]
#end run_one


def main():
    parser = add_optuna_args(build_parser())
    parser.description = "Optuna hyperparameter search for assistments_answer_train.py."
    args = parser.parse_args()
    check_concept_flags(args)
    check_model_flags(args)

    run_study(
        args, run_one, suggest, "assistments_answer_optuna",
        direction="maximize" if args.maximize else "minimize")
#end main


if __name__ == "__main__":
    main()
#end if
