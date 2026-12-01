import concurrent.futures
import contextlib
import json
import math
import multiprocessing as mp
import os
import random

import torch

import optuna

# Shared by assistments_answer_optuna.py and gkt_optuna.py: an Optuna study
# whose every trial trains the same hyperparameters under several seeds and
# scores them by the mean of the seeds' best validation losses, with every
# individual training run farmed out to a pool of worker processes, each
# pinned to one GPU "slot" (--models-per-gpu slots per visible GPU).
#
# Runs are processes rather than threads: both models' training loops are
# Python-level per-timestep loops, so threads would serialize on the GIL.
# "spawn" rather than "fork" because the parent has already touched CUDA
# (torch.cuda.device_count) and a forked child can't reinitialize it.

N_TRIALS = 25
N_SEEDS = 3
MODELS_PER_GPU = 1
CPU_WORKERS = 1
OPTUNA_SEED = 0
LOG_DIR = os.path.join("logs", "optuna")
OUTPUT_DIR = os.path.join("data", "optuna")

# Per-worker-process state, set once by _init_worker.
_DEVICE = None


def add_optuna_args(parser):
    """Adds this module's flags to a training script's own parser."""
    group = parser.add_argument_group("Optuna")
    group.add_argument(
        "--n-trials", type=int, default=N_TRIALS,
        help=f"Number of Optuna trials (hyperparameter settings). Default: {N_TRIALS}.")
    group.add_argument(
        "--n-seeds", type=int, default=N_SEEDS,
        help="Number of differently seeded runs per trial; the trial's objective is their "
             f"mean best validation loss. Seeds are 0..n-1, shared by every trial. Default: {N_SEEDS}.")
    group.add_argument(
        "--models-per-gpu", type=int, default=MODELS_PER_GPU,
        help="Concurrent training runs (worker processes) per visible GPU. Raise this if a "
             f"single run leaves most of a GPU idle. Default: {MODELS_PER_GPU}.")
    group.add_argument(
        "--cpu-workers", type=int, default=CPU_WORKERS,
        help=f"Concurrent training runs when no GPU is visible. Default: {CPU_WORKERS}.")
    group.add_argument(
        "--n-jobs", type=int, default=None,
        help="Trials evaluated concurrently. Default: enough that every worker always has a "
             "run queued (see default_n_jobs).")
    group.add_argument(
        "--storage", default=None,
        help="Optuna storage URL (e.g. sqlite:///data/optuna/study.db), so the study can be "
             "resumed or inspected later. Default: in-memory.")
    group.add_argument("--study-name", default=None, help="Default: the script's name.")
    group.add_argument(
        "--optuna-seed", type=int, default=OPTUNA_SEED,
        help=f"Seed for Optuna's TPE sampler. Default: {OPTUNA_SEED}.")
    group.add_argument(
        "--log-dir", default=LOG_DIR,
        help="Each run's stdout/stderr goes to <log-dir>/<study-name>/trialNNN_seedS.log. "
             f"Default: {LOG_DIR}.")
    group.add_argument(
        "--output", default=None,
        help="JSON file the best hyperparameters and every trial's per-seed losses are "
             f"written to. Default: {OUTPUT_DIR}/<study-name>.json.")
    return parser
#end add_optuna_args


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    #end try
#end seed_everything


def worker_slots(models_per_gpu, cpu_workers):
    """One entry per worker process: a GPU index, or None for a CPU worker."""
    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        return [None] * cpu_workers
    #end if
    return [gpu for gpu in range(num_gpus) for _ in range(models_per_gpu)]
#end worker_slots


def default_n_jobs(num_workers, n_seeds):
    """Concurrent trials needed so the pool never idles waiting on a trial:
    enough trials' worth of runs to cover every worker, plus one more trial
    whose runs are queued to start the moment any worker frees up --
    otherwise, since seeds early-stop at different epochs, every worker but
    the slowest seed's would sit idle at the end of each trial (e.g. 3
    workers and 3 seeds would run strictly one trial at a time). A single
    worker never idles, so it gets no extra trial."""
    n_jobs = math.ceil(num_workers / n_seeds)
    if num_workers > 1:
        n_jobs += 1
    #end if
    return max(1, n_jobs)
#end default_n_jobs


def _init_worker(slot_queue, num_threads):
    """Claims one slot from slot_queue for the life of this worker process."""
    global _DEVICE
    gpu = slot_queue.get()
    if gpu is None:
        _DEVICE = torch.device("cpu")
    else:
        torch.cuda.set_device(gpu)
        _DEVICE = torch.device(f"cuda:{gpu}")
    #end if/else
    torch.set_num_threads(num_threads)
#end _init_worker


def _run(run_fn, args, params, seed, log_path):
    """One seeded training run in a worker process; returns run_fn's best
    validation metric."""
    # Each run builds a fresh model whose torch.compile'd step shares its
    # code object with every earlier run's in this process; without a reset,
    # Dynamo's per-code-object recompile limit is eventually hit and later
    # runs silently fall back to eager.
    torch._dynamo.reset()
    seed_everything(seed)
    # Printed outside the redirect, so they reach the job's own output as a
    # live progress feed (the per-epoch detail stays in log_path).
    run_name = os.path.splitext(os.path.basename(log_path))[0]
    print(f"[{_DEVICE}] started {run_name} (log: {log_path})", flush=True)
    try:
        with open(log_path, "w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            print(f"device: {_DEVICE}, seed: {seed}, params: {params}", flush=True)
            metric = run_fn(args, params, _DEVICE)
            print(f"best validation metric: {metric}", flush=True)
        #end with
        print(f"[{_DEVICE}] finished {run_name}: best validation metric {metric:.5f}", flush=True)
        return float(metric)
    except Exception as e:
        print(f"[{_DEVICE}] FAILED {run_name}: {type(e).__name__}: {e} (see {log_path})", flush=True)
        raise
    finally:
        if _DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        #end if
    #end try
#end _run


def run_study(args, run_fn, suggest_fn, default_study_name, direction="minimize"):
    """Runs args.n_trials Optuna trials. Each trial draws hyperparameters
    with suggest_fn(trial, args) -> dict, then calls
    run_fn(args, params, device) -> best validation metric once per seed in
    parallel worker processes, and reports the seeds' mean to Optuna.

    run_fn must be a module-level function (it's pickled to the workers) and
    is responsible for caching any per-process data it loads."""
    study_name = args.study_name or default_study_name
    log_dir = os.path.join(args.log_dir, study_name)
    os.makedirs(log_dir, exist_ok=True)
    output_path = args.output or os.path.join(OUTPUT_DIR, f"{study_name}.json")

    slots = worker_slots(args.models_per_gpu, args.cpu_workers)
    n_jobs = args.n_jobs or default_n_jobs(len(slots), args.n_seeds)
    # The cores this job may actually run on (SLURM's --cpus-per-task), not
    # os.cpu_count()'s every core on the node -- otherwise each worker asks
    # for a share of the whole node and they all oversubscribe the few
    # allocated cores.
    num_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    num_threads = max(1, num_cpus // len(slots))
    if num_cpus < len(slots):
        print(
            f"WARNING: only {num_cpus} CPU core(s) for {len(slots)} workers -- training is "
            "largely CPU-bound, so workers will slow each other down. Request more "
            "(e.g. SLURM --cpus-per-task).", flush=True)
    #end if
    gpus = sorted({s for s in slots if s is not None})
    print(
        f"Training up to {len(slots)} model(s) at once on {f'GPU(s) {gpus}' if gpus else 'CPU'} "
        f"({args.models_per_gpu if gpus else args.cpu_workers} per device); "
        f"{args.n_trials} trials x {args.n_seeds} seeds = {args.n_trials * args.n_seeds} runs, "
        f"up to {n_jobs} trial(s) in flight. Run logs: {log_dir}", flush=True)

    ctx = mp.get_context("spawn")
    slot_queue = ctx.Queue()
    for slot in slots:
        slot_queue.put(slot)
    #end for

    with concurrent.futures.ProcessPoolExecutor(
            max_workers=len(slots), mp_context=ctx,
            initializer=_init_worker, initargs=(slot_queue, num_threads)) as pool:

        def objective(trial):
            params = suggest_fn(trial, args)
            futures = [
                pool.submit(
                    _run, run_fn, args, params, seed,
                    os.path.join(log_dir, f"trial{trial.number:03d}_seed{seed}.log"))
                for seed in range(args.n_seeds)
            ]
            # Wait for every seed before raising any one's exception, so a
            # failed trial doesn't leave its other runs orphaned in the queue.
            concurrent.futures.wait(futures)
            metrics = [f.result() for f in futures]
            trial.set_user_attr("seed_metrics", metrics)
            mean = sum(metrics) / len(metrics)
            print(f"Trial {trial.number}: mean {mean:.5f} over seeds {metrics}, params {params}", flush=True)
            return mean
        #end objective

        study = optuna.create_study(
            study_name=study_name, storage=args.storage, load_if_exists=args.storage is not None,
            direction=direction, sampler=optuna.samplers.TPESampler(seed=args.optuna_seed))
        study.optimize(objective, n_trials=args.n_trials, n_jobs=n_jobs)
    #end with

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        print("No trial completed; see the run logs.", flush=True)
        return study
    #end if

    best = study.best_trial
    print(f"Best trial {best.number}: mean validation metric {best.value:.5f}", flush=True)
    for name, value in best.params.items():
        print(f"  {name}: {value}", flush=True)
    #end for

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({
            "study_name": study_name,
            "direction": direction,
            "best_trial": best.number,
            "best_value": best.value,
            "best_params": best.params,
            "trials": [
                {
                    "number": t.number, "state": t.state.name, "value": t.value,
                    "params": t.params, "seed_metrics": t.user_attrs.get("seed_metrics"),
                }
                for t in study.trials
            ],
        }, f, indent=2)
    #end with
    print(f"Wrote {output_path}", flush=True)
    return study
#end run_study
