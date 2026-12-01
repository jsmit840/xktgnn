"""Ceiling check for Junyi answer prediction: how much AUC is available from
topic-level information (what traces.pt / xKTGNNModel sees) versus
exercise-level information (what traces.pt throws away)?

Runs non-neural baselines straight from problem_log.csv, on a random
per-student split, over each student's first --max-seq-len interactions
(same truncation as junyi_answer_train.py):

  majority          -- accuracy of always predicting "correct"
  topic marginal    -- train-set correct rate of the step's topic
  exercise marginal -- train-set correct rate of the step's exercise
  LR topic          -- logistic regression: topic marginal + causal prior
                       right/wrong counts (overall and on this topic)
  LR exercise       -- LR topic + exercise marginal + prior counts on this
                       exercise

If "exercise marginal" or "LR exercise" clears ~0.71-0.74 AUC by a wide
margin while "LR topic" sits near it, the topic-level input representation
is the bottleneck, not the GNN/optimizer.

    python -m src.junyi.junyi_baselines [--max-users 20000]
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from .preprocess_junyi import load_exercise_table


def auc(scores, labels):
    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return (ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
#end auc


def smoothed_logit(train, key, prior_rate, k=10.0):
    """Per-key logit of the train correct rate, shrunk toward prior_rate with
    k pseudo-observations so rare keys don't get extreme values."""
    g = train.groupby(key, observed=True)["correct"].agg(["sum", "count"])
    rate = (g["sum"] + k * prior_rate) / (g["count"] + k)
    return np.log(rate / (1 - rate))
#end smoothed_logit


def fit_lr(x_train, y_train, steps=200):
    mean, std = x_train.mean(0), x_train.std(0) + 1e-8
    x = torch.tensor((x_train - mean) / std, dtype=torch.float64)
    y = torch.tensor(y_train, dtype=torch.float64)
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y)
        loss.backward()
        return loss
    #end closure

    opt.step(closure)
    w, b = w.detach().numpy(), b.item()
    return lambda xs: ((xs - mean) / std) @ w + b
#end fit_lr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise-table", default=os.path.join("data", "junyi", "exercise_table.csv"))
    parser.add_argument("--problem-log", default=os.path.join("data", "junyi", "problem_log.csv"))
    parser.add_argument("--max-seq-len", type=int, default=200)
    parser.add_argument("--max-users", type=int, default=None, help="Random subsample of students.")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    topics, _, _, _, _, table = load_exercise_table(args.exercise_table)
    ex_to_topic = table["topic"].to_dict()

    log = pd.read_csv(
        args.problem_log, usecols=["user_id", "exercise", "time_done", "correct"],
        dtype={"user_id": "int64", "exercise": "category", "time_done": "int64", "correct": "category"})
    log["correct"] = (log["correct"] == "true").astype(np.int8)
    log["topic"] = log["exercise"].astype(str).map(ex_to_topic)
    log = log.dropna(subset=["topic"])
    log["topic"] = log["topic"].astype("category")
    log = log.sort_values(["user_id", "time_done"], kind="mergesort")

    rng = np.random.default_rng(args.seed)
    users = log["user_id"].unique()
    rng.shuffle(users)
    if args.max_users is not None:
        users = users[:args.max_users]
        log = log[log["user_id"].isin(users)]
    #end if

    log = log[log.groupby("user_id").cumcount() < args.max_seq_len].copy()

    # Causal prior counts: right/wrong before this step, overall / on this
    # topic / on this exercise.
    for name, keys in (("all", ["user_id"]), ("topic", ["user_id", "topic"]), ("ex", ["user_id", "exercise"])):
        g = log.groupby(keys, observed=True)["correct"]
        n_prior = g.cumcount()
        right = g.cumsum() - log["correct"]
        log[f"right_{name}"] = np.log1p(right)
        log[f"wrong_{name}"] = np.log1p(n_prior - right)
    #end for

    test_users = set(users[int(0.7 * len(users)):])
    is_test = log["user_id"].isin(test_users).to_numpy()
    train, test = log[~is_test].copy(), log[is_test].copy()
    prior = train["correct"].mean()

    for key in ("topic", "exercise"):
        lut = smoothed_logit(train, key, prior)
        fallback = np.log(prior / (1 - prior))
        for df in (train, test):
            df[f"{key}_logit"] = df[key].astype(str).map(lut.rename(index=str)).astype(float).fillna(fallback)
        #end for
    #end for

    print(f"{len(topics)} topics, {log['exercise'].nunique()} exercises, "
          f"{len(train):,} train / {len(test):,} test steps", flush=True)
    print(f"Test positive rate: {test['correct'].mean():.4f} "
          f"(majority-class accuracy {max(test['correct'].mean(), 1 - test['correct'].mean()):.4f})")
    y = test["correct"].to_numpy()
    print(f"topic marginal     AUC {auc(test['topic_logit'].to_numpy(), y):.4f}")
    print(f"exercise marginal  AUC {auc(test['exercise_logit'].to_numpy(), y):.4f}")

    feature_sets = {
        "LR topic   ": ["topic_logit", "right_all", "wrong_all", "right_topic", "wrong_topic"],
        "LR exercise": ["topic_logit", "right_all", "wrong_all", "right_topic", "wrong_topic",
                        "exercise_logit", "right_ex", "wrong_ex"],
    }
    for label, cols in feature_sets.items():
        predict = fit_lr(train[cols].to_numpy(float), train["correct"].to_numpy(float))
        s = predict(test[cols].to_numpy(float))
        acc = ((s > 0) == (y == 1)).mean()
        print(f"{label}        AUC {auc(s, y):.4f}, accuracy {acc:.4f}")
    #end for
#end main


if __name__ == "__main__":
    main()
#end if
