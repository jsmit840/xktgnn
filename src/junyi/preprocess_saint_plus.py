import argparse
import os

import numpy as np
import pandas as pd
import torch

from .filter_junyi import filter_exposures
from .preprocess_junyi import load_exercise_table

# Preprocessing for SAINT+ (Shin, Shim, Yu, Lee, Kim & Choi, "SAINT+:
# Integrating Temporal Features for EdNet Correctness Prediction", LAK21,
# https://arxiv.org/pdf/2010.12042).
#
# SAINT+ needs four things per interaction, which is a different shape from
# the dense per-topic [exposure, hints, correct, dt] traces of
# preprocess_junyi.py and from gkt_preprocess.py's bare (concept, correct)
# pairs:
#
#   1. exercise id          -- encoder input (paper section 4.2 / Figure 2)
#   2. exercise category    -- encoder input; EdNet's "part". The Junyi
#                              analogue is the exercise's `topic`, which is
#                              also the concept granularity the rest of this
#                              directory works at.
#   3. correctness          -- decoder input (shifted) and the label
#   4. elapsed + lag time   -- decoder input (shifted), section 4.2.1/4.2.2
#
# Both temporal features are stored here in *seconds*, already sanitized and
# capped at the paper's limits. junyi_saint_plus.py turns them into the
# continuous or categorical embeddings of section 4.2 (its lag_time_bucket /
# elapsed_time_bucket), so that the ablation in the paper's Table 3 can be
# reproduced without re-running this script.


# ---------------------------------------------------------------------------
# Time handling
# ---------------------------------------------------------------------------
#
# `time_done` in problem_log.csv is a Unix timestamp in MICROSECONDS, not
# seconds: the raw values run 1350042497532720 .. 1421000051769600, i.e.
# 2012-10-12 .. 2015-01-11 once divided by 1e6, which is exactly the Junyi
# collection window. preprocess_junyi.build_traces divides the raw value by
# 3600.0 "so dt is in hours", which is off by a factor of 1e6 -- its `dt`
# column is not hours but hours*1e6 (filter_junyi.compute_dt carries the same
# scale, and flags it in a comment). TIME_DONE_SCALE below is the correction.
TIME_DONE_SCALE = 1e6

# Section 4.2.1: "We set the maximum elapsed time as 300 seconds and any time
# more than that is capped off to 300 seconds."
MAX_ELAPSED_SECONDS = 300.0

# Section 4.2.2: lag times are discretized as integer minutes 0, 1, 2, 3, 4,
# 5, 10, 20, 30, ..., 1440 -- so one day is the cap.
MAX_LAG_MINUTES = 1440.0
MAX_LAG_SECONDS = MAX_LAG_MINUTES * 60.0


def load_saint_problem_log(path, exercise_to_idx, exercise_to_topic_idx):
    """Load the problem log with the columns SAINT+ needs, mapped to exercise
    and topic indices and sorted by (user_id, time_done).

    This is deliberately separate from preprocess_junyi.load_problem_log
    rather than an extension of it: SAINT+ needs `time_taken` (which that
    loader does not read) and the *exercise* index (which that loader
    discards, keeping only the topic), while it has no use for hints or
    earned_proficiency.

    Returns the DataFrame with added `exercise_idx` and `topic_idx` columns.
    """
    log = pd.read_csv(
        path,
        usecols=["user_id", "exercise", "time_done", "time_taken", "correct", "count_attempts"],
        dtype={
            "user_id": "int64",
            "exercise": "category",
            "time_done": "int64",
            "time_taken": "int64",
            "correct": "category",
            "count_attempts": "int64",
        },
    )
    log["correct"] = log["correct"] == "true"

    categories = log["exercise"].cat.categories
    exercise_lookup = torch.full((len(categories),), -1, dtype=torch.long)
    topic_lookup = torch.full((len(categories),), -1, dtype=torch.long)
    for i, exercise in enumerate(categories):
        if exercise in exercise_to_idx:
            exercise_lookup[i] = exercise_to_idx[exercise]
            topic_lookup[i] = exercise_to_topic_idx[exercise_to_idx[exercise]]
        #end if
    #end for

    codes = torch.as_tensor(log["exercise"].cat.codes.to_numpy(), dtype=torch.long)
    log["exercise_idx"] = exercise_lookup[codes].numpy()
    log["topic_idx"] = topic_lookup[codes].numpy()

    total = len(log)
    log = log[log["exercise_idx"] >= 0]
    dropped = total - len(log)
    if dropped:
        print(f"Dropped {dropped} problem log row(s) referencing unknown/invalid exercises.")
    #end if

    # The raw file is not sorted -- within-user timestamp inversions and
    # user-id inversions are both common -- so this sort is what makes the
    # per-student diffs below (and hence lag time) meaningful at all.
    log = log.sort_values(["user_id", "time_done"], kind="mergesort")

    return log
#end load_saint_problem_log


def compute_elapsed_seconds(log):
    """Elapsed time (section 4.2.1): "an amount of time that a student spent
    on solving a given exercise". Junyi records this directly as `time_taken`
    in seconds, so no differencing is needed -- unlike EdNet, where it has to
    be derived from consecutive timestamps.

    Junyi's `time_taken` contains some junk: a handful of negative values and
    a long tail of absurd ones (the maximum is ~4e8 seconds, i.e. over a
    decade on one problem, from sessions left open). Clamping to
    [0, MAX_ELAPSED_SECONDS] both sanitizes that and applies the paper's own
    300-second cap in a single step.
    """
    elapsed = log["time_taken"].to_numpy().astype(np.float64)
    return np.clip(elapsed, 0.0, MAX_ELAPSED_SECONDS)
#end compute_elapsed_seconds


def compute_lag_seconds(log):
    """Lag time (section 4.2.2): "the time interval between the moment a
    student encountered the current exercise and the moment the student
    consumed the previous exercise" -- in the paper's Figure 1, lt_2 = t_3 -
    t_2, where t_2 is when response 1 was given and t_3 is when exercise 2
    was presented.

    Junyi timestamps the *end* of an interaction (`time_done`), so the moment
    exercise t was encountered is time_done[t] - time_taken[t], and the
    moment the previous exercise was consumed is time_done[t-1]:

        lag[t] = (time_done[t] - time_taken[t]) - time_done[t-1]

    This is NOT preprocess_junyi.build_traces' `dt`, which is the plain
    time_done difference -- that measures end-to-end spacing and so folds the
    current exercise's own solving time into the "gap", double-counting what
    elapsed time already encodes. The paper keeps the two features disjoint,
    which is the point of feeding both (Table 4).

    Notes on the arithmetic:
      * time_done is divided by TIME_DONE_SCALE to get seconds (see above).
      * The *uncapped* (but non-negative) time_taken is used for the start
        time, since the 300s cap is an embedding decision, not a claim about
        when the exercise actually started.
      * lag is 0 at each student's first interaction -- there is no previous
        interaction, and that position feeds the decoder's start token.
      * Results are clamped to [0, MAX_LAG_SECONDS]. Negatives arise from
        overlapping/garbage time_taken values (and from interactions logged
        with identical timestamps); anything past a day is capped to a day by
        the paper's own discretization anyway.
    """
    done = log["time_done"].to_numpy().astype(np.float64) / TIME_DONE_SCALE
    taken = np.clip(log["time_taken"].to_numpy().astype(np.float64), 0.0, None)

    started = done - taken
    previous_done = pd.Series(done).groupby(log["user_id"].to_numpy(), sort=False).shift(1).to_numpy()

    lag = started - previous_done
    # First interaction of each student: previous_done is NaN.
    lag = np.where(np.isnan(lag), 0.0, lag)

    return np.clip(lag, 0.0, MAX_LAG_SECONDS)
#end compute_lag_seconds


def build_sequences(log):
    """Returns dict[user_id -> per-student interaction sequence], each a dict
    of parallel 1-D tensors of length T:

        exercise : LongTensor  -- exercise index (encoder input)
        topic    : LongTensor  -- exercise category index (encoder input)
        correct  : BoolTensor  -- response correctness (decoder input + label)
        elapsed  : FloatTensor -- seconds, capped at 300
        lag      : FloatTensor -- seconds, capped at 86400
        start    : int         -- Unix timestamp (seconds) of the student's
                                  first interaction, for the paper's
                                  most-recent-students test split

    `log` must already be sorted by (user_id, time_done).
    """
    elapsed_all = compute_elapsed_seconds(log)
    lag_all = compute_lag_seconds(log)

    log = log.assign(elapsed_seconds=elapsed_all, lag_seconds=lag_all)

    students = {}
    for user_id, group in log.groupby("user_id", sort=True):
        students[int(user_id)] = {
            "exercise": torch.as_tensor(group["exercise_idx"].to_numpy(), dtype=torch.long),
            "topic": torch.as_tensor(group["topic_idx"].to_numpy(), dtype=torch.long),
            "correct": torch.as_tensor(group["correct"].to_numpy(), dtype=torch.bool),
            "elapsed": torch.as_tensor(group["elapsed_seconds"].to_numpy(), dtype=torch.float32),
            "lag": torch.as_tensor(group["lag_seconds"].to_numpy(), dtype=torch.float32),
            "start": int(group["time_done"].iloc[0]) // int(TIME_DONE_SCALE),
        }
    #end for

    return students
#end build_sequences


def print_time_statistics(students):
    """Sanity check on the two temporal features. If TIME_DONE_SCALE were
    wrong the lag statistics would be off by orders of magnitude (the whole
    distribution would pin to the 1440-minute cap), so these numbers are
    worth reading once after any change to the time handling.
    """
    elapsed = torch.cat([s["elapsed"] for s in students.values()]).numpy()
    lag = torch.cat([s["lag"] for s in students.values()]).numpy()

    def summary(name, values, unit, cap, scale):
        # numpy rather than torch.quantile, which refuses inputs above 2^24
        # elements -- the full Junyi log is ~25M interactions.
        at_cap = 100.0 * np.mean(values >= cap)
        values = values / scale
        median, p90, p99 = np.percentile(values, [50, 90, 99])
        print(f"{name}: mean {values.mean():.2f} {unit}, median {median:.2f}, "
              f"p90 {p90:.2f}, p99 {p99:.2f}, at cap {at_cap:.2f}%")
    #end summary

    summary("Elapsed time", elapsed, "s", MAX_ELAPSED_SECONDS, 1.0)
    summary("Lag time    ", lag, "min", MAX_LAG_SECONDS, 60.0)
#end print_time_statistics


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess the Junyi dataset into per-student SAINT+ interaction "
                    "sequences (exercise id, exercise category, correctness, elapsed time, "
                    "lag time), as described in arXiv:2010.12042 section 4.2.")
    parser.add_argument("--exercise-table", default=os.path.join("data", "junyi", "exercise_table.csv"))
    parser.add_argument("--problem-log", default=os.path.join("data", "junyi", "problem_log.csv"))
    parser.add_argument("--output-dir", default=os.path.join("data", "junyi"))
    parser.add_argument("--filter", type=int, default=None, metavar="MAX_EXPOSURES",
                        help="If set, drop student traces with a timestep exceeding this many "
                             "exposures (count_attempts), as in filter_junyi.py.")
    args = parser.parse_args()

    topics, exercises, _, exercise_to_idx, exercise_to_topic_idx, _ = \
        load_exercise_table(args.exercise_table)

    log = load_saint_problem_log(args.problem_log, exercise_to_idx, exercise_to_topic_idx)
    if args.filter is not None:
        log = filter_exposures(log, args.filter)
    #end if

    students = build_sequences(log)

    os.makedirs(args.output_dir, exist_ok=True)
    torch.save(
        {
            "exercises": exercises,
            "topics": topics,
            # exercise_to_topic[e] is the category of exercise e, so the
            # encoder can look categories up from exercise ids alone.
            "exercise_to_topic": exercise_to_topic_idx,
            "students": students,
            "max_elapsed_seconds": MAX_ELAPSED_SECONDS,
            "max_lag_seconds": MAX_LAG_SECONDS,
        },
        os.path.join(args.output_dir, "saint_plus_traces.pt"),
    )

    num_interactions = sum(s["exercise"].numel() for s in students.values())
    print(f"Wrote {len(exercises)} exercises, {len(topics)} categories, "
          f"{len(students)} student sequences, {num_interactions} interactions.")
    print_time_statistics(students)
#end main


if __name__ == "__main__":
    main()
#end if
