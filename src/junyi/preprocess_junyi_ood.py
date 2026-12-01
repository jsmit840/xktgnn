import argparse
import os

import torch

from ..ood_split import SEED, choose_ood_split, print_ood_summary
from .preprocess_junyi import load_exercise_table, load_problem_log

# The out-of-distribution counterpart of preprocess_junyi.py: instead of
# traces, it writes a train/valid/test split of --num-students students
# whose test students quiz topics no train/valid student does (see
# src/ood_split.py for how they are chosen). Every training/test script here
# takes --ood to use it in place of junyi_train.select_and_split_students.
#
# The split is of the same rows traces.pt, gkt_traces.pt and
# saint_plus_traces.pt are built from (load_problem_log, then the optional
# --filter), so run this with the --exercise-table / --problem-log / --filter
# those were built with. Their student ids and per-student step order are
# shared, so the one split and its step masks apply to all three.
#
# Written to OOD_SPLIT_PATH, a dict:
#   seed                          the selection seed
#   train_ids, valid_ids, test_ids  lists of user_id
#   held_out, unseen              sorted topic indices (see choose_ood_split)
#   unseen_steps                  dict test user_id -> (T,) bool, True at the
#                                 interactions on an unseen topic

OOD_SPLIT_PATH = os.path.join("data", "junyi", "ood_split.pt")


def topic_sequences(log):
    """user_id -> the topic index of each of its interactions, in trace order
    (the topic of preprocess_junyi.build_traces' exposure row)."""
    return {int(user_id): group["topic_idx"].tolist() for user_id, group in log.groupby("user_id", sort=True)}
#end topic_sequences


def main():
    parser = argparse.ArgumentParser(
        description="Split the Junyi students 70/20/10 so that the test students quiz topics the "
                    "train/valid students never do (the --ood split of every script in this directory).")
    parser.add_argument("--exercise-table", default=os.path.join("data", "junyi", "exercise_table.csv"))
    parser.add_argument("--problem-log", default=os.path.join("data", "junyi", "problem_log.csv"))
    parser.add_argument("--output", default=OOD_SPLIT_PATH)
    parser.add_argument("--filter", type=int, default=None, metavar="MAX_EXPOSURES",
                        help="As preprocess_junyi.py's; must match how traces.pt was built.")
    parser.add_argument("--num-students", type=int, required=True,
                        help="Students in the split, 70/20/10 train/valid/test.")
    parser.add_argument("--seed", type=int, default=SEED, help="Student/topic shuffling seed. Default: %(default)s")
    args = parser.parse_args()

    topics, exercises, topic_to_idx, exercise_to_idx, exercise_to_topic_idx, table = \
        load_exercise_table(args.exercise_table)
    log = load_problem_log(args.problem_log, exercise_to_idx, exercise_to_topic_idx)
    if args.filter is not None:
        from .filter_junyi import filter_exposures
        log = filter_exposures(log, args.filter)
    #end if

    quizzed = topic_sequences(log)
    split = choose_ood_split(quizzed, args.num_students, args.seed)
    print_ood_summary(split, quizzed, "topics")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    torch.save(
        {
            "seed": args.seed,
            "train_ids": split["train_ids"],
            "valid_ids": split["valid_ids"],
            "test_ids": split["test_ids"],
            "held_out": split["held_out"],
            "unseen": split["unseen"],
            "unseen_steps": {sid: torch.tensor(flags, dtype=torch.bool) for sid, flags in split["unseen_steps"].items()},
        },
        args.output,
    )
    print(f"Unseen topics: {', '.join(topics[i] for i in split['unseen'])}")
    print(f"Wrote {args.output}.")
#end main


if __name__ == "__main__":
    main()
#end if
