import argparse
import os

import torch

from .filter_assistments import filter_exposures
from .preprocess_assistments import load_dataset

# Preprocessing for SAINT/SAINT+ (Shin, Shim, Yu, Lee, Kim & Choi, "SAINT+:
# Integrating Temporal Features for EdNet Correctness Prediction", LAK21,
# https://arxiv.org/pdf/2010.12042), the ASSISTments counterpart of the Junyi
# pipeline's preprocess_saint_plus.py.
#
# SAINT+ needs four things per interaction, which is a different shape from
# the dense per-topic [exposure, hints, correct] traces of
# preprocess_assistments.py and from gkt_preprocess.py's bare (concept,
# correct) pairs:
#
#   1. exercise id          -- encoder input (paper section 4.2 / Figure 2).
#                              ASSISTments' problem_id.
#   2. exercise category    -- encoder input; EdNet's "part". The ASSISTments
#                              analogue is the problem's `skill`, which is
#                              also the concept granularity the rest of this
#                              directory works at.
#   3. correctness          -- decoder input (shifted) and the label
#   4. elapsed + lag time   -- decoder input (shifted), section 4.2.1/4.2.2
#
# (4) is where ASSISTments and Junyi part company. Junyi timestamps every
# interaction (time_done) and records how long it took (time_taken), so both
# temporal features can be reconstructed. ASSISTments 2009-2010 carries no
# timestamp at all -- only order_id, a global sequence number that orders
# interactions without measuring the gap between them -- so neither elapsed
# time nor lag time exists. Both are therefore dropped, which reduces the
# model to plain SAINT (Choi et al., arXiv:2002.07033), the model SAINT+
# extends; see assistments_saint_plus.py.
#
# order_id does still stand in for the paper's recency notion: it increases
# monotonically across the whole dataset, so a student's first order_id
# ranks them in time against every other student even though it is not a
# date. That is all split_students_by_recency needs, so `start` below is that
# first order_id rather than a Unix timestamp.


def build_sequences(log):
    """Returns dict[user_id -> per-student interaction sequence], each a dict
    of parallel 1-D tensors of length T:

        exercise : LongTensor  -- exercise (problem) index, encoder input
        topic    : LongTensor  -- exercise category (skill) index, encoder input
        correct  : BoolTensor  -- response correctness (decoder input + label)
        start    : int         -- the student's first order_id, for the
                                  paper's most-recent-students test split

    `log` must already be sorted by (user_id, order_id).

    There are no `elapsed`/`lag` entries here, unlike the Junyi counterpart of
    this file: ASSISTments has no timestamps (see the module docstring).
    """
    students = {}
    for user_id, group in log.groupby("user_id", sort=True):
        students[int(user_id)] = {
            "exercise": torch.as_tensor(group["exercise_idx"].to_numpy(), dtype=torch.long),
            "topic": torch.as_tensor(group["topic_idx"].to_numpy(), dtype=torch.long),
            "correct": torch.as_tensor(group["correct"].to_numpy(), dtype=torch.bool),
            "start": int(group["order_id"].iloc[0]),
        }
    #end for

    return students
#end build_sequences


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess the ASSISTments 2009-2010 skill-builder data into per-student "
                    "SAINT interaction sequences (exercise id, exercise category, "
                    "correctness), as described in arXiv:2010.12042 section 4.2. The paper's "
                    "two temporal features have no ASSISTments counterpart -- see the module "
                    "docstring.")
    parser.add_argument("--data", default=os.path.join("data", "assistments", "skill_builder_data.csv"))
    parser.add_argument("--output-dir", default=os.path.join("data", "assistments"))
    parser.add_argument("--keep-scaffolding", action="store_true")
    parser.add_argument("--filter", type=int, default=None, metavar="MAX_EXPOSURES",
                        help="If set, drop student traces with a timestep exceeding this many "
                             "exposures (attempt_count), as in filter_assistments.py.")
    args = parser.parse_args()

    log, topics, topic_names, exercises, _, _, exercise_to_topic_idx = load_dataset(
        args.data, keep_scaffolding=args.keep_scaffolding)

    if args.filter is not None:
        log = filter_exposures(log, args.filter)
    #end if

    students = build_sequences(log)

    os.makedirs(args.output_dir, exist_ok=True)
    torch.save(
        {
            "exercises": exercises,
            "topics": topics,
            "topic_names": topic_names,
            # exercise_to_topic[e] is the category of exercise e, so the
            # encoder can look categories up from exercise ids alone.
            "exercise_to_topic": exercise_to_topic_idx,
            "students": students,
        },
        os.path.join(args.output_dir, "saint_plus_traces.pt"),
    )

    num_interactions = sum(s["exercise"].numel() for s in students.values())
    print(f"Wrote {len(exercises)} exercises, {len(topics)} categories, "
          f"{len(students)} student sequences, {num_interactions} interactions.")
#end main


if __name__ == "__main__":
    main()
#end if
