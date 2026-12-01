import argparse
import os
import random

import torch

from ..ood_split import SEED, choose_ood_split, print_ood_summary
from .preprocess_ednet import (
    KT3_DIR, CONTENTS_DIR, DATA_STEM, NUM_STUDENTS, COOC_MIN_COUNT,
    load_contents, build_quiz_bank, build_tag_graph, read_trace, to_student, save_pickle,
)

# The out-of-distribution counterpart of preprocess_ednet.py: --num-students
# students split 70/20/10 so that the test students quiz tags no train/valid
# student does (see src/ood_split.py for how they are chosen). Every
# training/test script here takes --ood to use it in place of students.pkl
# and gkt.prepare_data's --train-frac/--valid-frac cut.
#
# Students are read as preprocess_ednet.py reads them -- the same KT3 file
# order (--seed shuffles it), the same read_trace / --max-steps -- but
# --pool-factor times as many, since the split discards the students that
# quiz a held-out tag without making the test set. A step's quizzed tags are
# those of its answered questions (quiz_answers != -1).
#
# Written to data/ednet:
#   students_ood.pkl   preprocess_ednet.py's per-student records, train
#                      students first, then valid, then test
#   ood_split.pkl      dict:
#                        seed                     the selection seed
#                        num_train, num_valid, num_test
#                        held_out, unseen         sorted tag indices (see
#                                                 choose_ood_split)
#                        unseen_steps             list over students_ood.pkl
#                                                 of (T,) bool, True at the
#                                                 steps answering a question
#                                                 with an unseen tag (all
#                                                 False for train/valid)
# and, if missing, preprocess_ednet.py's quiz_answer_mask.pkl, bundle_part.pkl,
# tag_graph.pkl and index.pkl, which depend only on the contents tables.

# Must match the file names in gkt.py.
OOD_STUDENTS_FILE = "students_ood.pkl"
OOD_SPLIT_FILE = "ood_split.pkl"

POOL_FACTOR = 3


def answered_tags(steps, contents):
    """Per step, the tag indices of the questions it answered."""
    quizzed = []
    for step in steps:
        tags = set()
        if step.quiz != -1:
            bundle = contents["bundles"][step.quiz]
            for qid, answer in zip(contents["bundle_questions"][bundle], step.answers):
                if answer != -1:
                    tags.update(contents["question_tags"][qid])
                #end if
            #end for
        #end if
        quizzed.append(tags)
    #end for
    return quizzed
#end answered_tags


def main():
    args = parse_args()

    contents = load_contents(args.contents_dir)
    quiz_answer_mask = build_quiz_bank(contents)
    max_questions = quiz_answer_mask.shape[1]

    files = sorted(f for f in os.listdir(args.kt3_dir) if f.endswith(".csv"))
    random.Random(args.seed).shuffle(files)
    pool_size = args.pool_factor * args.num_students

    pool = {}
    skipped = 0
    for name in files:
        if len(pool) >= pool_size:
            break
        #end if
        steps = read_trace(os.path.join(args.kt3_dir, name), contents)
        if steps is None:
            skipped += 1
            continue
        #end if
        if args.max_steps is not None:
            steps = steps[:args.max_steps]
        #end if
        pool[name[:-len(".csv")]] = steps
        if len(pool) % 100 == 0:
            print(f"  read {len(pool)} students", flush=True)
        #end if
    #end for
    print(f"{len(pool)} candidate students ({skipped} skipped with no submitted bundle)", flush=True)

    quizzed = {user: answered_tags(steps, contents) for user, steps in pool.items()}
    split = choose_ood_split(quizzed, args.num_students, args.seed)
    print_ood_summary(split, quizzed, "tags")

    order = split["train_ids"] + split["valid_ids"] + split["test_ids"]
    students = [to_student(user, pool[user], max_questions) for user in order]
    unseen_steps = [
        torch.tensor(split["unseen_steps"][user], dtype=torch.bool) if user in split["unseen_steps"]
        else torch.zeros(len(pool[user]), dtype=torch.bool)
        for user in order
    ]

    os.makedirs(DATA_STEM, exist_ok=True)
    save_pickle(OOD_STUDENTS_FILE, students)
    save_pickle(OOD_SPLIT_FILE, {
        "seed": args.seed,
        "num_train": len(split["train_ids"]), "num_valid": len(split["valid_ids"]), "num_test": len(split["test_ids"]),
        "held_out": split["held_out"], "unseen": split["unseen"], "unseen_steps": unseen_steps,
    })

    # The contents-only files every --ood run reads too. An existing copy
    # (e.g. preprocess_ednet.py's, perhaps with another --cooc-min-count) is
    # left alone, so in- and out-of-distribution runs share it.
    shared = {
        "quiz_answer_mask.pkl": lambda: quiz_answer_mask,
        "bundle_part.pkl": lambda: torch.tensor([contents["bundle_part"][b] - 1 for b in contents["bundles"]]),
        "tag_graph.pkl": lambda: build_tag_graph(contents, args.cooc_min_count),
        "index.pkl": lambda: {
            "tags": contents["tags"], "bundles": contents["bundles"],
            "bundle_questions": [contents["bundle_questions"][b] for b in contents["bundles"]],
        },
    }
    for name, build in shared.items():
        if not os.path.exists(os.path.join(DATA_STEM, name)):
            save_pickle(name, build())
            print(f"Wrote {name} (it was missing).")
        #end if
    #end for

    print(f"Unseen tags: {', '.join(str(contents['tags'][i]) for i in split['unseen'])}")
    print("Finished.")
#end main


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocess EdNet-KT3 into a 70/20/10 split whose test students quiz tags the "
                    "train/valid students never do (the --ood data of the models in src/ednet).")
    parser.add_argument("--kt3-dir", default=KT3_DIR, help="Directory of KT3's {user_id}.csv files. Default: %(default)s")
    parser.add_argument("--contents-dir", default=CONTENTS_DIR,
                        help="Directory holding EdNet-Contents' questions.csv and lectures.csv. Default: %(default)s")
    parser.add_argument("--num-students", type=int, default=NUM_STUDENTS,
                        help="Students in the split (those with at least one submitted bundle), 70/20/10 "
                             "train/valid/test. Default: %(default)s")
    parser.add_argument("--pool-factor", type=int, default=POOL_FACTOR,
                        help="Read this many times --num-students candidate students to choose the split from. "
                             "Raise it if the split can't be made. Default: %(default)s")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Keep at most this many leading steps (step 0 included) per student. "
                             "Default: the whole trace.")
    parser.add_argument("--cooc-min-count", type=int, default=COOC_MIN_COUNT,
                        help="Questions two tags must share to be joined in the tag graph, if tag_graph.pkl "
                             "has to be written. Default: %(default)s")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="Student sampling/shuffling seed (preprocess_ednet.py's). Default: %(default)s")
    return parser.parse_args()
#end parse_args


if __name__ == "__main__":
    main()
#end if
