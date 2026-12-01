import argparse

import torch

from .assistments_train import select_and_split_students, group_by_length_bucket, TRACES_PATH


def bucket_counts(students, student_ids):
    """Buckets student_ids by trace length (students[sid]["exposure"].shape[0])
    into assistments_train.BUCKETS -- the same buckets make_bucket_loaders uses to
    split training batches. Returns {label: count} in BUCKETS order."""
    groups = group_by_length_bucket(students, student_ids)
    return {label: len(ids) for label, ids in groups.items()}
#end bucket_counts


def main():
    args = parse_args()

    traces = torch.load(args.traces_path)
    students = traces["students"]

    train_ids, valid_ids, test_ids = select_and_split_students(students, args.num_students)
    counts = bucket_counts(students, train_ids)

    total = len(train_ids)
    print(f"{total} training examples")
    for label, count in counts.items():
        pct = 100 * count / total if total else 0.0
        print(f"  {label:>8} timesteps: {count:6d} ({pct:5.1f}%)")
    #end for
#end main


def parse_args():
    parser = argparse.ArgumentParser(
        description="Report how many training-split students' traces fall into "
                     "each length bucket: <50, 50-100, 100-150, >150 timesteps.")
    parser.add_argument(
        "--num-students", type=int, default=None,
        help="Number of students to load from the dataset, split into train/valid/test using "
             "the exact same reproducible selection/split as assistments_train.py. "
             "Default: the entire dataset.",
    )
    parser.add_argument("--traces-path", default=TRACES_PATH)
    return parser.parse_args()
#end parse_args

if __name__ == "__main__":
    main()
#end if
