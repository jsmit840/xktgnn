import argparse
import os
import pickle

from .assistments.filter_assistments import filter_exposures as filter_assistments_exposures
from .assistments.preprocess_assistments import load_dataset as load_assistments
from .junyi.filter_junyi import filter_exposures as filter_junyi_exposures
from .junyi.preprocess_junyi import load_exercise_table, load_problem_log

# Trace-length statistics for every dataset, before and after the
# --max-exposures filter of filter_assistments.py / filter_junyi.py. Run from
# the repository root as `python3 -m src.statistics`.
#
# A timestep is what each dataset's preprocessing turns into one step of a
# trace:
#   * ASSISTments / Junyi: one row of the problem log (build_traces in
#     preprocess_assistments.py / preprocess_junyi.py), so the lengths come
#     straight from the loaded log without building the traces.
#   * EdNet: one entry of quiz_ids in students.pkl, step 0 (the activity before
#     the first submitted bundle) included, as preprocess_ednet.py counts it.
#   * xktsim: one of generate_xktsim.TIMESTEPS columns of quiz_ids_post.pkl;
#     every trace has the same length.
# EdNet and xktsim carry no per-timestep exposure count to filter on, so their
# filtered statistics are the unfiltered ones.

MAX_EXPOSURES = 10


MAX_EDNET_MEDIAN_STEPS = 2700


def median(values):
    values = sorted(values)
    n = len(values)
    if n == 0:
        return 0.0
    #end if
    mid = n // 2
    return float(values[mid]) if n % 2 else (values[mid - 1] + values[mid]) / 2
#end median


def length_stats(lengths, median_lengths=None):
    """median_lengths, if given, replaces lengths for the median only."""
    lengths = list(lengths)
    return {
        "students": len(lengths),
        "min": min(lengths) if lengths else 0,
        "max": max(lengths) if lengths else 0,
        "median": median(lengths if median_lengths is None else median_lengths),
        "total": sum(lengths),
    }
#end length_stats


def log_lengths(log):
    """Per-student row counts of a problem log, i.e. its trace lengths."""
    return log.groupby("user_id", sort=False).size().tolist()
#end log_lengths


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)
    #end with
#end load_pickle


def assistments_stats(args):
    log, _, _, _, _, _, _ = load_assistments(args.assistments_data)
    before = length_stats(log_lengths(log))
    after = length_stats(log_lengths(filter_assistments_exposures(log, args.max_exposures)))
    return before, after
#end assistments_stats


def junyi_stats(args):
    _, _, _, exercise_to_idx, exercise_to_topic_idx, _ = load_exercise_table(args.junyi_exercise_table)
    log = load_problem_log(args.junyi_problem_log, exercise_to_idx, exercise_to_topic_idx)
    before = length_stats(log_lengths(log))
    after = length_stats(log_lengths(filter_junyi_exposures(log, args.max_exposures)))
    return before, after
#end junyi_stats


def ednet_stats(args):
    students = load_pickle(args.ednet_students)
    lengths = [s["quiz_ids"].shape[0] for s in students]
    # The median alone leaves out students with more than MAX_EDNET_MEDIAN_STEPS steps.
    stats = length_stats(lengths, [n for n in lengths if n <= MAX_EDNET_MEDIAN_STEPS])
    return stats, stats
#end ednet_stats


def xktsim_stats(args):
    quiz_ids = load_pickle(args.xktsim_quiz_ids)
    num_students, timesteps = quiz_ids.shape[0], quiz_ids.shape[1]
    stats = length_stats([timesteps] * num_students)
    return stats, stats
#end xktsim_stats


DATASETS = {
    "xktsim": xktsim_stats,
    "assistments": assistments_stats,
    "junyi": junyi_stats,
    "ednet": ednet_stats,
}


def print_table(results, max_exposures):
    print()
    print(f"Filtered: student traces with more than {max_exposures} exposure(s) at any timestep dropped.")
    print(f"EdNet median: students with more than {MAX_EDNET_MEDIAN_STEPS} steps excluded.")
    header = (f"{'dataset':<14}{'split':<12}{'students':>12}{'min steps':>12}{'max steps':>12}"
              f"{'median steps':>14}{'total steps':>14}")
    print(header)
    print("-" * len(header))
    for name, (before, after) in results.items():
        for split, stats in (("unfiltered", before), ("filtered", after)):
            print(f"{name:<14}{split:<12}{stats['students']:>12d}{stats['min']:>12d}"
                  f"{stats['max']:>12d}{stats['median']:>14.1f}{stats['total']:>14d}")
        #end for
    #end for
#end print_table


def main():
    args = parse_args()

    results = {}
    for name in args.datasets:
        print(f"Loading {name}...", flush=True)
        results[name] = DATASETS[name](args)
    #end for

    print_table(results, args.max_exposures)
#end main


def parse_args():
    parser = argparse.ArgumentParser(
        description="Report the number of students, the minimum/maximum/median trace length and the total "
                    "timesteps of each dataset, before and after dropping student traces with a "
                    "timestep exceeding --max-exposures exposures (EdNet and xktsim are unaffected).")
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS),
                        help="Datasets to report. Default: all of them.")
    parser.add_argument("--max-exposures", type=int, default=MAX_EXPOSURES,
                        help="Exposure threshold of the filter. Default: %(default)s")
    parser.add_argument("--assistments-data", default=os.path.join("data", "assistments", "skill_builder_data.csv"))
    parser.add_argument("--junyi-exercise-table", default=os.path.join("data", "junyi", "exercise_table.csv"))
    parser.add_argument("--junyi-problem-log", default=os.path.join("data", "junyi", "problem_log.csv"))
    parser.add_argument("--ednet-students", default=os.path.join("data", "ednet", "students.pkl"))
    parser.add_argument("--xktsim-quiz-ids", default=os.path.join("data", "xktsim", "quiz_ids_post.pkl"))
    return parser.parse_args()
#end parse_args


if __name__ == "__main__":
    main()
#end if
