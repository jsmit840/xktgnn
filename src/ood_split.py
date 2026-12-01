import random

# The out-of-distribution student split shared by
# assistments/preprocess_assistments_ood.py, junyi/preprocess_junyi_ood.py and
# ednet/preprocess_ednet_ood.py. Plain Python, no torch/pandas: each caller
# reduces its dataset to the spheres every step quizzes (skills, topics and
# tags respectively) and turns the result into its own on-disk format.
#
# The split, of --num-students students, TRAIN_FRAC / VALID_FRAC / the rest:
#   * Held-out spheres are chosen rarest first (fewest students quizzing
#     them; ties in seeded random order) until enough students quiz one to
#     fill the test set. A sphere that would leave too few untouched
#     students for train/valid is skipped.
#   * The test students are the ones quizzing a held-out sphere, those with
#     the most held-out steps first (ties in seeded random order).
#   * Train and valid are the first untouched students in seeded random
#     order, cut contiguously, so they share one distribution. Neither quizzes
#     a held-out sphere.
#   * The unseen spheres are those the test students quiz that no train/valid
#     student does -- the held-out spheres plus any others the chosen
#     train/valid students happen to miss. A test step is unseen iff it
#     quizzes at least one of them.

SEED = 42
TRAIN_FRAC = 0.7
VALID_FRAC = 0.2


def split_sizes(num_students, train_frac=TRAIN_FRAC, valid_frac=VALID_FRAC):
    """(num_train, num_valid, num_test), rounded as select_and_split_students
    does."""
    num_train = int(train_frac * num_students)
    num_valid = int(valid_frac * num_students)
    return num_train, num_valid, num_students - num_train - num_valid
#end split_sizes


def step_spheres(step):
    """A step of choose_ood_split's `quizzed` -> its spheres: an int is a
    single sphere, anything else an iterable of them."""
    return (step,) if isinstance(step, int) else step
#end step_spheres


def choose_ood_split(quizzed, num_students, seed=SEED):
    """quizzed: dict student id -> list over the student's steps of the
    spheres quizzed there (step_spheres: an int, or an iterable that is empty
    where nothing is quizzed). Ids must be sortable.

    Returns a dict:
        train_ids, valid_ids, test_ids  lists of student ids
        held_out      sorted spheres no train/valid student quizzes, chosen
                      to make the test set
        unseen        sorted spheres test students quiz and no train/valid
                      student does (a superset of held_out)
        unseen_steps  dict test id -> list of bool per step, True iff the
                      step quizzes an unseen sphere
    Raises ValueError when the students in `quizzed` can't make the split."""
    num_train, num_valid, num_test = split_sizes(num_students)
    num_train_valid = num_train + num_valid
    if num_train <= 0 or num_valid <= 0 or num_test <= 0:
        raise ValueError(f"--num-students {num_students} is too small for a non-empty train/valid/test split.")
    #end if
    if num_students > len(quizzed):
        raise ValueError(f"--num-students {num_students} exceeds the {len(quizzed)} students available.")
    #end if

    rng = random.Random(seed)
    ids = sorted(quizzed)
    rng.shuffle(ids)
    position = {sid: i for i, sid in enumerate(ids)}

    students_of = {}
    for sid in ids:
        for step in quizzed[sid]:
            for sphere in step_spheres(step):
                students_of.setdefault(sphere, set()).add(sid)
            #end for
        #end for
    #end for
    spheres = sorted(students_of)
    rng.shuffle(spheres)
    # Stable, so equally rare spheres keep their shuffled order.
    spheres.sort(key=lambda sphere: len(students_of[sphere]))

    max_touched = len(ids) - num_train_valid
    held_out, touched = set(), set()
    for sphere in spheres:
        if len(touched) >= num_test:
            break
        #end if
        grown = touched | students_of[sphere]
        if len(grown) > max_touched:
            continue
        #end if
        held_out.add(sphere)
        touched = grown
    #end for
    if len(touched) < num_test:
        raise ValueError(
            f"No set of held-out spheres leaves {num_train_valid} train/valid students untouched while "
            f"{num_test} test students quiz one ({len(ids)} students available). Lower --num-students.")
    #end if

    def held_out_steps(sid):
        return sum(1 for step in quizzed[sid] if not held_out.isdisjoint(step_spheres(step)))
    #end held_out_steps

    test_ids = sorted(touched, key=lambda sid: (-held_out_steps(sid), position[sid]))[:num_test]
    train_valid = [sid for sid in ids if sid not in touched][:num_train_valid]
    train_ids, valid_ids = train_valid[:num_train], train_valid[num_train:]

    seen = set()
    for sid in train_valid:
        for step in quizzed[sid]:
            seen.update(step_spheres(step))
        #end for
    #end for
    unseen = set()
    unseen_steps = {}
    for sid in test_ids:
        flags = []
        for step in quizzed[sid]:
            new = [sphere for sphere in step_spheres(step) if sphere not in seen]
            unseen.update(new)
            flags.append(bool(new))
        #end for
        unseen_steps[sid] = flags
    #end for

    return {
        "train_ids": train_ids, "valid_ids": valid_ids, "test_ids": test_ids,
        "held_out": sorted(held_out), "unseen": sorted(unseen), "unseen_steps": unseen_steps,
    }
#end choose_ood_split


def print_ood_summary(split, quizzed, sphere_name):
    """What choose_ood_split chose, and how out-of-distribution the test set
    is. sphere_name: the dataset's word for a sphere, plural."""
    def quizzed_steps(ids):
        return sum(1 for sid in ids for step in quizzed[sid] if step_spheres(step))
    #end quizzed_steps

    flags = [flag for steps in split["unseen_steps"].values() for flag in steps]
    test_quizzed = quizzed_steps(split["test_ids"])
    print(f"{len(split['train_ids'])} train / {len(split['valid_ids'])} valid / {len(split['test_ids'])} test students")
    print(f"Quizzed steps: {quizzed_steps(split['train_ids'])} train / {quizzed_steps(split['valid_ids'])} valid / "
          f"{test_quizzed} test")
    print(f"{len(split['held_out'])} held-out {sphere_name}, {len(split['unseen'])} unseen by train/valid in all")
    print(f"Test steps on an unseen {sphere_name[:-1]}: {sum(flags)} of {test_quizzed} quizzed "
          f"({100 * sum(flags) / max(test_quizzed, 1):.2f}%)", flush=True)
#end print_ood_summary
