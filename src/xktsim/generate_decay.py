import torch
import os
import pickle
import torch.nn.functional as F

TRAIN_SAMPLES = 100
TIMESTEPS = 32

EXP_CHANCE = 0.25
REVIEW_CHANCE = 0.1

torch.manual_seed(42)

with open('data/CS1_Compendium/Adjacencies/required_short.pkl', 'rb') as f:
    REQUIRED = torch.tensor(pickle.load(f)).t()

with open('data/CS1_Compendium/Adjacencies/derived_short.pkl', 'rb') as f:
    DERIVED = torch.tensor(pickle.load(f))

# Keep only the first nonzero entry per row so each row maps to a single
# associated index, matching the one-to-one relation MIS_SPHERES relies on.
for row in range(DERIVED.shape[0]):
    nz = DERIVED[row].nonzero(as_tuple=True)[0]
    if len(nz) > 1:
        DERIVED[row, nz[1:]] = 0

sorter = REQUIRED.sum(dim = 1)
sorted_indices = sorter.argsort(stable = True)
REQUIRED = REQUIRED[sorted_indices][:, sorted_indices]
DERIVED = DERIVED[sorted_indices][:, sorted_indices]

seperator = (DERIVED.sum(dim = 1) > 0).int()

START_MIS = seperator.argmax().item()
END_MIS = seperator.shape[0] - torch.flip(seperator, dims = (0,)).argmax().item()

NUM_MIS = END_MIS - START_MIS
NUM_SPHERE = seperator.shape[0] - END_MIS

DERIVED = DERIVED[START_MIS:, START_MIS:]
REQUIRED = REQUIRED[START_MIS:, START_MIS:]

MIS_SPHERES = torch.argmax(DERIVED[:NUM_MIS, NUM_MIS:], dim = 1)
REQ_SPHERES = torch.nonzero(REQUIRED[NUM_MIS:, NUM_MIS:])
REQD_SPHERES = torch.nonzero(REQUIRED[NUM_MIS:, NUM_MIS:].t())

FORGET_TIMESTEPS = 3

FILE_EXTEND = "_decay"
PRETRAIN_DIST = False

# Decay matrix: D[t, t'] = (0.5)^floor((t - t') / FORGET_TIMESTEPS) for t > t', else 0.
# Each exposure from t' steps ago contributes (1/2)^k to the masked count at time t,
# where k = floor((t - t') / FORGET_TIMESTEPS).
_row = torch.arange(TIMESTEPS).unsqueeze(1)   # (T, 1)
_col = torch.arange(TIMESTEPS).unsqueeze(0)   # (1, T)
_diff = _row - _col                            # (T, T)
DECAY_MASK = (_diff > 0).float() * (0.5 ** (_diff.clamp(min=0) // FORGET_TIMESTEPS)).float()


def conditional_clamp(A, B):
    cum_A = A.cumsum(dim=1)
    B_out = B.clone()
    T = B.shape[1]

    running = torch.zeros_like(B.select(1, 0))

    for t in range(T):
        b_t = B_out.select(1, t).clone()
        candidate = running + b_t
        exceeded = candidate > cum_A.select(1, t)

        b_t[exceeded] = 0.0
        B_out.select(1, t).copy_(b_t)
        running = running + b_t

    return B_out


def generate_quiz_timesteps(center, n_samples):
    timesteps = center * torch.ones((n_samples,)).long()
    shifts_rand = torch.rand((n_samples,))
    shifts = torch.where(
        shifts_rand < 0.33,
        -1 * torch.ones((n_samples,)),
        torch.where(shifts_rand < 0.67, torch.zeros(n_samples,), torch.ones((n_samples,)))
    ).long()
    return timesteps + shifts

def propagate_required(x):
    # exposures[:, :, 0] = torch.clamp(exposures[:, :, 0] + exposures[:, :, 1], max=1)
    x = x.clone()
    x[:, :, REQ_SPHERES[:, 0]] = torch.clamp(x[:, :, REQ_SPHERES[:, 0]] + x[:, :, REQ_SPHERES[:, 1]], max = 1)
    return x

def generate_exposures(quiz_timesteps_list):
    third = NUM_SPHERE // 3

    t_idx = torch.arange(TIMESTEPS).view(1, TIMESTEPS)        # (1, T)
    qt1   = quiz_timesteps_list[1].view(TRAIN_SAMPLES, 1)     # (S, 1)
    qt3   = quiz_timesteps_list[3].view(TRAIN_SAMPLES, 1)     # (S, 1)

    # Per-sample, per-timestep region indicators: (S, T)
    in_first  = (t_idx < qt1).float()
    in_second = ((t_idx >= qt1) & (t_idx < qt3)).float()
    in_third  = (t_idx >= qt3).float()

    # Which sphere indices are allowed per region: (NUM_SPHERE,)
    s1 = torch.zeros(NUM_SPHERE); s1[:third]        = 1
    s2 = torch.zeros(NUM_SPHERE); s2[third:2*third] = 1
    s3 = torch.zeros(NUM_SPHERE); s3[2*third:]      = 1

    # Combine into a (S, T, NUM_SPHERE) mask via broadcasting
    sphere_mask = (
        in_first.unsqueeze(-1)  * s1 +
        in_second.unsqueeze(-1) * s2 +
        in_third.unsqueeze(-1)  * s3
    )

    # Spheres that already had a chance at exposure in an earlier section are
    # eligible for a lower-rate "review" exposure in later sections.
    review_mask = (
        in_second.unsqueeze(-1) * s1 +
        in_third.unsqueeze(-1)  * (s1 + s2)
    )

    exposures = (torch.rand((TRAIN_SAMPLES, TIMESTEPS, NUM_SPHERE)) <= EXP_CHANCE).float() * sphere_mask
    review_exposures = (torch.rand((TRAIN_SAMPLES, TIMESTEPS, NUM_SPHERE)) <= REVIEW_CHANCE).float() * review_mask
    exposures = exposures + review_exposures

    # Zero out quiz timesteps (each qt is a (S,) tensor)
    for qt in quiz_timesteps_list:
        exposures[torch.arange(TRAIN_SAMPLES), qt] = 0

    return exposures

def generate_feedback(quiz_timesteps_list):
    feedback = torch.zeros((TRAIN_SAMPLES, TIMESTEPS + 1, NUM_SPHERE)).float()
    for qt in quiz_timesteps_list:
        feedback[torch.arange(TRAIN_SAMPLES), qt + 1] = 1.0
    feedback = feedback[:, :TIMESTEPS]

    return feedback


def compute_masked_exposures(exposures, feedback):
    # Flat lower-triangular mask for no-exposure / seen tracking (unaffected by decay).
    flat_mask = torch.tril(torch.ones(TIMESTEPS, TIMESTEPS), diagonal=-1) \
                     .unsqueeze(0).expand(TRAIN_SAMPLES, -1, -1)

    decay_mask = DECAY_MASK.unsqueeze(0).expand(TRAIN_SAMPLES, -1, -1)

    masked_exposures = torch.bmm(decay_mask, exposures + feedback)

    masked_exposures_no_decay = torch.bmm(flat_mask, exposures + feedback)
    no_exp = (masked_exposures_no_decay == 0).long()
    seen = (masked_exposures_no_decay > 0).long()
    return masked_exposures, no_exp, seen


def compute_labels(masked_exposures, quarter, half, three_quarter):
    train_length = torch.arange(TRAIN_SAMPLES)

    sphere_label = torch.zeros_like(masked_exposures)
    sphere_label[:half] = (masked_exposures[train_length[:half]] >= 2).long()
    sphere_label[half:] = (masked_exposures[train_length[half:]] >= 3).long()

    mis_label = torch.zeros((TRAIN_SAMPLES, TIMESTEPS, NUM_MIS))
    mis_label[:quarter] = (
            (masked_exposures[:quarter, :, MIS_SPHERES] > 1).long()
            & (masked_exposures[:quarter, :, MIS_SPHERES] < 2).long()
    )
    mis_label[quarter:half] = (
        (masked_exposures[quarter:half, :, MIS_SPHERES] > 1.5).long()
        & (masked_exposures[quarter:half, :, MIS_SPHERES] < 2).long()
    )
    mis_label[half:three_quarter] = (
        (masked_exposures[half:three_quarter, :, MIS_SPHERES] > 1).long()
        & (masked_exposures[half:three_quarter, :, MIS_SPHERES] < 3).long()
    )
    mis_label[three_quarter:] = (
            (masked_exposures[three_quarter:, :, MIS_SPHERES] > 1.5).long()
            | (masked_exposures[three_quarter:, :, MIS_SPHERES] < 3).long()
    )

    labels = torch.concat((mis_label, sphere_label), dim=2)
    return sphere_label, mis_label, labels


def compute_displayed(masked_exposures, quiz_timesteps_list,
                      quarter, half, three_quarter):
    train_length = torch.arange(TRAIN_SAMPLES)

    displayed_sphere = torch.zeros_like(masked_exposures[:, :, :NUM_SPHERE])
    displayed_mis = torch.zeros((TRAIN_SAMPLES, TIMESTEPS, NUM_MIS)).float()

    q1_cond = lambda v: (v > 1).long() & (v < 2).long()
    q2_cond = lambda v: (v > 1.5).long() & (v < 2).long()
    q3_cond = lambda v: (v > 1).long() & (v < 3).long()
    q4_cond = lambda v: (v > 1.5).long() & (v < 3).long()

    for i, qt in enumerate(quiz_timesteps_list):
        if i < 2:
            spheres = torch.arange(NUM_SPHERE // 3)
        elif i < 4:
            spheres = torch.arange(NUM_SPHERE // 3) + NUM_SPHERE // 3
        else:
            spheres = torch.arange(NUM_SPHERE // 3) + 2 * NUM_SPHERE // 3

        mis_indices = (DERIVED.t())[torch.cat([spheres, (REQUIRED[NUM_MIS:, NUM_MIS:].t())[spheres].nonzero()[:, 1]]).unique() + NUM_MIS].nonzero()[:, 1].unique()

        # Displayed sphere mastery
        for s in spheres:
            displayed_sphere[train_length[:half], qt[:half], s] = (
                masked_exposures[train_length[:half], qt[:half], s] >= 2
            ).float()
            displayed_sphere[train_length[half:], qt[half:], s] = (
                masked_exposures[train_length[half:], qt[half:], s] >= 3
            ).float()

        # Displayed misconceptions
        for m in mis_indices:
            ms = MIS_SPHERES[m]
            vals_q1 = masked_exposures[train_length[:quarter], qt[:quarter], ms]
            displayed_mis[train_length[:quarter], qt[:quarter], m] = q1_cond(vals_q1).float()

            vals_q2 = masked_exposures[train_length[quarter:half], qt[quarter:half], ms]
            displayed_mis[train_length[quarter:half], qt[quarter:half], m] = q2_cond(vals_q2).float()

            vals_q3 = masked_exposures[train_length[half:three_quarter], qt[half:three_quarter], ms]
            displayed_mis[train_length[half:three_quarter], qt[half:three_quarter], m] = q3_cond(vals_q3).float()

            vals_q4 = masked_exposures[train_length[three_quarter:], qt[three_quarter:], ms]
            displayed_mis[train_length[three_quarter:], qt[three_quarter:], m] = q4_cond(vals_q4).float()

    return displayed_sphere, displayed_mis


def propagate_displayed(displayed_mis, displayed_sphere):
    displayed = torch.concat((displayed_mis, displayed_sphere), dim=2)
    req_pairs = REQUIRED.t().nonzero()
    propagated_displayed = displayed.clone()
    propagated_displayed[:, :, req_pairs[:, 0]] = torch.clamp(
        propagated_displayed[:, :, req_pairs[:, 0]] + propagated_displayed[:, :, req_pairs[:, 1]], max=1
    )
    return displayed, propagated_displayed


def propagate_forgetting(masked_exposures, displayed, labels, half):
    train_length = torch.arange(TRAIN_SAMPLES)

    mastered = torch.zeros_like(masked_exposures, dtype=torch.bool)
    mastered[:half] = masked_exposures[train_length[:half]] >= 2
    mastered[half:] = masked_exposures[train_length[half:]] >= 3

    s_prime_local = REQ_SPHERES[:, 1]
    s_prime = s_prime_local + NUM_MIS

    # "Truly" mastered means the sphere clears its own threshold AND every
    # (possibly multi-level) prerequisite is also truly mastered -- you can't
    # know a derived concept without knowing what it depends on. Relax to a
    # fixed point since prerequisite chains run several levels deep.
    effective = mastered.clone()
    pairs = REQ_SPHERES.tolist()
    for _ in range(len(pairs) + 1):
        changed = False
        for p, d in pairs:
            updated = effective[:, :, d] & effective[:, :, p]
            if not torch.equal(updated, effective[:, :, d]):
                changed = True
                effective[:, :, d] = updated
        if not changed:
            break

    not_mastered_pairs = ~effective[:, :, s_prime_local]
    displayed = displayed.clone()
    labels = labels.clone()
    displayed[:, :, s_prime] = torch.where(
        not_mastered_pairs, torch.zeros_like(displayed[:, :, s_prime]), displayed[:, :, s_prime]
    )
    labels[:, :, s_prime] = torch.where(
        not_mastered_pairs, torch.zeros_like(labels[:, :, s_prime]), labels[:, :, s_prime]
    )

    return displayed, labels


def compute_incompatible(displayed):
    # Misconception 0 is incompatible with sphere 0; misconception 1 with sphere 2
    incompatible_mis = displayed[:, :, MIS_SPHERES + NUM_MIS].clone()

    mis_indices = (DERIVED[:NUM_MIS, NUM_MIS:].t()).nonzero()
    incompatible_sphere = torch.zeros_like(displayed[:, :, NUM_MIS:])
    incompatible_sphere[:, :, mis_indices[:, 0]] += displayed[:, :, mis_indices[:, 1]]

    incompat = torch.concat((incompatible_mis, incompatible_sphere), dim=2)
    return incompatible_sphere, incompatible_mis, incompat

def compute_calc_weights(no_exp, seen, incompatible_sphere, incompatible_mis,
                         displayed_sphere, displayed_mis):
    # Mirrors compute_calc_labels override order to track source weights.
    # no_exp: 0.5, incompatible: 1.0, displayed: 1.0, seen: 1.0 (handled separately in loss)
    w_sphere = torch.ones(TRAIN_SAMPLES, TIMESTEPS, NUM_SPHERE)
    w_sphere = torch.where(no_exp > 0, 0.1 * torch.ones_like(w_sphere), w_sphere)
    w_sphere = torch.where(incompatible_sphere > 0, torch.ones_like(w_sphere), w_sphere)
    w_sphere = torch.where(displayed_sphere > 0, torch.ones_like(w_sphere), w_sphere)

    w_mis = torch.ones(TRAIN_SAMPLES, TIMESTEPS, NUM_MIS)
    w_mis = torch.where(no_exp[:, :, MIS_SPHERES] > 0, 0.25 * torch.ones_like(w_mis), w_mis)
    w_mis = torch.where(incompatible_mis > 0, torch.ones_like(w_mis), w_mis)
    w_mis = torch.where(displayed_mis > 0, torch.ones_like(w_mis), w_mis)

    return torch.concat((w_mis, w_sphere), dim=2)


def mask_true_labels(labels):
    mask = torch.rand(labels.shape) <= 0.50
    return torch.where(mask, labels, -1)

def compute_calc_labels(no_exp, seen, incompatible_sphere, incompatible_mis,
                        displayed_sphere, displayed_mis):
    calc_labels_sphere = -1 * torch.ones(TRAIN_SAMPLES, TIMESTEPS, 1)
    calc_labels_sphere = torch.where(no_exp > 0, 1 - no_exp, calc_labels_sphere)
    calc_labels_sphere = torch.where(incompatible_sphere > 0, 1 - incompatible_sphere, calc_labels_sphere)
    calc_labels_sphere = torch.where(displayed_sphere > 0, displayed_sphere, calc_labels_sphere)

    calc_labels_mis = -1 * torch.ones(TRAIN_SAMPLES, TIMESTEPS, 1)
    calc_labels_mis = torch.where(no_exp[:, :, MIS_SPHERES] > 0, 1 - no_exp[:, :, MIS_SPHERES], calc_labels_mis)
    calc_labels_mis = torch.where(incompatible_mis > 0, 1 - incompatible_mis, calc_labels_mis)
    calc_labels_mis = torch.where(displayed_mis > 0, displayed_mis, calc_labels_mis)

    calc_labels = torch.concat((calc_labels_mis, calc_labels_sphere), dim=2)
    return calc_labels

def verify_calc_labels(labels, calc_labels):
    valid = calc_labels != -1
    mismatch = valid & (calc_labels != labels)
    if mismatch.any():
        n, t, s = mismatch.nonzero()[0].tolist()
        raise Exception(
            f"calc_labels disagree with ground-truth labels at "
            f"{mismatch.sum().item()} of {valid.sum().item()} non-masked (-1) position(s); "
            f"first divergence at sample={n}, timestep={t}, label_index={s}: "
            f"calc_labels={calc_labels[n, t, s].item()} but labels={labels[n, t, s].item()}"
        )

def unmask_first(gt_labels, calc_labels, calc_weights, first_quiz):
    N, T, S = calc_labels.shape

    # ── 1. Build a (N, T) boolean mask: True where t < first_quiz[n] ──────────
    t_idx = torch.arange(T, device=calc_labels.device).unsqueeze(0)  # (1, T)
    boundary = first_quiz.unsqueeze(1)                                 # (N, 1)
    before_quiz = t_idx < boundary                                     # (N, T)

    # ── 2. Sample a Bernoulli mask with p=0.25 over the same shape ────────────
    coin = torch.bernoulli(
        torch.full((N, T), 0.1, device=calc_labels.device)
    ).bool()                                                            # (N, T)

    # ── 3. Replace only where BOTH conditions hold; expand S for gather ───────
    use_gt = coin.unsqueeze(-1).expand(N, T, S)

    return torch.where(use_gt, gt_labels, calc_labels), torch.where(use_gt, 1, calc_weights)

def time_since_last_one(x: torch.Tensor, fill=None) -> torch.Tensor:
    """
    x: (B, T, N) tensor of 0/1.
    Returns out (B, T, N) where out[i, t, j] = number of timesteps since
    sphere j was last 1 for example i. A 1 at the current timestep -> 0.

    Positions before the first 1 (no prior occurrence):
      fill is None  -> t + 1   (as if an implicit 1 sat at index -1)
      otherwise     -> the given fill value (e.g. a large int, or float('inf'))
    """
    B, T, N = x.shape
    t_idx = torch.arange(T, device=x.device).view(1, T, 1)          # (1, T, 1)
    neg1 = torch.full((), -1, dtype=t_idx.dtype, device=x.device)
    pos = torch.where(x.bool(), t_idx, neg1)                        # index of a 1, else -1
    last_one, _ = torch.cummax(pos, dim=1)                          # most recent 1 index <= t
    out = t_idx - last_one                                          # (B, T, N)

    if fill is not None:
        if isinstance(fill, float) and not torch.is_floating_point(out):
            out = out.float()
        out = out.masked_fill(last_one < 0, fill)
    return out

def build_inputs(exposures, feedback, displayed_mis, displayed_sphere,
                 propagated_exposures, propagated_displayed, propagated_feedback):
    half_hot = torch.concat(
        (torch.ones(int(0.5 * TRAIN_SAMPLES)),
         torch.zeros(int(0.5 * TRAIN_SAMPLES))),
        dim=0
    )
    rol = torch.stack((half_hot, 1 - half_hot), dim=1)
    rol_sphere = rol.unsqueeze(1).unsqueeze(2).expand(-1, TIMESTEPS, NUM_SPHERE, -1)
    rol_mis = rol.unsqueeze(1).unsqueeze(2).expand(-1, TIMESTEPS, NUM_MIS, -1)

    half_split_hot = torch.concat((
        torch.ones(int(0.25 * TRAIN_SAMPLES)),
        torch.zeros(int(0.25 * TRAIN_SAMPLES)),
        torch.ones(int(0.25 * TRAIN_SAMPLES)),
        torch.zeros(int(0.25 * TRAIN_SAMPLES)),
    ))
    cre_om = torch.stack((half_split_hot, 1 - half_split_hot), dim=1)
    cre_om_sphere = cre_om.unsqueeze(1).unsqueeze(2).expand(-1, TIMESTEPS, NUM_SPHERE, -1)
    cre_om_mis = cre_om.unsqueeze(1).unsqueeze(2).expand(-1, TIMESTEPS, NUM_MIS, -1)

    MIS_SPHERES_BACK = DERIVED.t()[NUM_MIS:, :NUM_MIS].nonzero()

    incom_displayed_sphere = torch.zeros(displayed_mis.shape[0], displayed_mis.shape[1], NUM_SPHERE).long()
    for (start, end) in MIS_SPHERES_BACK:
        incom_displayed_sphere[:, :, start] |= displayed_mis[:, :, end].long()

    incom_displayed_sphere = incom_displayed_sphere.float()
    incom_displayed_mis = displayed_sphere[:, :, MIS_SPHERES]

    sphere_input = torch.concat(
        (rol_sphere, cre_om_sphere, exposures.unsqueeze(3), feedback.unsqueeze(3),
         displayed_sphere.unsqueeze(3), incom_displayed_sphere.unsqueeze(3),
         propagated_exposures.unsqueeze(3), propagated_feedback.unsqueeze(3),
         propagated_displayed[:, :, NUM_MIS:].unsqueeze(3)
        ),
        dim=3
    )
    mis_input = torch.concat(
        (rol_mis, cre_om_mis,
         exposures[:, :, MIS_SPHERES].unsqueeze(3),
         feedback[:, :, MIS_SPHERES].unsqueeze(3),
         displayed_mis.unsqueeze(3),
         incom_displayed_mis.unsqueeze(3),
         propagated_exposures[:, :, MIS_SPHERES].unsqueeze(3),
         propagated_feedback[:, :, MIS_SPHERES].unsqueeze(3),
         propagated_displayed[:, :, :NUM_MIS].unsqueeze(3),
         ),
        dim=3
    )
    return sphere_input, mis_input


def save_data(data_stem, sphere_input, mis_input, labels, calc_labels,
              no_exp, seen, incompat, displayed, calc_weights, first_quiz):

    if PRETRAIN_DIST:
        calc_weights = torch.ones_like(calc_weights)
        calc_labels = mask_true_labels(labels)
    else:
        # calc_labels, calc_weights = unmask_first(labels, calc_labels, calc_weights, first_quiz)
        pass

    files = {
        "mis" + FILE_EXTEND + ".pkl": mis_input,
        "sphere" + FILE_EXTEND + ".pkl": sphere_input,
        "labels" + FILE_EXTEND + ".pkl": labels,
        "calc_labels" + FILE_EXTEND + ".pkl": calc_labels,
        "calc_weights" + FILE_EXTEND + ".pkl": calc_weights,
        "no_exp" + FILE_EXTEND + ".pkl": no_exp,
        "seen" + FILE_EXTEND + ".pkl": seen,
        "incompat" + FILE_EXTEND + ".pkl": incompat.long(),
        "displayed" + FILE_EXTEND + ".pkl": displayed.long(),
    }
    for name, tensor in files.items():
        with open(os.path.join(data_stem, name), "wb") as f:
            pickle.dump(tensor, f)

def main():
    quarter = int(0.25 * TRAIN_SAMPLES)
    half = int(0.5 * TRAIN_SAMPLES)
    three_quarter = int(0.75 * TRAIN_SAMPLES)

    quiz_timesteps_list = [generate_quiz_timesteps(c, TRAIN_SAMPLES) for c in [5, 10, 15, 20, 25, 30]]

    exposures_raw = generate_exposures(quiz_timesteps_list)
    feedback_raw = generate_feedback(quiz_timesteps_list)

    exposures = exposures_raw
    _propagated_exposures = propagate_required(exposures_raw)
    propagated_exposures = _propagated_exposures - exposures_raw
    feedback = feedback_raw
    _propagated_feedback = propagate_required(feedback_raw)
    propagated_feedback = _propagated_feedback - feedback_raw

    masked_exposures, no_exp, seen = compute_masked_exposures(_propagated_exposures, _propagated_feedback)

    # First 1/3 tested the first quiz, next 1/3 tested the second, ...
    split_boundary = NUM_SPHERE // 3
    first_quiz_per_sphere = torch.stack([quiz_timesteps_list[min(2 * (i // split_boundary), 4)] for i in range(NUM_SPHERE)], dim = 1)

    t_idx = torch.arange(TIMESTEPS).unsqueeze(0).unsqueeze(2)  # (1, T, 1)
    seen = seen * (t_idx <= first_quiz_per_sphere.unsqueeze(1)).long()

    sphere_label, mis_label, labels = compute_labels(masked_exposures, quarter, half, three_quarter)
    print("GT Labels produced.", flush=True)

    displayed_sphere, displayed_mis = compute_displayed(
        masked_exposures, quiz_timesteps_list,
        quarter, half, three_quarter
    )
    print("Displays calculated.", flush=True)

    displayed = torch.concat((displayed_mis, displayed_sphere), dim = 2)
    displayed, labels = propagate_forgetting(masked_exposures, displayed, labels, half)
    displayed_mis, displayed_sphere = torch.split(displayed, (NUM_MIS, NUM_SPHERE), dim = 2)

    displayed_raw, _propagated_displayed = propagate_displayed(displayed_mis, displayed_sphere)
    propagated_displayed = _propagated_displayed - displayed_raw
    displayed_mis, displayed_sphere = torch.split(displayed, (NUM_MIS, NUM_SPHERE), dim = 2)

    sphere_input, mis_input = build_inputs(exposures, feedback, displayed_mis, displayed_sphere,
                                           propagated_exposures, propagated_displayed, propagated_feedback)
    print("Input made.", flush=True)

    incompatible_sphere, incompatible_mis, incompat = compute_incompatible(displayed)

    calc_labels = compute_calc_labels(
        no_exp, seen, incompatible_sphere, incompatible_mis,
        displayed_sphere, displayed_mis
    )
    verify_calc_labels(labels, calc_labels)
    calc_weights = compute_calc_weights(
        no_exp, seen, incompatible_sphere, incompatible_mis,
        displayed_sphere, displayed_mis
    )
    print("Calc labels.", flush=True)

    # Shuffle all data
    perm = torch.randperm(TRAIN_SAMPLES)
    sphere_input = sphere_input[perm]
    mis_input = mis_input[perm]
    labels = labels[perm]
    displayed = displayed[perm]
    no_exp = no_exp[perm]
    incompat = incompat[perm]
    calc_labels = calc_labels[perm]
    calc_weights = calc_weights[perm]

    output_list = torch.concat(
        (mis_label.sum(dim=0) / TRAIN_SAMPLES, sphere_label.sum(dim=0) / TRAIN_SAMPLES),
        dim=1
    )

    print("[")
    for row in output_list:
        print("\t" + repr(row) + ",")
    print("]")

    # Extend no_exp with misconception sphere columns before saving
    no_exp = torch.concat((no_exp, no_exp[:, :, MIS_SPHERES]), dim=2)

    data_stem = os.path.join(os.getcwd(), "data", "xktsim")
    save_data(data_stem, sphere_input, mis_input, labels, calc_labels,
              no_exp, seen, incompat, displayed, calc_weights, quiz_timesteps_list[0])

    print("Finished.")


if __name__ == "__main__":
    main()
