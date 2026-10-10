"""Reproduce exact count-message geometry, reset frequencies and hard pairs.

Run from the repository root:
    python experiments/run_message_geometry_study.py
    python experiments/run_message_geometry_study.py --verify --out-dir reports/message_geometry

Ordinary runs write outputs/message_geometry; recorded reports require an explicit --out-dir.
Verification recomputes every CSV/JSON table and compares LF-normalized text and hashes.
The figure is a presentation of those tables, not an additional experiment.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rrmbg.resource_chain import (  # noqa: E402
    ChainInstance, candidate_advantage, dominant_block_states,
    local_advantage_interval,
)
from rrmbg.message_geometry import (  # noqa: E402
    cut_reset_certificate, influence_bound, maxplus_product, nonlocal_pair,
    projective_diameter, transfer_tables, two_block_reset_witness,
)

SEED = 20261009
TOL = 1e-10
FAMILIES = {'uniform': (0., 1.), 'near_equal': (.95, 1.)}
SCENARIOS = {'pair': (.18, 0.), 'mixed': (.18, .35), 'strong': (.18, .8)}
LENGTHS = (33, 129, 513)
RADII = (0, 1, 2, 4, 8, 12)
TRIALS = 48
RESET_LENGTHS = (1, 2, 4, 8)
RESET_TRIALS = 256
PAIR_RADII = (0, 1, 2, 4, 8, 16, 32, 64, 127)
DEFAULT_OUTPUT = ROOT / 'outputs' / 'message_geometry'
SOURCES = ('rrmbg/resource_chain.py', 'rrmbg/message_geometry.py',
           'experiments/run_message_geometry_study.py')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def lf_bytes(data):
    """Canonicalize text newlines without changing UTF-8 content or whitespace."""
    return data.replace(b'\r\n', b'\n').replace(b'\r', b'\n')


def text_digest(data):
    return digest(lf_bytes(data))


def source_hashes():
    return {name: text_digest((ROOT / name).read_bytes()) for name in SOURCES}


def weights_for(stream, family_index, length, trial, shape):
    rng = np.random.default_rng(np.random.SeedSequence(
        [SEED, stream, family_index, length, trial]))
    lo, hi = tuple(FAMILIES.values())[family_index]
    return rng.uniform(lo, hi, shape)


def wilson(successes, n):
    if n == 0:
        return (None, None)
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0., centre - half), min(1., centre + half)


def csv_bytes(rows):
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    for row in rows:
        converted = {}
        for key, value in row.items():
            if value is None:
                converted[key] = ''
            elif isinstance(value, (float, np.floating)):
                converted[key] = format(float(value), '.17g')
            elif isinstance(value, (bool, np.bool_)):
                converted[key] = int(value)
            else:
                converted[key] = value
        writer.writerow(converted)
    return output.getvalue().encode('utf-8')


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + '\n').encode('utf-8')


def fraction_fields(rows, names):
    result = {}
    for name in names:
        count = sum(int(row[name]) for row in rows)
        low, high = wilson(count, len(rows))
        result.update({name + '_count': count, name + '_fraction': count / len(rows),
                       name + '_wilson95_low': low, name + '_wilson95_high': high})
    return result


def geometry_rows():
    rows = []
    for fi, family in enumerate(FAMILIES):
        for length in LENGTHS:
            root = length // 2
            for trial in range(TRIALS):
                weights = weights_for(0, fi, length, trial, (length, 2, 3))
                weight_hash = digest(weights.astype('<f8').tobytes())
                user, option = trial % 2, 1 + (trial // 2) % 3
                for scenario, (eta, lam) in SCENARIOS.items():
                    instance = ChainInstance(weights, eta, lam, 2)
                    exact = candidate_advantage(instance, root, user, option)
                    # Only observed blocks can establish the two single-block barriers.
                    observed = ChainInstance(weights[root-max(RADII):root+max(RADII)+1],
                                             eta, lam, 2)
                    states = dominant_block_states(observed)
                    centre = max(RADII)
                    previous = (-np.inf, np.inf, np.inf, np.inf)
                    for radius in RADII:
                        lo, hi = local_advantage_interval(instance, root, user, option, radius)
                        left, right = influence_bound(instance, root, radius)
                        width = hi - lo
                        sign = lo > TOL or hi < -TOL
                        zero = abs(width) <= TOL
                        zero_profiles = left <= TOL and right <= TOL
                        double = (any(s is not None for s in states[centre-radius:centre])
                                  and any(s is not None for s in states[centre+1:centre+radius+1]))
                        assert lo <= exact + TOL and exact <= hi + TOL
                        assert lo >= previous[0] - TOL and hi <= previous[1] + TOL
                        assert width <= left + right + TOL
                        assert left <= previous[2] + TOL and right <= previous[3] + TOL
                        assert not double or zero
                        assert not zero_profiles or zero
                        if sign:
                            assert (lo > TOL and exact > 0) or (hi < -TOL and exact < 0)
                        previous = (lo, hi, left, right)
                        rows.append(dict(family=family, blocks=length, trial=trial,
                                         weights_sha256=weight_hash, scenario=scenario,
                                         eta=eta, lam=lam, threshold=2, root=root,
                                         user=user, option=option, radius=radius,
                                         exact_advantage=exact, lower=lo, upper=hi,
                                         width=width, midpoint_error=abs((lo+hi)/2-exact),
                                         left_diameter=left, right_diameter=right,
                                         sum_diameter=left+right, sign_certificate=sign,
                                         zero_width=zero, zero_both_profiles=zero_profiles,
                                         two_single_dominant_blocks=double))
            print(f'Geometry: {family}, B={length}, {TRIALS} paired trials complete', flush=True)
    return rows


def geometry_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['family'], row['blocks'], row['scenario'], row['radius'])].append(row)
    result = []
    flags = ('sign_certificate', 'zero_width', 'zero_both_profiles',
             'two_single_dominant_blocks')
    for (family, length, scenario, radius), sample in grouped.items():
        errors = np.array([r['midpoint_error'] for r in sample])
        zero_rows = [r for r in sample if r['zero_width']]
        explained = sum(int(r['zero_both_profiles']) for r in zero_rows)
        low, high = wilson(explained, len(zero_rows))
        row = dict(family=family, blocks=length, scenario=scenario, radius=radius,
                   trials=len(sample), mean_width=np.mean([r['width'] for r in sample]),
                   mean_sum_diameter=np.mean([r['sum_diameter'] for r in sample]),
                   mean_midpoint_error=np.mean(errors),
                   midpoint_error_standard_error=np.std(errors, ddof=1)/np.sqrt(len(sample)),
                   p95_midpoint_error=np.quantile(errors, .95),
                   zero_width_denominator=len(zero_rows),
                   profiles_explain_zero_count=explained,
                   profiles_explain_zero_fraction=(explained/len(zero_rows) if zero_rows else None),
                   profiles_explain_zero_wilson95_low=low,
                   profiles_explain_zero_wilson95_high=high)
        row.update(fraction_fields(sample, flags))
        result.append(row)
    return result


def reset_rows():
    rows = []
    for fi, family in enumerate(FAMILIES):
        for length in RESET_LENGTHS:
            for trial in range(RESET_TRIALS):
                weights = weights_for(1, fi, length, trial, (length, 2, 3))
                weight_hash = digest(weights.astype('<f8').tobytes())
                for scenario, (eta, lam) in SCENARIOS.items():
                    instance = ChainInstance(weights, eta, lam, 2)
                    counts = np.arange(3)
                    edge = -instance.penalty(counts[:, None]+counts[None, :])
                    tables = transfer_tables(instance)
                    profile = tables[0].copy()
                    for matrix in tables[1:]:
                        profile = maxplus_product(profile, matrix)
                    profile = maxplus_product(profile, edge)
                    delta = projective_diameter(profile)
                    rows.append(dict(family=family, blocks=length, trial=trial,
                                     weights_sha256=weight_hash, scenario=scenario,
                                     eta=eta, lam=lam, profile_diameter=delta,
                                     any_dominant_state=any(s is not None for s in
                                                           dominant_block_states(instance)),
                                     rank_one_numerical=delta <= TOL))
            print(f'Resets: {family}, h={length}, {RESET_TRIALS} paired trials complete', flush=True)
    return rows


def reset_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['family'], row['blocks'], row['scenario'])].append(row)
    result = []
    for (family, length, scenario), sample in grouped.items():
        result.append(dict(family=family, blocks=length, scenario=scenario,
                           trials=len(sample),
                           mean_profile_diameter=np.mean([r['profile_diameter'] for r in sample]),
                           **fraction_fields(sample, ('any_dominant_state', 'rank_one_numerical'))))
    return result


def nonlocal_rows():
    rows = []
    for radius in PAIR_RADII:
        high, low = nonlocal_pair(radius)
        root = radius + 1
        eps = .05/(4*(2*radius+1))
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 2, radius]))
        perturbation = rng.uniform(-eps, eps, high.n_blocks)
        perturbation[[0, -1]] = 0
        for mode in ('exact', 'common_perturbation'):
            pair = (high, low)
            if mode == 'common_perturbation':
                changed = []
                for instance in pair:
                    weights = instance.weights.copy()
                    weights[:, 1, 2] += perturbation
                    changed.append(ChainInstance(weights, instance.eta, instance.lam,
                                                  instance.threshold))
                pair = tuple(changed)
            same = np.array_equal(pair[0].weights[1:-1], pair[1].weights[1:-1])
            assert same and pair[0].weights.shape == pair[1].weights.shape
            advantages = [candidate_advantage(x, root, 1, 3) for x in pair]
            gap = abs(advantages[0]-advantages[1])
            assert abs(gap-.1) <= TOL and advantages[0]*advantages[1] < 0
            common_offset = sum(advantages)/2
            if mode == 'exact':
                assert abs(advantages[0]-(-1)**(radius+1)*.05) <= TOL
            else:
                assert abs(common_offset) <= (2*radius+1)*eps+TOL
            for label, instance, value in zip(('high_tail', 'low_tail'), pair, advantages):
                lo, hi = local_advantage_interval(instance, root, 1, 3, radius)
                rows.append(dict(mode=mode, radius=radius, blocks=instance.n_blocks,
                                 tail=label, root=root, eta=instance.eta, lam=instance.lam,
                                 threshold=instance.threshold, coupling=.2, delta=.05,
                                 epsilon=(eps if mode == 'common_perturbation' else 0.),
                                 same_local_window=same, exact_advantage=value,
                                 advantage_gap=gap, common_offset=common_offset,
                                 lower=lo, upper=hi, width=hi-lo,
                                 minimax_estimation_lower_bound=gap/2,
                                 deterministic_decision_regret_lower_bound=min(abs(d) for d in advantages)))
    return rows


def witness_data():
    instance = two_block_reset_witness()
    counts = np.arange(3)
    edge = -instance.penalty(counts[:, None]+counts[None, :])
    tables = transfer_tables(instance)
    singles = [maxplus_product(table, edge) for table in tables]
    joint = maxplus_product(maxplus_product(tables[0], tables[1]), edge)
    cut, margin, diameter = cut_reset_certificate(instance, 1)
    assert cut == 1 and abs(margin-.28) <= TOL and diameter <= TOL
    assert all(abs(projective_diameter(p)-.44) <= TOL for p in singles)
    assert all(s is None for s in dominant_block_states(instance))
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 3]))
    margins, single_diameters = [], []
    for _ in range(128):
        perturbed = ChainInstance(instance.weights+rng.uniform(-.03, .03, (2, 2, 3)),
                                  instance.eta, instance.lam, instance.threshold)
        state, perturbed_margin, perturbed_delta = cut_reset_certificate(perturbed, 1)
        assert state == 1 and perturbed_margin >= .04-TOL and perturbed_delta <= TOL
        margins.append(perturbed_margin)
        for matrix in transfer_tables(perturbed):
            d = projective_diameter(maxplus_product(matrix, edge))
            assert d >= .20-TOL
            single_diameters.append(d)
    return dict(eta=instance.eta, lam=instance.lam, threshold=instance.threshold,
                weights=instance.weights.tolist(), transfer_tables=tables.tolist(),
                edge_cost=edge.tolist(), single_profiles=[p.tolist() for p in singles],
                single_profile_diameters=[projective_diameter(p) for p in singles],
                joint_profile=joint.tolist(), joint_profile_diameter=diameter,
                fixed_cut_count=cut, cut_margin=margin,
                has_single_dominant_block=False,
                uniform_box_half_width=.03, uniform_box_dimension=12,
                uniform_box_probability=(.06**12),
                theoretical_margin_lower_bound=.28-8*.03,
                theoretical_single_diameter_lower_bound=.44-8*.03,
                perturbation_trials=128, sampled_min_cut_margin=min(margins),
                sampled_min_single_diameter=min(single_diameters),
                note='Box probability assumes independent Uniform[0,1] rewards; '
                     'this sufficient event is not the empirical reset frequency.')


def make_plot(summary, pair_rows, output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator, NullFormatter
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.7))
    colours = {'uniform': '#007f86', 'near_equal': '#d27732'}
    labels = {'uniform': 'U(0,1)', 'near_equal': 'U(.95,1)'}
    for family in FAMILIES:
        subset = [r for r in summary if r['family'] == family and
                  r['blocks'] == 129 and r['scenario'] == 'mixed']
        axes[0, 0].plot([r['radius'] for r in subset],
                        [r['sign_certificate_fraction'] for r in subset],
                        '-o', color=colours[family], label=labels[family])
    axes[0, 0].set(title='Same size: reward distribution changes locality',
                   xlabel='Observed block radius K', ylabel='Certified root decisions / 48',
                   ylim=(-.03, 1.05))
    axes[0, 0].text(.02, .04, 'B=129; eta=.18, lambda=.35',
                    transform=axes[0, 0].transAxes, fontsize=9)
    axes[0, 0].legend(loc='lower right')
    for family in FAMILIES:
        subset = [r for r in summary if r['family'] == family and
                  r['radius'] == 2 and r['scenario'] == 'mixed']
        axes[0, 1].errorbar([r['blocks'] for r in subset],
                           [r['mean_midpoint_error'] for r in subset],
                           yerr=[r['midpoint_error_standard_error'] for r in subset],
                           fmt='-o', capsize=4, color=colours[family], label=labels[family])
    axes[0, 1].set(title='Same radius: compare short and long chains',
                   xlabel='Total blocks B (log scale)', ylabel='Mean root advantage error',
                   xscale='log', xticks=list(LENGTHS), xticklabels=list(LENGTHS))
    axes[0, 1].xaxis.set_minor_locator(NullLocator())
    axes[0, 1].xaxis.set_minor_formatter(NullFormatter())
    axes[0, 1].text(.03, .96, 'K=2; eta=.18, lambda=.35\nError bars: one standard error',
                    transform=axes[0, 1].transAxes, va='top', fontsize=9)
    axes[0, 1].legend(loc='upper right')
    groups = [(family, scenario) for family in FAMILIES for scenario in SCENARIOS]
    flags = [('zero_width_fraction', 'Zero root width', '#454d57'),
             ('zero_both_profiles_fraction', 'Both profiles reset', '#007f86'),
             ('two_single_dominant_blocks_fraction', 'Two single-block barriers', '#d27732')]
    for offset, (field, label, colour) in enumerate(flags):
        values = [next(r[field] for r in summary if r['family'] == f and
                       r['scenario'] == s and r['blocks'] == 129 and r['radius'] == 2)
                  for f, s in groups]
        axes[1, 0].bar(np.arange(len(groups))+(offset-1)*.23, values,
                       width=.22, label=label, color=colour)
    axes[1, 0].set(title='Which mechanisms explain cancellation?',
                   ylabel='Fraction of 48 trials', ylim=(0, 1.07),
                   xticks=np.arange(len(groups)),
                   xticklabels=[labels[f]+'\n'+s for f, s in groups])
    axes[1, 0].text(.02, .95, 'B=129; K=2', transform=axes[1, 0].transAxes, fontsize=9)
    axes[1, 0].legend(loc='upper right', fontsize=8)
    hard = [r for r in pair_rows if r['mode'] == 'exact' and r['tail'] == 'high_tail']
    easy = [r for r in summary if r['family'] == 'uniform' and r['scenario'] == 'mixed'
            and r['blocks'] == 513]
    axes[1, 1].plot([r['radius'] for r in hard],
                    [r['minimax_estimation_lower_bound'] for r in hard],
                    '-o', color='#7b477f', label='Constructed pair: worst-case lower bound')
    axes[1, 1].plot([r['radius'] for r in easy],
                    [r['mean_midpoint_error'] for r in easy],
                    '-o', color='#007f86', label='Independent U(0,1): sample mean error')
    axes[1, 1].set(title='Worst case and random cases have different assumptions',
                   xlabel='Observed block radius K', ylabel='Root advantage error',
                   xscale='symlog', xlim=(-.1, 140))
    axes[1, 1].text(.03, .95,
                    'Constructed: B=2K+3, eta=0, lambda=.2\n'
                    'Random: B=513, eta=.18, lambda=.35',
                    transform=axes[1, 1].transAxes, va='top', fontsize=8.5)
    axes[1, 1].legend(loc='center right', fontsize=8)
    fig.suptitle('Resource-count messages: what propagates, what cancels', fontsize=16)
    fig.text(.5, .014,
             'q=2, threshold=2. Exact dynamic programs in floating point; numerical zero tolerance 1e-10.\n'
             'Within each random trial, penalty scenarios share weights. Frequencies are estimates, not theorem probabilities.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .95), h_pad=2.4, w_pad=2)
    fig.savefig(output_dir / 'message_geometry.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUTPUT,
                        help='Output directory; relative paths are resolved from the repository root.')
    args = parser.parse_args()
    output_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    initial_sources = source_hashes()
    windows = geometry_rows()
    summary = geometry_summary(windows)
    resets = reset_rows()
    reset_stats = reset_summary(resets)
    pairs = nonlocal_rows()
    witness = witness_data()
    assert source_hashes() == initial_sources, 'Sources changed during the experiment'
    payloads = {
        'geometry_windows.csv': csv_bytes(windows),
        'geometry_summary.csv': csv_bytes(summary),
        'reset_segments.csv': csv_bytes(resets),
        'reset_summary.csv': csv_bytes(reset_stats),
        'nonlocal_pairs.csv': csv_bytes(pairs),
        'two_block_witness.json': json_bytes(witness),
    }
    protocol = dict(seed=SEED, numerical_tolerance=TOL,
                    families=FAMILIES, scenarios=SCENARIOS, lengths=LENGTHS,
                    radii=RADII, trials_per_family_length=TRIALS,
                    root_selection='central block; user=trial%2; option=1+(trial//2)%3',
                    pairing='Same family/length/trial weights across all penalty scenarios. '
                            'Lengths, families and main/reset streams are independent.',
                    reset_lengths=RESET_LENGTHS, reset_trials=RESET_TRIALS,
                    reset_profile='T_1 maxplus ... maxplus T_h maxplus E; E(a,b)=-phi(a+b)',
                    main_statistic='Each main cell has six fixed root-action strata with eight '
                                   'independent trials each. Pooled Wilson intervals are descriptive '
                                   'binomial approximations, not rigorous iid-common-p 95% intervals; '
                                   'do not use them for inferential conclusions.',
                    reset_statistic='Each fixed family/length/scenario cell contains 256 iid trials. '
                                    'Wilson 95% intervals are pointwise binomial approximations, '
                                    'not simultaneous bounds or theorem probabilities.',
                    nonlocal_radii=PAIR_RADII,
                    nonlocal_scope='Deterministic q2 soft-penalty construction, separate from iid random families.',
                    floating_point_scope='No outward rounding; zero/rank-one labels use tolerance, '
                                         'and numerical checks are not formal interval certificates.',
                    checks=['exact advantage containment', 'nested root envelopes',
                            'width <= left diameter + right diameter',
                            'both diameters nonincreasing with radius',
                            'two single-block barriers imply zero root width',
                            'two zero profiles imply zero root width',
                            'same observed nonlocal windows and exact advantage gap',
                            'strict two-block cut and perturbation-box checks'])
    manifest = dict(protocol=protocol, source_sha256_lf=initial_sources,
                    hashing='SHA-256 of UTF-8 text after CRLF and bare CR are normalized to LF; '
                            'used for all source and CSV/JSON table hashes and text comparisons. '
                            'Per-trial weights_sha256 instead hashes raw little-endian float64 arrays.',
                    environment=dict(python=platform.python_version(), numpy=np.__version__),
                    table_sha256_lf={name: text_digest(data) for name, data in payloads.items()},
                    row_counts=dict(geometry_windows=len(windows), geometry_summary=len(summary),
                                    reset_segments=len(resets), reset_summary=len(reset_stats),
                                    nonlocal_pairs=len(pairs)),
                    figure='message_geometry.png',
                    figure_note='Derived visualization; --verify recomputes tables, not rendered pixels.')
    if args.verify:
        recorded = json.loads((output_dir / 'manifest.json').read_text(encoding='utf-8'))
        assert recorded == json.loads(json_bytes(manifest)), 'Manifest/source/protocol mismatch'
        for name, data in payloads.items():
            recorded_data = (output_dir / name).read_bytes()
            assert text_digest(recorded_data) == recorded['table_sha256_lf'][name], name+' recorded hash mismatch'
            assert lf_bytes(data) == lf_bytes(recorded_data), name+' differs from exact recomputation'
        print('VERIFIED: all tables reproduced after LF normalization; source and table hashes match.', flush=True)
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, data in payloads.items():
            (output_dir / name).write_bytes(data)
        (output_dir / 'manifest.json').write_bytes(json_bytes(manifest))
        make_plot(summary, pairs, output_dir)
        print(json.dumps(manifest['row_counts'], sort_keys=True), flush=True)
        print(f'Saved tables, witness, manifest and figure in {output_dir}.', flush=True)


if __name__ == '__main__':
    main()
