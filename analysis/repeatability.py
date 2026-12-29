"""Reproduce the same-key follow-up from anonymous paired outcomes (CPU only).

Run python repeatability.py next to the original supplement tables and repeat/.
The inputs are outcomes, not logits. Detection and misattribution totals are
checked at aggregate level only. No training, image, or model files are used.
"""
import csv
import itertools
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta, t

ROOT = Path(__file__).resolve().parent
DIR = ROOT / 'repeat'
B = ('U0', 'H0', 'G0', 'U1', 'H1', 'G1')  # also the deterministic tie order
A = ('U0', 'H0', 'G0', 'H1', 'G1')
C = ('clean', 'jpeg', 'resize', 'combined')
R = C[1:]
ORIGINAL = ('G1', 'G0', 'H1')
N = 4842
K = N // 3


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check(row, **values):
    for key, expected in values.items():
        actual = row[key]
        if isinstance(expected, (float, np.floating)):
            good = math.isclose(float(actual), expected, abs_tol=1e-9, rel_tol=0)
        else:
            good = actual == str(expected)
        require(good, f'{key}: expected {expected}, received {actual} in {row}')


class Tables:
    """Consume each published record once, with complete key coverage."""
    def __init__(self):
        self.rows = {}
        self.total = 0
        for table, columns in {
            'candidates': 's arm', 'selection': 's reference',
            'negatives': 'domain condition', 'counts': 's stratum arm condition',
            'quality': 's stratum arm', 'quality_pairs': 's stratum arm_a arm_b',
            'paired': 's stratum arm_a arm_b condition',
            'policy_pairs': 's stratum effect condition', 'effects': 's effect',
            'seed_spread': 'effect stratum'
        }.items():
            for row in read(DIR / (table + '.csv')):
                key = (table,) + tuple(row[c] for c in columns.split())
                require(key not in self.rows, f'Duplicate record {key}')
                self.rows[key] = row
        self.total = len(self.rows)

    def take(self, name, *keys):
        return self.rows.pop((name,) + tuple(map(str, keys)))


def quality(hits, n, p, l):
    clean90 = 10 * hits >= 9 * n
    good = p >= 30 and l <= .10
    return dict(psnr_db=p, lpips=l, clean90=clean90, clean95=20 * hits >= 19 * n,
                quality=good, eligible=clean90 and good)


def develop(tables, y, q):
    original = {r['arm']: r for r in read(ROOT / 'development_candidates.csv')}
    # Historical development and S0 replay are distinct evaluations.
    # Reconstruct the unique historical reference from its own published counts.
    reference = {}
    require(set(original) == set(B), 'Historical development candidates')
    for a, row in original.items():
        check(row, n=100)
        flags = quality(int(row['clean']), 100, float(row['psnr_db']), float(row['lpips']))
        if flags['eligible']:
            counts = [int(row[c]) for c in R]
            reference[a] = (sum(counts), *counts)
    for j, target in enumerate(('G1',) + ORIGINAL):
        require(all(reference[target][j] > v[j] for a, v in reference.items() if a != target),
                f'Historical choice {target} is not unique')
    choices, tops = [], []
    for s in range(3):
        scores = {}
        for j, a in enumerate(B):
            hits = y[s, :, j].sum(axis=0)
            fields = dict(zip(C, hits))
            flags = quality(hits[0], 100, *q[s, :, j].mean(axis=0))
            total = hits[1:].sum()
            check(tables.take('candidates', s, a), **fields, **flags, attack_total=total)
            if flags['eligible']:
                scores[a] = (total, *hits[1:])
        require(scores, f'S{s}: no eligible candidate')
        winners = []
        for j in range(4):
            best = max(v[j] for v in scores.values())
            winners.append(tuple(a for a in scores if scores[a][j] == best))
        tops.append(winners)
        chosen = tuple(w[0] for w in winners)
        choices.append(chosen)
        require(set(chosen) <= set(A), f'S{s}: missing selected test arm')
        print(f'S{s} B constant/JPEG/resize/combined, first wins ties:',
              ' '.join('/'.join(w) for w in winners))
        for ref in (['paper', 'S0'] if s else ['paper']):
            paper = ref == 'paper'
            target = ('G1',) + ORIGINAL if paper else choices[0]
            unique = all(len(w) == 1 for w in winners)
            ref_unique = paper or all(len(w) == 1 for w in tops[0])
            record = tables.take('selection', s, ref)
            check(record, available=True, all_unique=unique, reference_all_unique=ref_unique,
                  chosen_match=chosen == target, all_strict_match=unique and ref_unique and chosen == target,
                  all_in_tops=all(a in w for a, w in zip(target, winners)))
            for j, name in enumerate(('constant',) + R):
                strict = winners[j] == (target[j],) and (paper or len(tops[0][j]) == 1)
                check(record, **{name + '_winners': '/'.join(winners[j]),
                                 name + '_assigned': chosen[j], name + '_reference': target[j],
                                 name + '_strict_match': strict})
    return choices


def negatives(tables, counts):
    base = {(r['domain'], r['condition']): r for r in counts if r['kind'] == 'negative'}
    passed = {}
    alpha = .025 / 8
    for dom, n in [('generated', N), ('natural', 1783)]:
        for c in C:
            row = base[dom, c]
            d, false = int(row['detected']), int(row['false_accepted'])
            require(0 <= false <= d <= n, f'Negative margin {dom} {c}')
            upper = beta.ppf(1 - alpha, d + 1, n - d) if d < n else 1.
            passed[dom, c] = upper <= .01
            check(tables.take('negatives', dom, c), n=n, detected=d, false_accepted=false,
                  cp_upper=upper, alpha=alpha, passed=passed[dom, c])
    return passed


def paired(row, left, right):
    both = int((left * right).sum())
    a, b = int(left.sum()), int(right.sum())
    check(row, n=left.size, n11=both, n10=a - both, n01=b - both,
          n00=left.size - a - b + both, delta_n=a - b)


def margins(tables, s, y, q, groups, base):
    allowed = {}
    sums = np.zeros((len(A), len(C), 2), dtype=int)
    for label, ix in groups.items():
        n = len(ix)
        role = 'gate' if label == 'all' else 'descriptive'
        means = q[ix].mean(axis=0)
        hits = y[ix].sum(axis=0)
        good = {}
        for j, a in enumerate(A):
            count = hits[j, 0]
            flags = quality(count, n, *means[j])
            good[a] = flags['eligible']
            check(tables.take('quality', s, label, a), n=n, successes=count,
                  clean_rate=count / n, role=role, **flags)
            if label == 'all':
                allowed[a, a] = good[a]
            for h, c in enumerate(C):
                row = tables.take('counts', s, label, a, c)
                d, w = int(row['detected']), int(row['wrong'])
                require(0 <= w and hits[j, h] + w <= d <= n, f'Event margins {row}')
                sums[j, h] += np.array([d, w]) * (1 if label == 'all' else -1)
                check(row, n=n, recovered=hits[j, h], recovery_rate=hits[j, h] / n,
                      detection_rate=d / n, misattribution_rate=w / n)
                if s == 0:
                    check(base[label, a, c], n=n, recovered=hits[j, h], detected=d, misattributed=w)
        for i, j in itertools.combinations(range(len(A)), 2):
            a, b = A[i], A[j]
            gap = abs(hits[i, 0] - hits[j, 0])
            p, l = abs(means[i] - means[j])
            passed = good[a] and good[b] and 50 * gap <= n and p <= 1 and l <= .010
            row = tables.take('quality_pairs', s, label, a, b)
            check(row, n=n, abs_clean_pp=100 * gap / n, abs_psnr_db=p, abs_lpips=l,
                  within_limits=passed, role=role)
            require(bool(row['violations']) != passed, f'Pair flag {row}')
            if label == 'all':
                allowed[a, b] = allowed[b, a] = passed
            for h, c in enumerate(C):
                paired(tables.take('paired', s, label, a, b, c), y[ix, i, h], y[ix, j, h])
    require(not sums.any(), f'S{s}: stratum totals')
    return allowed


def contrasts(chosen):
    new = chosen[1:]
    g = ('G1',) * 3
    return {
        'J': (R[:1], ('H1',), ('H0',)),
        'R': (R[1:2], ('H1',), ('H0',)),
        'V': (R, ORIGINAL, g),
        'W': (R, ('H0',) * 3, ('U0',) * 3),
        'T': (R, ('G0',) * 3, ('H0',) * 3),
        'reselected_vs_new_constant': (R, new, (chosen[0],) * 3),
        'reselected_vs_G1': (R, new, g),
        'reselected_vs_original': (R, new, ORIGINAL)
    }


def interval(x, m, groups, changes, alpha):
    """x is the signed total per source over m routes. Use integer moments."""
    means, numerator = {}, 0
    for j in range(3):
        v = x[groups[str(j)]]
        total = int(v.sum())
        numerator += K * int(v @ v) - total ** 2
        means[f'key{j}_pp'] = 100 * total / (K * m)
    estimate = 100 * x.sum() / (N * m)
    se = 100 * math.sqrt(numerator / (K - 1)) / (N * m)
    bound = 100 * changes / m
    if not changes:
        method, half = 'identical_assignment', 0.
    elif numerator:
        method, half = 'stratified_t', t.ppf(1 - alpha / 2, K - 1) * se
    else:
        method = 'bounded_fallback'
        half = bound * math.sqrt(2 * math.log(2 / alpha) / N)
    return dict(estimate_pp=estimate, lower_pp=max(-bound, estimate - half),
                upper_pp=min(bound, estimate + half), confidence=1 - alpha, se_pp=se,
                method=method, df=K - 1 if method == 'stratified_t' else '', **means)


def estimate(tables, s, name, spec, y, groups, allowed, fpr, baseline):
    routes, left, right = spec
    m = len(routes)
    l, r = ('/'.join(arms) for arms in (left, right))
    a, b = (np.column_stack([y[:, A.index(arm), C.index(c)] for arm, c in zip(arms, routes)])
            for arms in (left, right))
    for label, ix in groups.items():
        for j, c in enumerate(routes):
            row = tables.take('policy_pairs', s, label, name, c)
            check(row, left=left[j], right=right[j])
            paired(row, a[ix, j], b[ix, j])
        pooled = tables.take('policy_pairs', s, label, name, 'pooled')
        check(pooled, left=l, right=r)
        paired(pooled, a[ix], b[ix])
    primary = name in ('J', 'R', 'V', 'W', 'T')
    n_changed = sum(i != j for i, j in zip(left, right))
    x = (a - b).sum(axis=1)
    ci = interval(x, m, groups, n_changed, .005 if primary else .05)
    passed = (all(allowed[p] for p in zip(left, right)) and
              all(v for (_, c), v in fpr.items() if c == 'clean' or c in routes))
    lo, hi = ci['lower_pp'], ci['upper_pp']
    gain = 'SUPPORT' if lo > 0 else 'EXCLUDED' if hi <= 0 else 'UNCERTAIN'
    row = tables.take('effects', s, name)
    check(row, routes='/'.join(routes), left=l, right=r, n_sources=N, n_opportunities=N * m,
          left_hits=a.sum(), right_hits=b.sum(), net=x.sum(), gate='PASS' if passed else 'HOLD',
          positive_gain=gain if passed else 'HOLD', **ci)
    require(bool(row['blocked']) != passed, f'Gate mismatch {name}')
    if s == 0 and primary:
        check(baseline[name], estimate_pp=ci['estimate_pp'], lower_pp=lo, upper_pp=hi,
              gate=row['gate'], se=ci['se_pp'] / 100)
    return 100 * x / m, (ci['estimate_pp'], lo, hi, passed)


def spread(tables, groups, vectors):
    for name, v in vectors.items():
        for label, ix in groups.items():
            x = np.array(v)[:, ix]
            means = x.mean(axis=1)
            check(tables.take('seed_spread', name, label), n_orders=3, n_sources=len(ix),
                  S0_pp=means[0], S1_pp=means[1], S2_pp=means[2],
                  S2_minus_S1_pp=(x[2] - x[1]).mean(), S1_minus_S0_pp=(x[1] - x[0]).mean(),
                  S2_minus_S0_pp=(x[2] - x[0]).mean(), mean_pp=means.mean(),
                  sample_sd_pp=means.std(ddof=1), sample_variance_pp2=means.var(ddof=1),
                  minimum_pp=means.min(), maximum_pp=means.max())


def report(s, results):
    require(all(v[3] for v in results.values()), f'S{s}: pooled gate failure')
    j, r, v = (results[n] for n in ('J', 'R', 'V'))
    print(f'S{s} FH1 (J lower > 5 and R upper < -5): {j[1] > 5 and r[2] < -5}; '
          f'FH2 (V lower > 0): {v[1] > 0}; V gain > 5 pp excluded: {v[2] <= 5}')
    for name in ('W', 'T'):
        _, lo, hi, _ = results[name]
        print(f'   FH3 {name}: positive supported {lo > 0}, inside (-5,5) pp {-5 < lo and hi < 5}')
    for name in ('V', 'reselected_vs_new_constant', 'reselected_vs_G1', 'reselected_vs_original'):
        point, lo, hi, _ = results[name]
        level = '99.5%' if name == 'V' else '95%'
        print(f'   {name}: {point:+.4f} pp, {level} CI [{lo:+.4f}, {hi:+.4f}]')


def main():
    with np.load(DIR / 'data.npz', allow_pickle=False) as data:
        y, q, by, bq, k = (data[key] for key in ('Y', 'quality', 'B_y', 'B_quality', 'k'))
    for values, n, a in [(y, N, 5), (by, 100, 6)]:
        require(values.shape == (3, n, a, 4) and np.isin(values, [0, 1]).all(), 'Binary data')
    for values, n, a in [(q, N, 5), (bq, 100, 6)]:
        require(values.shape == (3, n, a, 2) and np.isfinite(values).all(), 'Quality data')
    groups = {'all': np.arange(N), **{str(i): np.flatnonzero(k == i) for i in range(3)}}
    require(k.shape == (N,) and all(len(groups[str(i)]) == K for i in range(3)), 'Key strata')
    tables = Tables()
    choices = develop(tables, by.astype(np.int64), bq)
    counts = read(ROOT / 'counts.csv')
    base = {(r['stratum'], r['arm_a'], r['condition']): r for r in counts if r['kind'] == 'positive'}
    baseline = {r['effect']: r for r in read(ROOT / 'effects.csv')}
    fpr = negatives(tables, counts)
    vectors = {}
    for s in range(3):
        outcomes = y[s].astype(np.int64)  # signed subtraction
        allowed = margins(tables, s, outcomes, q[s], groups, base)
        results = {}
        for name, spec in contrasts(choices[s]).items():
            vector, results[name] = estimate(tables, s, name, spec, outcomes, groups,
                                             allowed, fpr, baseline)
            vectors.setdefault(name, []).append(vector)
        report(s, results)
    spread(tables, groups, vectors)
    require(not tables.rows, f'Unconsumed records: {list(tables.rows)[:3]}')
    print(f'PASS: {tables.total} records in 10 repeat tables, 18 development candidates, '
          '24 paired contrasts, 8 negative cells. Orders reuse the same sources and keys.')


if __name__ == '__main__':
    main()
