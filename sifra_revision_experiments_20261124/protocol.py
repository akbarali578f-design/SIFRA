"""Frozen diagnostic protocol; no torch or server imports at planning time."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

VERSION = 'sifra-review-diagnostic-v1'
TEST_SOURCES = ('unused_train_test', 'unused_val_test')
_popcount = getattr(int, 'bit_count', lambda value: bin(value).count('1'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def make_jobs():
    jobs = []
    def add(family, role, seed, user=None, response='identity'):
        jobs.append(dict(id=f'{family}-{role}-s{seed}' + (f'-{user}' if user else '')
                         + (f'-{response}' if response != 'identity' else ''),
                         family=family, role=role, seed=seed, user=user,
                         response=response))
    for user in ('user-0017', 'user-0236', 'user-0350'):
        for seed in (7, 42, 123):
            add('encoded', 'test', seed, user)
    for response in ('round2', 'topk3', 'temperature2'):
        for seed in (7, 42, 123):
            add('adaptive', 'test', seed, 'user-0017', response)
    for offset, family in enumerate(('unencoded', 'outside_user', 'clean_supervised'), 1):
        for role, prefix in (('calibration', 1000), ('test', 2000)):
            for base_seed in (7, 42, 123):
                seed = offset * 10000 + prefix + base_seed
                user = f'outside-{seed}' if family == 'outside_user' else None
                add(family, role, seed, user)
    assert len(jobs) == 36 and len({j['id'] for j in jobs}) == 36
    return [dict(j, index=i) for i, j in enumerate(jobs)]


def validate_config(c):
    if c.get('version') != VERSION:
        raise ValueError('Protocol version mismatch')
    fixed = {'classes': 10, 'payload_bits': 40, 'bits_per_class': 4,
             'candidate_count': 1000, 'mix_strength': .20,
             'alpha': .001, 'minimum_trials': 30, 'minimum_score_gap': .03,
             'budget': 50000, 'epochs': 30, 'batch_size': 32,
             'lr': .1, 'momentum': .5, 'lr_step': 10, 'lr_gamma': .5,
             'weight_decay': 0., 'initialization': 'random',
             'dhash_radius': 4, 'selection_seed': 20261124,
             'calibration_samples': 1000, 'test_samples_per_source': 2000}
    for key, value in fixed.items():
        if c.get(key) != value:
            raise ValueError(f'{key} differs from frozen v1 protocol; make a new version instead')
    for key in ('root', 'victim_dir', 'raw_transferset', 'secret_file', 'output'):
        if not Path(c[key]).is_absolute():
            raise ValueError(f'{key} must be an absolute path')
    return c


def binomial_tail(k, n):
    if n < 0 or not 0 <= k <= n:
        raise ValueError('Invalid binomial counts')
    return sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)


def rank_slots(means, counts, codewords, users, alpha=.001, minimum=30, gap=.03):
    """Pure-Python equivalent of the original accept rule, after slot aggregation."""
    occupied = [i for i, count in enumerate(counts) if count > 0]
    if not occupied:
        return dict(accepted=False, user=None, rank_order=list(users), trials=0,
                    score=0., score_gap=0., p_value=1., agreements=0)
    rows = []
    for user, word in zip(users, codewords):
        signed = [means[i] * word[i] for i in occupied]
        k = sum(v > 0 for v in signed)
        rows.append((sum(signed)/len(signed), user, k, binomial_tail(k, len(signed))))
    # Stable input order matches the original verifier's deterministic tie rule.
    rows.sort(key=lambda row: row[0], reverse=True)
    best = rows[0]
    score_gap = best[0] - rows[1][0] if len(rows) > 1 else best[0] + 1
    accepted = len(occupied) >= minimum and best[0] > 0 and best[3] <= alpha/len(rows) \
        and score_gap >= gap
    return dict(accepted=accepted, user=best[1] if accepted else None,
                rank_order=[r[1] for r in rows], trials=len(occupied),
                score=best[0], score_gap=score_gap, p_value=best[3], agreements=best[2])


class HammingIndex:
    """BK tree for a declared 64-bit dHash screening rule, not semantic deduplication."""
    def __init__(self):
        self.root = None

    def add(self, value):
        if self.root is None:
            self.root = [value, {}]
            return
        node = self.root
        while True:
            distance = _popcount(value ^ node[0])
            if distance == 0:
                return
            if distance not in node[1]:
                node[1][distance] = [value, {}]
                return
            node = node[1][distance]

    def near(self, value, radius):
        todo = [self.root] if self.root is not None else []
        while todo:
            node = todo.pop()
            distance = _popcount(value ^ node[0])
            if distance <= radius:
                return True
            todo.extend(child for d, child in node[1].items()
                        if distance-radius <= d <= distance+radius)
        return False
