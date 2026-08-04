#!/usr/bin/env python
"""DUPLICATE-WELL INTEGRITY CHECK.

The brief states the 3 visible test/ wells are byte-identical COPIES of train
wells.  If ANY train well is a duplicate of another train well, then a
well-level train/eval split does NOT prevent leakage: the eval well's twin can
sit in the training fold.  Check the whole train split for duplicates BEFORE
training anything.

Fingerprint: (n_rows, MD span, rounded GR sum, rounded XY centroid).  Cheap and
collision-resistant enough to flag candidates, then confirm exactly.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
from tvt.io import load_dataset, data_root
from collections import defaultdict

def main():
    for split in ('train', 'test'):
        try:
            w = load_dataset(data_root(), split)
        except Exception as e:
            print('[%s] load failed %r' % (split, e)); continue
        print('[%s] %d wells' % (split, len(w)))

    tr = load_dataset(data_root(), 'train')
    te = load_dataset(data_root(), 'test')

    def fp(d):
        f = d.features
        gr = f['GR'].to_numpy(float)
        return (len(f), round(float(f['MD'].iloc[-1] - f['MD'].iloc[0]), 3),
                round(float(np.nansum(gr)), 2),
                round(float(np.nanmean(f['X'].to_numpy(float))), 2),
                round(float(np.nanmean(f['Y'].to_numpy(float))), 2))

    buckets = defaultdict(list)
    for wid, d in tr.items():
        buckets[fp(d)].append(('train', wid))
    for wid, d in te.items():
        buckets[fp(d)].append(('test', wid))

    dups = {k: v for k, v in buckets.items() if len(v) > 1}
    print('\n=== duplicate fingerprints: %d ===' % len(dups))
    n_tt = n_ttrain = 0
    for k, v in sorted(dups.items()):
        splits = [s for s, _ in v]
        kind = ('TEST<->TRAIN' if ('test' in splits and 'train' in splits)
                else 'TRAIN<->TRAIN *** LEAKAGE RISK ***' if splits.count('train') > 1
                else 'test<->test')
        if 'test' in splits and 'train' in splits:
            n_tt += 1
        if splits.count('train') > 1:
            n_ttrain += 1
        print('   %-34s %s' % (kind, v))
        # confirm exactly for the risky ones
        if splits.count('train') > 1:
            ids = [w for s, w in v if s == 'train']
            a = tr[ids[0]].features
            for b_id in ids[1:]:
                b = tr[b_id].features
                same = (a.shape == b.shape) and np.allclose(
                    a.to_numpy(float), b.to_numpy(float), equal_nan=True)
                print('        exact-equal %s vs %s: %s' % (ids[0], b_id, same))

    print('\n=== VERDICT ===')
    print('   test<->train duplicate pairs : %d  (expected: the 3 visible test wells)' % n_tt)
    print('   TRAIN<->TRAIN duplicate sets : %d  %s' % (n_ttrain,
          '<-- a well-level split is NOT sufficient; must group duplicates'
          if n_ttrain else '<-- OK: a well-level split is sufficient'))


if __name__ == '__main__':
    main()
