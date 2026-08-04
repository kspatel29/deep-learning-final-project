#!/usr/bin/env python
"""IS THE GRID-HMM'S FILTER WIN REAL, OR IS THE HARNESS BROKEN?

The smoke showed M0_filt (the INCUMBENT'S OWN MODEL, solved exactly) at 7.2/11.0
RMSE where the incumbent PF scores 45.2/31.3 on the same two wells.  The brief's
sanity gate says the filtered output of M0 should be in the PF's BALLPARK.  It is
not.  Exactly one of these is true:

  H1  PARTICLE DEPLETION.  500 particles over a 2-D state and ~4500 steps with a
      sharp GR likelihood collapse onto one mode and never recover.  The grid
      carries 4001x61 = 244k deterministic states and cannot deplete.
      PREDICTION: raising n_particles must move the PF's filtered output TOWARD
      the grid's.  This is a monotone, falsifiable prediction.

  H2  HARNESS BUG (leak, or my "filter" is secretly using future data).
      PREDICTION: raising n_particles changes nothing; the PF stays at ~45.

This script runs the UNMODIFIED R.run_particle_filter at increasing n_particles
and compares its RAW FILTERED output (no beam, no hold, no projection -- so this
isolates INFERENCE from the downstream blending) against the truth.
"""
from __future__ import annotations
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/scripts'))
from tvt.io import load_dataset, data_root
from tvt import rogii_repro as R

WELLS = ['5f4d2a52', '81bf5923']


def rmse(a, b):
    e = np.asarray(a, float) - np.asarray(b, float)
    return float(np.sqrt(np.mean(e * e)))


def main():
    wells = load_dataset(data_root(), 'train')
    for wid in WELLS:
        wd = wells[wid]
        hw = wd.features.copy().reset_index(drop=True)
        tw = wd.typewell.copy()
        tvt_in = hw['TVT_input'].to_numpy(float)
        ev = np.flatnonzero(~np.isfinite(tvt_in))
        truth = np.asarray(wd.tvt_true, float)[ev]
        print('\n=== %s  n_ev=%d ===' % (wid, len(ev)), flush=True)
        print('  %-34s %9s %9s' % ('config', 'RMSE', 'secs'))
        for npart in (500, 2000, 8000, 32000, 128000):
            t = time.time()
            p, ll = R.run_particle_filter(hw, tw, n_particles=npart, seed=0)
            print('  %-34s %9.4f %9.1f'
                  % ('PF raw filtered N=%d seed0' % npart, rmse(p[ev], truth), time.time() - t),
                  flush=True)
        # the incumbent's actual seed-ensemble at N=500 (what ctrl is built from)
        t = time.time()
        pred_arr, liks = R.run_pf_seeds(hw, tw, n_particles=500, n_seeds=32)
        by = R.blend_pf_seeds(pred_arr, liks)
        for k in ('pf_scale_8', 'pf_mean'):
            print('  %-34s %9.4f %9.1f' % ('PF %s (32 seeds, N=500)' % k,
                  rmse(by[k][ev], truth), time.time() - t), flush=True)


if __name__ == '__main__':
    main()
