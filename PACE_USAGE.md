# PACE Usage Playbook (ROGII project)

How to drive the PACE-ICE cluster the way this project has been running it. The
**run/capture discipline** (Part 3) is the part that actually matters — most agents
fail on it, not on the SSH setup.

---

## 0. Prerequisites (human, one-time / per-session)
- **GaTech GlobalProtect VPN must be UP** on the local machine. `login-ice.pace.gatech.edu`
  is unreachable without it (SSH will just time out). This is the ONE unavoidable
  human dependency — an agent cannot bring the VPN up.
- **Passwordless SSH is already configured** (this machine's `~/.ssh/id_rsa` is in PACE
  `~/.ssh/authorized_keys`). Test: `ssh -o BatchMode=yes kpatel3009@login-ice.pace.gatech.edu hostname`.
  If that returns a hostname with no password prompt, you're good.

## 1. Connect + activate the environment
Every remote command runs over SSH. To get the Python env in any remote shell:
```bash
module load anaconda3/2023.03
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env      # Python 3.11, numpy/scipy/pandas/sklearn/torch(cu121)
```

## 2. Where everything lives
- **Scratch root** (300 GB, use this — home is only 15 GB): `~/scratch` → `/storage/ice1/4/7/kpatel3009`
- **Data**: `~/scratch/rogii/data/` — `train/` (773 wells `<id>__horizontal_well.csv` + `<id>__typewell.csv`), `test/` (3 wells), `sample_submission.csv`
- **Repo**: `~/scratch/rogii/tvt-project/` (the `tvt` package + `scripts/`)
- **Artifacts / results**: `~/scratch/rogii/repro/` (`.npz` predictions, `.out` job logs)
- **Env**: `~/scratch/rogii/env`  |  conda pkgs + pip cache pinned to `~/scratch/` (protects the home quota)

---

## 3. THE RUN/CAPTURE DISCIPLINE (read this twice)

**Golden rule: the orchestrator owns long runs. Sub-agents write code and run only fast
synchronous checks.** Every sub-agent that launched a multi-minute job and then "waited
for it to finish" STALLED (it expected an async resume that never fires). Do not do this.

### 3a. Fast things (< ~2 min): run synchronously, read stdout inline
Tests, single-well checks, small in-memory analysis. Just run over SSH and read the output.

### 3b. Long things (full-773 runs, training): sbatch, then POLL IT YOURSELF to completion
Submit a batch job, then poll `squeue` in the SAME turn until it's gone, then read the
`.out`. Never end your turn expecting to be "resumed" when the job finishes.
```bash
JID=<jobid>
empty=0
for i in $(seq 1 200); do
  s=$(squeue -j $JID -h -o %T 2>/dev/null)
  if [ -z "$s" ]; then empty=$((empty+1)); else empty=0; fi
  if [ $empty -ge 2 ]; then break; fi     # require 2 consecutive empties (see gotcha 5c)
  sleep 20
done
cat ~/scratch/rogii/<name>_${JID}.out
```

### 3c. Output buffering WILL eat your logs — two fixes, both required
- In the sbatch script, write **directly to the `#SBATCH -o` file**. Do **NOT** pipe the
  Python through `| tail` — `tail` only emits when the pipe closes, so if SLURM kills the
  job (walltime/OOM) you lose ALL output.
- Set `export PYTHONUNBUFFERED=1` and run `python -u` so prints flush live (you can then
  `tail -f` the `.out` mid-run).

### 3d. CPU vs GPU
- Most of this project is **CPU** (particle filter, grid-HMM, feature extraction). Request
  many cores and parallelize across wells with `multiprocessing`/`joblib`.
- **GPU only** for the DL models (`--gres=gpu:V100:1`). V100s allocate fast; A100s are
  scarcer. Never run compute on the **login node** — always sbatch or salloc.

---

## 4. SLURM job templates (submit with a literal heredoc — see gotcha 5a)

**CPU job** (full-773 eval, ~15–60 min):
```bash
#!/bin/bash
#SBATCH -J myjob
#SBATCH -N 1 -c 24 --mem 64G -t 01:30:00
#SBATCH -o /home/hice1/kpatel3009/scratch/rogii/myjob_%j.out
module load anaconda3/2023.03
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/rogii/env
cd ~/scratch/rogii/tvt-project
export ROGII_DATA_ROOT=/home/hice1/kpatel3009/scratch/rogii/data
export PYTHONUNBUFFERED=1
echo START $(date)
python -u scripts/<script>.py <args>
echo DONE $(date)
```

**GPU job**: add `#SBATCH --gres=gpu:V100:1` and drop the core count to ~8.

Limits per job: 8 hr walltime, 512 CPU-hr, 16 GPU-hr.

---

## 5. GOTCHAS THAT COST HOURS

**5a. Quoting hell → use a literal heredoc.** For any command with nested quotes / inline
Python / heredocs, pipe the whole script to a login shell literally so nothing gets mangled
locally:
```bash
ssh -o BatchMode=yes kpatel3009@login-ice.pace.gatech.edu 'bash -s' <<'OUTER'
# ... arbitrary bash + heredocs + python here, taken 100% literally ...
OUTER
```
Inside, write inline Python to a file with `cat > x.py <<'PY' ... PY` then `python x.py`.

**5b. Never put unquoted `(` `)` in an `echo`** inside `bash -lc "..."` — `echo ===foo (bar)===`
is a bash syntax error. Quote it or drop the parens.

**5c. `squeue` transiently returns empty** under cluster latency → a naive poller thinks the
job finished. Require **2 consecutive empty checks** before declaring done (see 3b).

**5d. SSH drops on latency** for long polls → add `-o ServerAliveInterval=15 -o ConnectTimeout=30`.
If a poll dies, the JOB keeps running on PACE; just re-poll.

**5e. Don't name a script after a stdlib module** (`inspect.py`, `code.py`, ...) — it shadows
the import and numpy/scipy break with a confusing circular-import error.

**5f. `scp` two remote files** needs them as separate args, not one quoted string.

---

## 6. METHODOLOGY GATES (this project's hard rules — belief requires these)
- **Verify on the FULL 773 before believing anything.** Small subsets lied 5+ times here
  (a config that won on 20–28 wells lost on 773 every time). There is a **bit-exact harness**:
  any new pipeline must reproduce the incumbent `B_sel_proj` pooled **10.1420** (and bulk
  **6.6041**) to ~0 before its own numbers are trusted.
- **Always split forward by MD**, never by random rows — eval rows are autocorrelated and
  candidate paths are smooth, so random splits leak via interpolation and show fake shrinkage.
- **Always use a matched no-information control** (uniform/random weights) — blending anything
  gains ~0.23 ft from pure ensembling; subtract that baseline.
- **Never use a well's own TVT or formation-top markers as features** (they are the label).
  Offset/neighbor features must exclude the query well (self-exclusion) — for spatial
  estimators use the r=1000 ft stencil, which excludes self by construction.
