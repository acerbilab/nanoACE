# Plan: Widen the SIR generator and retrain

Created: 2026-06-17
Status: APPROVED — Phase 1 & 2 this session; Phase 3 retrain deferred to HPC (320k, seed 0,
instructions to come); Phase 4/6/7 follow the retrain; Phase 5 deferred.

## Summary

The SIR example (`sbi_sir.py`) trains on observations drawn only at a **fixed 25-point
evenly-spaced time lattice** over `[0, 40]`, but the playground (and the Python
diagnostic itself) query at **arbitrary continuous times**. That covariate shift is a
silent out-of-distribution (OOD) source: ACE extrapolates off the training lattice with
no warning. This plan widens the generator to draw **continuous random observation/target
times**, retrains longer, and re-exports the playground weights and parity/demo fixtures.
A clearly-marked optional phase adds a reachability-based OOD warning and fixes the
playground value-range constants.

## Background / root cause (already established)

- `sample_sir_batch` builds `times = linspace(0, T_MAX, T_OBS=25)` (spacing 1.667), then a
  per-row permutation only chooses which of those *fixed* times are context vs. target.
  The model never sees an observation at, e.g., `t = 2.5`.
- The playground places observations at any continuous `t`, and forecasts on a dense
  121-point grid — both off the training lattice.
- Even `fixed_eval_batch` uses `EVAL_CONTEXT_TIMES = (3, 6, 9, 12)`, which are off the
  lattice by up to 0.67 (40% of a grid step), so the Python reference diagnostic is itself
  mildly OOD.
- Numeric probe (CPU): reachable peak infected fraction is **0.801** (R0 up to 20), but the
  playground value warning fires at `Y_OOD` upper `0.75` and shades "normal" only to `0.45`
  — so legitimately reachable epidemics get mis-flagged / mis-shaded.
- Honesty note: SBI data always lives on the simulator manifold. Widening the **time**
  coverage removes the covariate shift, but no generator makes arbitrary 2-D `(t, y)`
  scatter in-distribution; the genuinely-unreachable case is what the optional reachability
  warning (Phase 5) is for.

## Scope

- **In scope**: continuous-random-time DGP in `sbi_sir.py`; local verification; a longer
  retrain; re-export of the `sbi_sir` browser blob and regeneration of its parity/demo
  fixtures + `npm test`; docs (DEVLOG, docstrings, README HF steps). Optional companion:
  playground OOD/reachability warning + value-range constants.
- **Out of scope (this round)**: widening the rate ranges `BETA_RANGE`/`GAMMA_RANGE` (a
  `Variable.bounds` change → schema/oracle/slider churn; R0 already spans [0.25, 20]);
  randomizing `I0` (adds nuisance/identifiability + oracle marginalization); making
  `sigma_obs` a trained/known token (a real new feature). All three are recorded as future
  options in Open Questions.

## Phases

### Phase 1: Widen the generator (continuous random times)
**Goal**: Make any continuous observation/forecast time in `[0, T_MAX]` in-distribution.

**Work** (`sbi_sir.py`, contained to the integrator helpers + `sample_sir_batch`):
- Add a per-row interpolation helper (e.g. `_interp_batched(fine_t, i_fine, times_bt)`)
  mirroring `_interp` but accepting `times` of shape `[B, T]` (via `searchsorted` on the
  shared 1-D `fine_t` + `torch.gather` on `i_fine`). Keep the existing 1-D `_interp` for
  the oracle and `fixed_eval_batch` (do **not** change those paths).
- In `sample_sir_batch`: replace the fixed-lattice `times` + permutation with
  `total = max_context + data_targets` **independent uniform** draws per row
  (`torch.rand(batch_size, total, device=device) * T_MAX`), then call
  `_integrate_fine` (CPU float64) + the new `_interp_batched` **directly** (mirroring how
  `fixed_eval_batch`/`sir_oracle` use `_integrate_fine`+`_interp`), add Gaussian noise, and
  keep the existing context/target block layout (`[0:max_context]` context masked by
  `n_ctx`, `[max_context:total]` targets) and the unchanged latent PRIOR-token / reveal logic.
- Remove the now-irrelevant `max_context + data_targets > T_OBS` guard; `T_OBS` is then no
  longer used by the sampler — remove the constant (or leave a one-line legacy comment).
- The 1-D `integrate_sir` wrapper (its only caller was `sample_sir_batch`;
  `fixed_eval_batch`/`sir_oracle` use `_integrate_fine`+`_interp`) becomes dead — **remove
  it** so no dead code is left behind. Keep the 1-D `_interp` (still used by eval/oracle).
- Leave `min_context=4`/`max_context=12` unchanged so they stay consistent with the
  playground's `MIN/MAX_CONTEXT_HINT`.

**Steps**:
1. Implement the batched interp helper.
2. Rewrite the time-drawing block of `sample_sir_batch`.
3. Update the `sample_sir_batch` docstring (no more "fixed `T_OBS` times").

**Verification**:
- [ ] `_interp_batched` matches the 1-D `_interp` when every row shares the same times
      (quick ad-hoc check, max abs diff ~0).
- [ ] `python sbi_sir.py --device cpu --steps 20 --batch-size 16` runs to completion.

### Phase 2: Local DGP sanity (no long training)
**Goal**: Confirm the new generator produces sensible, correctly-scaled batches and that
the eval/oracle path is untouched.

**Steps**:
1. Short CPU run (above) prints finite losses and the two-prior diagnostic without error.
2. Spot-check a sampled batch: context/target token `x` values lie in `[-1, 1]`
   (`scale_time` of `[0, 40]`), `value` tokens are finite, latent PRIOR tokens unchanged.
3. Confirm `sir_oracle` and `fixed_eval_batch` are byte-unchanged (only `sample_sir_batch`
   and the new helper were edited).

**Verification**:
- [ ] Short run completes; printed beta/gamma/oracle lines are finite and ordered sanely.

### Phase 3: Retrain longer (DEFERRED — runs on HPC)
**Goal**: A new `artifacts/sbi_sir.pt` trained on the widened DGP.

**Decision**: retraining is done on **HPC** (instructions to be provided later, likely via
the `/hpc` skill), **not** on the local workstation. Not part of this session.

**Work**:
- Train at **320k steps**, **`--seed 0`**, architecture unchanged (`d_model=128`, 4 layers,
  4 heads, `K=8`) so the checkpoint `cfg` stays playground-compatible. Indicative command:
  `python sbi_sir.py --steps 320000 --seed 0 --save-checkpoint artifacts/sbi_sir.pt --plot-path artifacts/sbi_sir.png`
- The data stream is `f(seed, step)`; note it is **device-dependent** (GPU `torch.rand`
  differs from CPU), which is pre-existing SIR behavior, not introduced here.

**Verification**:
- [ ] Training loss decreases and the run finishes; `artifacts/sbi_sir.pt` written with a
      `config` provenance block (steps=320000, seed=0).
- [ ] The Python diagnostic improves vs. the old model: ACE beta/gamma marginals track the
      grid oracle, and `uniform → informative` visibly tightens both marginals (the headline
      contrast still holds). This is a loose structural check, not a strict gate.

### Phase 4: Re-export weights + regenerate fixtures + test
**Goal**: Ship the retrained model to the playground without staleness (DEVLOG's
"re-export + re-parity together" rule).

**Prerequisite**: the other three core checkpoints (`gaussian_toy.pt`, `gp1d.pt`,
`bo1d.pt`) are present in `artifacts/` — confirmed locally — so `parity.py` (which loads all
four) runs end-to-end.

**Steps**:
1. `python playground/export_weights.py --task sbi_sir --checkpoint artifacts/sbi_sir.pt --out playground/public/models/sbi_sir`
2. `python playground/parity.py` (regenerates **all** fixtures — including the arbuffer/aline
   sets, since those checkpoints are present locally). They are deterministic, so the four
   **core** tasks (gp1d/gaussian/bo1d) must regenerate byte-identically from their unchanged
   checkpoints. Check `git status`:
   - Expected: only `sbi_sir.parity.json` + `sbi_sir.demo.json` changed.
   - If a **core** fixture (gp1d/gaussian/bo1d) changed: stop and investigate — it signals a
     drifted core checkpoint, not our work.
   - If an **extension** fixture (`gp1d_arbuffer.*`/`gp1d_aline.*`) changed: that's
     pre-existing drift between the committed fixture and the local checkpoint, unrelated to
     this work — `git checkout --` to revert it and keep this change scoped (note it
     separately).
3. `cd playground && npm test` — SIR forward parity, demo (ACE + oracle), and UI smoke must
   pass, plus all other suites.

**Verification**:
- [ ] `npm test` green.
- [ ] Tracked changes limited to `playground/test/fixtures/sbi_sir.{parity,demo}.json`
      (the `playground/public/models/sbi_sir/*` blob is gitignored); no unexpected core/
      extension fixture diffs remain.

### Phase 5 (OPTIONAL companion — DEFERRED): OOD signalling + value-range constants
**Goal**: Directly address "goes OOD without telling" for inputs no generator can cover.
**Decision**: deferred for now (this session does generator widening only). Revisit
alongside the post-HPC re-export, or as a standalone playground change.

**Work** (`playground/src/config.ts`, `sir/oracle.ts`, `sir/demo.ts`):
- Fix constants: `SIR.Y_OOD` upper `0.75 → ~0.82`, `SIR.Y_NORMAL` upper `0.45 → ~0.60` to
  match the reachable peak (~0.80); lower bounds unchanged.
- Reachability warning: have `sirOracle` also return the best achievable fit
  (min-over-grid RMSE of the observations); in `render()`, if `bestRmse > k * SIGMA_OBS`
  (e.g. `k = 3`), add the reason "observations not reachable by any (β,γ) in the trained
  family." Adding a returned field is safe — `infer.test.ts` checks named fields only, and
  the demo smoke test only asserts no-throw.

**Verification**:
- [ ] `npm test` still green; manual: a plausible epidemic shows no reachability warning,
      arbitrary scatter does.

### Phase 6: Documentation
**Goal**: Record the design change and keep public docs accurate (DEVLOG is the scope
source of truth; AGENTS.md requires reading it before scope changes).

**Steps**:
1. **DEVLOG.md**: new dated entry — the continuous-time widening, its rationale (lattice
   covariate shift / silent playground OOD), the 320k HPC retrain, and (if done) the
   Phase 5 OOD/reachability changes. (Note: the committed 2026-06-07 SIR entry and the other
   public docs carry no "fixed `T_OBS` / evenly spaced times" claim — verified in
   doublecheck — so there is nothing existing to annotate as superseded; only the new entry
   is needed.)
2. **`sbi_sir.py`**: module + `sample_sir_batch` docstrings reflect random continuous times.
   (Done in Phase 1.)
3. **README.md**: update the Trained-weights table step count for `sbi_sir.pt`
   (100k → 320k). Review the SIR prose (it does not currently claim a time lattice, so
   likely no other change).
4. **AGENTS.md**: review the SIR mentions; update only if any claim about the time grid
   exists (none expected).

**Verification**:
- [ ] DEVLOG entry present; README step count updated; no stale "fixed times" claims remain.

### Phase 7: Deploy (USER-GATED — needs credentials I don't have)
**Goal**: Make the retrained model live and keep the two weight homes consistent.

**Steps** (the user runs these, or provides credentials):
1. Upload the new `playground/public/models/sbi_sir/{manifest.json,weights.bin}` to
   `acerbilab/nanoACE-playground-weights`, then trigger the Pages workflow (manual
   `workflow_dispatch`). `sbi_sir` is already in `pages.yml`'s copy/require/validate lists,
   so no workflow change is needed.
2. Re-upload the full-precision `artifacts/sbi_sir.pt` to Hugging Face `lacerbi/nanoACE` and
   bump the model-card step count for SIR (100k → 320k).

**Verification**:
- [ ] Live playground SIR tab loads the new blob (provenance commit/steps in the manifest);
      HF `sbi_sir.pt` SHA updated.

## Documentation

Covered as Phase 6 (DEVLOG entry, `sbi_sir.py` docstrings, README HF table, AGENTS review).
No new doc files; the change is an update to existing ones. The Phase 7 HF model-card edit
lives in the external HF repo and is user-side.

## Risks

- **Heavy compute**: the 320k retrain runs on HPC, not locally; this session does no heavy
  compute beyond short CPU sanity runs.
- **Fixture staleness**: must run `export_weights.py` + `parity.py` together (DEVLOG's
  documented failure mode). Mitigated by Phase 4 ordering + the `git status` check.
- **Per-row interp correctness**: a wrong `searchsorted`/`gather` would silently corrupt
  training targets. Mitigated by the Phase 1 equivalence check against the 1-D `_interp`.
- **Still-weak prediction after retrain**: if the widened DGP needs more capacity, revisit
  network size/steps — but architecture stays fixed first to isolate the DGP change and keep
  the checkpoint playground-compatible.
- **Old artifact reproducibility**: the DGP change voids seed-reproducibility of the old
  100k blob under the new code — acceptable and expected (checkpoints are regenerable;
  DEVLOG precedent: complement-targets, cosine LR).

## Open Questions (resolved 2026-06-17)

1. **Phase 5 (OOD/reachability warning + value constants)?** → **Deferred.** Generator
   widening only this session.
2. **Training budget** → **320k steps** (on HPC).
3. **Out-of-scope items** → confirmed: keep `BETA/GAMMA_RANGE`, fixed `I0`, fixed
   `sigma_obs` this round.
4. **Seed** → **`--seed 0`**.

---
**Status: executing Phase 1 & 2.**
