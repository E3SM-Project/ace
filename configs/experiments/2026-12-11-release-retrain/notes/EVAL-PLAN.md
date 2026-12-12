# Evaluation plan (pre-registered) — DRAFT, awaiting sign-off

Written 2026-12-12, before any coupled result from the retrained models was read. Basis:
`notes/review/2026-12-12-gates/SYNTHESIS.md` (three-reviewer gate review), `notes/EVAL-INVENTORY.md`,
`notes/ANALYSIS-CATALOG.md`. Once signed off, changes are added below as dated amendments, never edited in place.

## 1. Candidates

- Atmosphere: atm-s1..s5, epochs 1..10 (EMA checkpoints).
- Ocean: ocn-s1..s3, epochs 10/20/30/40/50 (EMA). `ocn-noramp-s1..s3` is a control arm for the ramp question; it competes only if it is better on the same funnel.
- rc3 (shipped settings: ramp on, no guard, noise 1.0, 250 m OHC) is re-measured under this code at every stage as the reference.

## 2. Funnel

| stage | what | runs on | pass rule |
|---|---|---|---|
| A1 atm, every epoch | `make_gates.py atm`: damping, L6 day 1/10, alone 10 yr | idle pool nodes, queued as each epoch lands | screen only, recorded for all |
| A2 ocean, every 10 epochs | ocean-alone 10 yr gate | idle nodes | no NaN, no collapse, SST bias within rc3's ±0.05 K |
| B pick | per atm seed: the latest epoch with damping 1.8-2.2 and L6 ≤ 0.10 K; if none, the epoch with the smallest violation. Per ocean seed: e50 unless A2 fails, then the latest passing epoch | — | — |
| C coupled screen | the 5×3 = 15 pairs from B, coupled 10 yr from 1990 | idle nodes | stability (iv) + collapse monitor + no spurious open-ocean ice + SST RMSE ≤ rc3 + 0.05 |
| D S2D | variant A (78 May/Nov starts × 10 members, 24 months) for the top 4 of C by SST RMSE, plus rc3 | idle nodes | ranking metric below |
| E forced response | tier 2 (1990×8, 1950×8, 2040×8, 0201×4) for the top 2 of D | idle nodes | reported; §3 item 5 |
| F confirm | the winner and rc3 on held-out 0051/0151/0251 starts, fresh noise seeds | idle nodes | §3 item 4 |
| G fine-tune A/B | the winner with and without the 3-epoch coupled fine-tune, through D-F again | pool | the CFT is kept only if it beats no-CFT on D's metric |

- Ranking metric for D: May-start Niño3.4 ACC, leads 4-9, mean over members. Tie-break (within 0.01): G1-G4 gate count, then November ACC, then SST RMSE from C.
- Every rejection is logged with its reason, together with the denominator (how many were screened at each stage).
- Validation loss is not used to choose epochs. The val year 2045 overlaps the 2040-59 trend window.

## 3. Success bar (FOR SIGN-OFF)

A retrained pair ships if, and only if, all of the following hold:

1. **Safety.** No NaN and no collapse month in any C-F run. Spurious open-ocean ice occurs in no larger a fraction of members than for rc3 (rc3: 1 of 28 in tier 2).
2. **(iii) screen.** Damping 1.8-2.2 and L6 ≤ 0.10 K for the chosen atm checkpoint, replicated over 3 noise seeds (the median must pass).
3. **S2D non-inferiority** against rc3 re-measured under this code: May Niño3.4 ACC L4-9 ≥ rc3 − 0.02. A bootstrap over starts (1000 draws) gives P(Δ ≥ −0.02) ≥ 0.9.
4. **Held-out confirmation.** Item 3 holds again on the 0051/0151/0251 starts.
5. **Forced response.** Report (i), (ii) and OHU by depth for both systems. This is not a pass/fail gate, because rc3 fails (i) itself. The retrain must not be worse than rc3 by more than one ensemble SE (about 0.015 K/decade) in its largest |trend error|.

If no pair meets the bar, rc3 stays the release and the retrain is reported as a reproduction study.

## 4. Analyses per stage (from ANALYSIS-CATALOG)

- C: global and Niño3.4 SST/T2m series; ENSO std, spectrum peak and asymmetry; ice extent (both hemispheres); closure of TOA − surface flux − dOHC.
- D: ACC/RMSE by lead and region; spread/skill ratio; G1-G5 scorecard (r28 metrics).
- E: trends per window (strict and SE-aware); OHU 0-700/700-2000/>2000 m; patterns (Pacific zonal SST gradient, polar amplification); piControl drift ≤ 0.025 K/decade if a 0201 control is run.
- Finalists only: +4 K damping probe, multi-week L6.

## 5. Automation

- The hourly check-in queues the A1 gates for any new atm epoch, and the A2 gates for ocean epochs 10/20/30/40/50, with `make_gates.py` + `make_task.py`. The pool task names follow `5x-atm-gates-e<N>` and `5x-ocn-gates-e<N>`.
- Each result is scored as soon as its task's done marker appears. Results go in `eval/results/` and the dashboard.
