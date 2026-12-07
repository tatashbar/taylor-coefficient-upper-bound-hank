# Saved outputs and the commands behind them

All commands are run from inside `code/`. `T` is the horizon of the Jacobians and `L` the number of leads and
lags kept for the symbol; they are read from the environment. Most files in this folder start with the command
that produced them. The two-asset runs at `T=1600` take a few minutes each and a
few gigabytes of memory.

## Table 1 and the text around it

| Output file | Command | What it gives |
|---|---|---|
| `affine_rank.txt` | `T=1600 L=750 SWEEP=3,10,100,400,1000 python3 affine.py rank 0.5` | representative-agent row |
| `affine_one_05.txt` | `T=1600 L=750 SWEEP=20,24,27,28,29,30,32,34,36,40,100,1000 python3 affine.py one 0.5` | one-asset row, slope 0.5: bound 29.2 |
| `affine_one_01.txt` | `T=1600 L=750 SWEEP=100,130,140,145,150,155,160,170,180,200,1000 python3 affine.py one 0.1` | one-asset row, slope 0.1: bound 150.1 |
| `affine_one_05_short.txt`, `affine_one_01_short.txt` | `T=600 L=250 python3 affine.py one 0.5` (and `0.1`) | the short truncation: 34.4 and 177 |
| `affine_one_05_T2400.txt`, `affine_one_05_T3200.txt`, `affine_one_01_T3200.txt` | `T=2400 L=1150` and `T=3200 L=1550` | longer truncations: 29.2108 and 150.07 again |
| `edge_scan_500.txt`, `edge_scan_800.txt` | `python3 edge_scan.py 7 200 5.6 0.5,0.1 500` (and `800`) | finite-horizon bounds 32.5, 31.1 and 165.3, 158.8 |
| `rank_check2.txt` | `python3 rank_check2.py` | representative agent, singular values up to a coefficient of 400 |
| `affine_two.txt` | `T=1600 L=750 SWEEP=3,10,40,100,1000 python3 affine.py two 0.1 0.1` | two-asset row |
| `affine_two_T2400.txt` | `T=2400 L=1150 SWEEP=3,10,40,100,1000 python3 affine.py two 0.1 0.1` | two-asset model at a longer truncation |
| `two_asset_grid.txt` | `python3 two_asset_grid.py 0.1 0.1` | two-asset singular values at horizons 200, 400, 800 |

## Canonical household block and Propositions 5 and 6

| Output file | Command | What it gives |
|---|---|---|
| `taylor.txt` | `python3 taylor.py` | bounds from the symbols (1.275, 10.38, 21.8, 182), the scan at slope 0.5, singular values |
| `freq_pi.txt` | `python3 freq_pi.py` | Proposition 6 against computed values over 18 calibrations |
| `closed_form_check.txt` | `python3 closed_form_check.py` | the closed form: 10.33 at slope 0.1 |
| `full_freq_pi.txt` | `python3 full_freq_pi.py 5.6` | Propositions 5 and 6 in the one-asset model with endogenous hours |
| `debt_rule_check.txt` | `python3 debt_rule_check.py` | the fiscal rule of Corollary 2: no upper bound |

## Table 2

| Output file | Command |
|---|---|
| `cf_base.txt` | `T=1600 L=750 python3 two_asset_cf.py base` |
| `cf_float.txt` | `T=1600 L=750 python3 two_asset_cf.py float` (equity value fixed) |
| `cf_notax.txt` | `T=1600 L=750 python3 two_asset_cf.py notax` (taxes fixed) |
| `cf_both.txt` | `T=1600 L=750 python3 two_asset_cf.py both` |

## Recalibrations of the two-asset model

`map_out.txt` holds the baseline (first line) and eleven of the twelve recalibrations, each from
`T=1600 L=750 python3 two_asset_map.py Bg Bh tot_wealth`; `map_retry_84.txt` holds the twelfth. Five of them
need starting guesses for the steady state:

    BETA=0.97745 CHI1=7.6402  T=1600 L=750 python3 two_asset_map.py 8.4 1.04 19.6
    BETA=0.97624 CHI1=19.7807 T=1600 L=750 python3 two_asset_map.py 8.4 2.8 19.6
    BETA=0.97398 CHI1=17.5887 T=1600 L=750 python3 two_asset_map.py 4.2 3.5 15.4
    BETA=0.97385 CHI1=24.4139 T=1600 L=750 python3 two_asset_map.py 4.2 4.2 15.4
    BETA=0.97641 CHI1=29.0264 T=1600 L=750 python3 two_asset_map.py 11.2 2.8 22.4

`chk_42_42.txt` and `chk_112_28.txt` are the truncation and horizon checks for two recalibrations, from
`BETA=.. CHI1=.. T=2400 python3 two_asset_check.py Bg Bh tot_wealth` with the guesses above.

`original_runs/` holds outputs of the first runs that were not repeated in the second run: the continuation
used to find the starting guesses (`cont_*.txt`, from `ss_try.py`), the list of calibrations tried
(`map_args.txt`), the first run of the recalibrations (`map_out.txt`, `map_test.txt`) and an early scan
(`two_asset_out.txt`). Calibrations in which most wealth is liquid bonds did not solve.

## Table 3 and the count of Proposition 3 (new in version 1.1)

`sh run_halfplane.sh` runs every `halfplane_models.py` command below, in three parallel streams (about a
quarter of an hour in all). Each `halfplane_*.txt` file from it starts with its command. Each of these runs also
saves `symbols_*.npz`: the frequencies and the values of `D0` and `D1` at 20,001 points of the upper half
circle, from which the count can be made again without the toolkit. The truncations are `T=600 L=250`,
`T=1600 L=750`, `T=2400 L=1150` and `T=3200 L=1550`. The saved files are those of the second run.

| Output file | Command | What it gives |
|---|---|---|
| `halfplane_rank_05_T1600.txt`, `halfplane_rank_05_T2400.txt` | `T=1600 L=750 python halfplane_models.py rank 0.5` (and `T=2400 L=1150`) | representative agent: `D1` is the constant 0.995 |
| `halfplane_one_05_T600.txt`, `_T1600`, `_T2400`, `_T3200` | `T=.. L=.. python halfplane_models.py one 0.5` | one-asset model, slope 0.5: 3, 0, 0, 0 sign changes; winding number +1 |
| `halfplane_one_01_T600.txt`, `_T1600`, `_T3200` | `T=.. L=.. python halfplane_models.py one 0.1` | one-asset model, slope 0.1: 3, 0, 0 sign changes; winding number +1 |
| `halfplane_two_T600.txt`, `_T1600`, `_T2400` | `T=.. L=.. python halfplane_models.py two 0.1 0.1` | two-asset model: 155, 11, 1 sign changes; winding number 0 at the two longer truncations |
| `halfplane_cf_base_T1600.txt`, `_T2400` | `T=.. L=.. python halfplane_models.py cf base` | the two-asset model again, built as in `two_asset_cf.py` |
| `halfplane_cf_float_T1600.txt`, `_T2400` | `T=.. L=.. python halfplane_models.py cf float` | equity value fixed: 2 sign changes, winding number +1; bound 2.491 at `T=2400` |
| `halfplane_cf_notax_T1600.txt`, `_T2400` | `T=.. L=.. python halfplane_models.py cf notax` | taxes fixed: 9 and 1 sign changes, winding number +1; bound 16.25 at `T=2400` |
| `halfplane_cf_both_T1600.txt`, `_T2400` | `T=.. L=.. python halfplane_models.py cf both` | both fixed: 2 sign changes, winding number +1; bound 1.715 at `T=2400` |
| `halfplane_canonical_T800_K250.txt`, `_T800_K300`, `_T1600_K750`, `_T2400_K1150` | `python halfplane_canonical.py T K` | household block: `a_r`, `D1` and the debt-rule numerator |
| `b_shape_T1600_K750.txt` | `python b_shape.py 1600 750` | where the condition of Lemma 2 fails in the household block |
| `check_lemmas.txt` | `python check_lemmas.py` | the formulas of Proposition 3 and Lemma 2 on random examples |

## Programs not tied to a number in the paper

`full_hank.py`, `full_wind.py`, `rank_check.py`, `tdecay.py`, `two_decay.py` and `two_asset_scan.py` are earlier
exploratory runs, kept for completeness.
