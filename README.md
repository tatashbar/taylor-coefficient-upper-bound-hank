# Too hawkish to exist: an upper bound on the Taylor coefficient in HANK models

Tohid Atashbar. Version v1.0, 5 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.24870325 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.24870326 .

## What this is

A paper (`paper/too_hawkish.pdf`, 10 pages, with its LaTeX source), the programs behind its numbers
(`code/`) and their saved outputs (`outputs/`).

## The question

In heterogeneous-agent New Keynesian (HANK) models the Taylor principle is a lower bound on the inflation
coefficient of the policy rule. Is every larger coefficient determinate, or can a rule be too aggressive for a
bounded equilibrium to exist?

## What is in the paper

- The determinant of the model's symbol is affine in the coefficient, `D = D0 + phi D1`, and `D1` is the symbol
  under strict inflation targeting. Every sufficiently large coefficient has the winding number of `D1`
  (Lemma 1, Proposition 1).
- A sign test. If `D1` has opposite signs at frequency 0 and at the two-period frequency, its winding number is
  odd, so the set of determinate coefficients is bounded above (Proposition 2). Proposition 3 says where the
  bounds lie.
- In the canonical model with fixed taxes and debt the upper bound is explicit (Corollary 1). With unconstrained
  savers and hand-to-mouth households it exists exactly when savers' net interest exposure exceeds half their
  substitution effect (Propositions 4 and 5).
- Two reasons why a model can have no upper bound: a fiscal rule that keeps debt inclusive of interest constant
  (Corollary 2), and wealth held in a claim priced by arbitrage, such as equity (Proposition 6, Corollary 3).
- Numbers for the example models of the `sequence-jacobian` toolkit. In the one-asset model the determinate set
  is the interval from 1.005 to 29.2 at a Phillips-curve slope of 0.5 (to 150 at a slope of 0.1), and above it
  no bounded equilibrium exists. The representative-agent and two-asset models have no upper bound; switching
  off equity revaluation or the tax response in the two-asset model creates one.

## What is known and is used as such

- The winding-number criterion for determinacy in the sequence space: Auclert, Rognlie and Straub (2023),
  Auclert, Majic, Rognlie and Straub (2025), Onatski (2006). It is used, not proved again.
- The 2025 paper notes that only one factor of its symbol changes with the coefficient, and reports that the
  winding number of the other factor is zero in its model. That model has the fiscal rule of Corollary 2.
- Upper bounds for forward-looking and lagged-data rules in representative-agent models (Bullard and Mitra
  2002), and the inverted Taylor principle in two-agent models (Bilbiie 2008). With a contemporaneous rule
  those models have no upper bound of the kind studied here.
- No earlier statement of the upper bound for a contemporaneous rule in a heterogeneous-agent model, of the
  affine argument or of the sign test was found.

## Limits

- The analysis is local, around the steady state, and uses the winding-number criterion as given.
- Proposition 5 is proved for savers without income risk and with fixed hours. With income risk it is an
  approximation that was checked numerically; with endogenous hours it has the right sign but the wrong size.
- Proposition 6 covers a claim with a fixed payout priced by arbitrage, not illiquid accounts with adjustment
  costs.
- The symbols come from truncated Jacobians. The values at the two-period frequency are alternating sums that
  need long truncations; the paper reports the truncations used and the checks made.
- For four recalibrations of the two-asset model with large liquid holdings the sign test is undecided, and
  the absence of a bound is established only up to a coefficient of 1,000.
- The models are example models at their default calibrations, not estimated models. At realistic
  Phillips-curve slopes the bound lies far above estimated rules.

## How to check

Python with `sequence-jacobian` 1.0.0 (`pip install sequence-jacobian==1.0.0`), `numpy`, `scipy` and `numba`.
Run the programs from inside `code/`. `outputs/README.md` lists the command and the output file behind each
number. To rebuild the paper: `pdflatex too_hawkish.tex`, three times, in `paper/`.

## How this work was carried out

This work was carried out by the author with the use of Claude (Anthropic) inside his own AI modeling tool,
Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the
author's direction and step-by-step guidance; see the section of that name in the paper. The author is
responsible for the content and for any errors.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.
