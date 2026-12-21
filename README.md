# Too hawkish to exist: an upper bound on the Taylor coefficient in HANK models

Tohid Atashbar. Version v1.1, 7 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.24870325 (all versions). Version 1.1: https://doi.org/10.5281/zenodo.24953819 . Version 1.0: https://doi.org/10.5281/zenodo.24870326 .

## What this is

A paper (`paper/too_hawkish.pdf`, 15 pages, with its LaTeX source), the programs behind its numbers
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
  odd, so the set of determinate coefficients is bounded above (Proposition 2). The test decides one direction
  only: equal signs give an even winding number, which need not be zero.
- A count that decides both cases (Proposition 3). The winding number of `D1` is fixed by the signs of `D1` at
  the frequencies where it is real. If `D1` is real only at the two ends, the winding number is zero for equal
  signs and plus or minus one for opposite signs. With `N` interior sign changes of the imaginary part it is at
  most `N + 1` in absolute value. With equal signs it is zero unless `D1` is real with the opposite sign at some
  interior frequency.
- Where the bounds lie (Proposition 4). With opposite signs every determinate coefficient lies between the two
  values `Phi(1)` and `Phi(-1)`.
- In the canonical model with fixed taxes and debt the winding number of `D1` is that of the response of asset
  demand to the real rate, and the bound is explicit in both opposite-sign cases (Corollary 1). A convexity
  condition on the responses is sufficient for the half-plane property (Lemma 2); it does not hold in the
  computed household block.
- With unconstrained savers and hand-to-mouth households the signs are opposite, and a bound exists, exactly
  when savers' net interest exposure exceeds half their substitution effect (Propositions 5 and 6).
- Two reasons why a model can have no upper bound: a fiscal rule that keeps debt inclusive of interest constant
  (Corollary 2), and wealth held in a claim priced by arbitrage, such as equity (Proposition 7, Corollary 3).
- Numbers for the example models of the `sequence-jacobian` toolkit. In the one-asset model the determinate set
  is the interval from 1.005 to 29.2 at a Phillips-curve slope of 0.5 (to 150 at a slope of 0.1), and above it
  no bounded equilibrium exists. The representative-agent and two-asset models have equal signs and no upper
  bound: in the first `D1` is a constant, in the second the count on the computed symbol gives a winding number
  of zero. Switching off equity revaluation or the tax response in the two-asset model creates a bound.

## Changes in version 1.1

Version 1.0 summarized the sign test as showing when an upper bound exists. A reader remarked that it decides
only one direction. Version 1.1 narrows those summaries and adds Proposition 3, Lemma 2, the second
opposite-sign case of Corollary 1 (in which the lower threshold of the earlier literature becomes the top of
the determinate interval), a general form of Proposition 4, and Table 3 with the count for every model. No
statement of version 1.0 was found false. Propositions 3 to 6 of version 1.0 are now Propositions 4 to 7.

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
- Proposition 3 is proved for a given symbol. In the models it is applied to truncated symbols on a grid of
  frequencies, so the absence of an upper bound in the two-asset model and under the debt rule is a computed
  result, not a theorem. In the two-asset model the number of sign changes near the two-period frequency had
  not converged; the conclusion uses the third part of Proposition 3.
- No condition on household responses was found that holds in the computed models and implies the half-plane
  property. Lemma 2 is sufficient but fails in the household block.
- Proposition 6 is proved for savers without income risk and with fixed hours. With income risk it is an
  approximation that was checked numerically; with endogenous hours it has the right sign but the wrong size.
- Proposition 7 covers a claim with a fixed payout priced by arbitrage, not illiquid accounts with adjustment
  costs.
- The symbols come from truncated Jacobians. The values at the two-period frequency are alternating sums that
  need long truncations; the paper reports the truncations used and the checks made.
- For four recalibrations of the two-asset model with large liquid holdings the sign test and the count are
  undecided, and the absence of a bound is established only up to a coefficient of 1,000.
- The models are example models at their default calibrations, not estimated models. At realistic
  Phillips-curve slopes the bound lies far above estimated rules.

## How to check

Python with `sequence-jacobian` 1.0.0 (`pip install sequence-jacobian==1.0.0`), `numpy`, `scipy` and `numba`.
Run the programs from inside `code/`. `outputs/README.md` lists the command and the output file behind each
number. To rebuild the paper: `pdflatex too_hawkish.tex`, three times, in `paper/`.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of Claude (Anthropic) inside his own
AI modeling tool, Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio,
under the author's direction and step-by-step guidance; see the section of that name in the paper. The author
is responsible for the content and for any errors.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *Too hawkish to exist: an upper bound on the Taylor coefficient in HANK models.* Version 1.1, 7 December 2026. https://doi.org/10.5281/zenodo.24870325 (all versions); https://github.com/tatashbar/taylor-coefficient-upper-bound-hank.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
