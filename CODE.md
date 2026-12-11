# What each code file does
One section per file of `model/` and `scripts/`, in run order: what the file does, what it reads and writes, and how to run it. Dated notes such as "(V40, 2026-12-08: …)" refer to versions of the thesis draft (V40 is the submitted version). How the scripts fit together is in README.md.

## `model/bvar.py`

```text
Block-exogenous Bayesian VAR with a Minnesota-type conjugate Normal-inverse-Wishart prior.

Tested on simulated data in scripts/17_validation.py.

Structure (Zha 1999 block recursion):
    global block    g_t = c_g + sum_j A^gg_j g_{t-j} + E_g x_t + u_g,t
    country block   d_t = c_d + sum_j [C^dg_j, C^dd_j] y_{t-j} + E_d x_t + Gamma0 g_t + e_t
The global block never sees the country block (lags or impact). Including the current g_t in the
country equations makes e_t orthogonal to u_g,t, so both blocks have their own conjugate posterior
and the likelihood factorises. The full reduced form is recovered draw by draw:
    u_d,t = Gamma0 u_g,t + e_t,   A^d_j = C_j + Gamma0 [A^gg_j, 0].

Prior: Minnesota dummy observations as in Banbura, Giannone and Reichlin (2010): own first lag
centred on `delta` (1 = random walk in levels; a scalar or one value per variable, 0 for a growth
rate), other coefficients on 0, tightness `lam`, lag decay
1/l, residual scales from univariate AR(1) regressions; deterministic terms almost flat.
The marginal likelihood is closed-form, so `lam` can be chosen on a grid (Giannone, Lenza and
Primiceri 2015, simplified to one hyperparameter per block).

Optional (off by default): sum-of-coefficients (`soc` = mu, only for variables with delta = 1) and dummy-initial-
observation (`dio` = phi) priors as in Giannone, Lenza and Primiceri (2015), built from the mean of
the first p observations; and row weights `w_g`, `w_d` (1/sqrt of the scale of each month's
residual variance) for Student-t errors by Gibbs sampling.
```

## `model/bvar_full.py`

```text
Bayesian VAR WITHOUT block exogeneity: every equation has the lags of all variables.

Used by:    core.estimate for specifications with block_exog=False (scripts/12_no_block_exogeneity.py)
Validated:  check() below (simulated VAR: posterior mean = OLS under a loose prior; Draw round trip)

Same Minnesota dummy-observation prior as bvar.BlockBVAR (Banbura, Giannone and Reichlin 2010; own first
lag centred on `delta`, tightness `lam`, lag decay 1/l, AR(1) residual scales, almost flat deterministic
terms) and the same optional sum-of-coefficients (`soc`) and dummy-initial-observation (`dio`) priors
(Giannone, Lenza and Primiceri 2015), but one conjugate NIW posterior for the whole system. A conjugate
prior has one tightness for all equations, so `lam_d` is ignored.

Draws are returned as bvar.Draw objects, so the identification code is unchanged: the global block's
impact matrix is identified from Sigma_g (Cholesky for GPR and VIX, sign restrictions for the oil shocks), and
the country variables load on the global shocks through Gamma0 = Sigma_dg Sigma_gg^-1 on impact. On impact
this is the same as the block model; only the lag matrices differ (the country block may now feed back into
the global block with a lag).
```

## `model/config.py`

```text
Folders used by every script: the data, the results reported in the thesis and the output of a run.

Everything is relative to the package folder, so the package runs wherever it is unpacked:

    data/raw/         the open raw data, by source
    data/inputs/      the hand-classified news screens of the H2b instrument episodes
    data/restricted/  the LSEG swap files (not distributed; see README.md)
    data/processed/   the monthly panel, written by scripts/01_build_panel.py
    results/          the tables and figures that the thesis reports
    output/           what a run writes (compare it with results/ using compare_results.py)

Three settings, as environment variables or in a file `.env` in the package folder:
    DATA_DIR         another folder with the same layout as data/ (default: data/ in the package)
    RESTRICTED_DIR   the folder with the LSEG swap files (default: <DATA_DIR>/restricted)
    OUTPUT_DIR       where a run writes (default: output/; run_all.py --to-results writes to results/)
```

## `model/core.py`

```text
The model code shared by all scripts: data, specification, estimation and summaries. It runs nothing by itself.

load_sample, load   the model sample (open panel joined with the restricted swap differential) and the extra
                    columns of the alternative specifications
Spec, BASE          one model specification and the reference specification the others are varied from
estimate            block-exogenous Bayesian SVAR: prior, posterior draws, identification, responses
headline, h2_gap    NOK - SEK responses and the H1b/H2b gaps; summary_row for the run summary
geo_instrument, proxy_irf, lp, lp_suite   instrument, proxy SVAR, local projections
```

## `model/identify.py`

```text
Structural identification of the global block: Cholesky-ordered shocks first, then sign restrictions.

Tested on simulated data in scripts/17_validation.py.

Global block order: the n_chol Cholesky-ordered variables first (in the baseline broad AI-GPR, then VIX), then oil
production, world activity and real Brent.
- The first n_chol shocks: the first n_chol columns of chol(Sigma_g), i.e. the GPR (and VIX) innovations.
- The three oil shocks (supply, aggregate demand, oil-specific demand): P[:, n_chol:] Q for a uniformly drawn
  orthogonal Q, kept only if some assignment of columns (and signs) matches the sign table.
  Because P is lower triangular, the Cholesky-ordered variables do not respond to these shocks on impact.
```

## `model/irf.py`

```text
Impulse responses, forecast-error variance decomposition and historical decomposition.

Tested on simulated data in scripts/17_validation.py.
```

## `scripts/00_download_data.py`

```text
Download the raw files that the repository does not ship, because their terms do not allow passing them on.

    python scripts/00_download_data.py            download the missing files into data/raw/
    python scripts/00_download_data.py --force    download them again, replacing existing files
    python scripts/00_download_data.py --list     list the files and their sources

Run it once before run_all.py when you start from the GitHub repository. The zip handed in with the thesis already
holds these files, so there it is not needed.

What it downloads (see the terms table in README.md):
    fred/*.csv            every FRED series the package reads; FRED's terms do not allow passing on stored FRED
                          content, and the VIX (Cboe) may not be passed on at all
    other/gpr_monthly.xls             Caldara and Iacoviello geopolitical risk index (no licence stated)
    other/bex_indices_20261005.xlsx   Bekaert, Engstrom and Xu risk aversion index, vintage 2026-10-05 (no licence)
    other/cpb_wtm_2026m08.xlsx        CPB World Trade Monitor, August 2026 release (terms for data files unclear)

The sources revise their history, so a fresh download can differ from the files used for the thesis (downloaded
19 October to 3 November 2026), and the results can move slightly. The Bekaert-Engstrom-Xu and CPB links point to
the exact vintages we used; if a publisher removes an old vintage, the link fails and the newest release has to be
renamed by hand to the file name above. The URLs are those of our own download script (code/part_a/download_part_a.py
in the thesis vault, 2026-11-26).
(V40, 2026-12-09: added for the GitHub repository.)
```

## `scripts/01_build_panel.py`

```text
Build the monthly panel from the raw files in data/raw and the LSEG swap files in data/restricted.

Outputs:
    data/processed/monthly_panel.parquet                  open data only
    data/processed/restricted/swaps_monthly.parquet       LSEG swaps (restricted, never distributed)
    output/tables/panel_coverage.csv                      first and last month of each column

The model joins the two parquet files at run time, so restricted data never enters the open panel.
Months are indexed by their first day. Raw files are read, never changed.

Run:  python scripts/01_build_panel.py
```

## `scripts/02_baseline_and_robustness.py`

```text
The baseline model and its robustness checks.

The model: broad AI-GPR (Iacoviello-Tong GPR_AI) and VIX ordered first in the global block, then supply,
aggregate-demand and oil-specific demand shocks identified by sign restrictions; the NOK and SEK effective
rates and three Norway-Sweden differentials in a block-exogenous country block. Every prior hyperparameter is
chosen by marginal likelihood before any response is looked at: lambda per block, the dummy-initial-observation
weight phi, and the own-lag prior mean of the variables the unit-root tests call stationary.

Steps (--steps, default all):
    hyper     marginal likelihood over the stationary-variable prior mean and phi -> the baseline
    specs     baseline (10 000 draws) and one-change alternatives (5000; 2000 for the Kilian-Murphy bound and
              the lambda grid): model ladder, GPR measures (Oil-GPR, keyword GPR, ...), risk variable, prior and
              errors (Student-t, hierarchical lambda, no DIO), lag length and form (first differences, global
              block in growth rates), variables, peer currencies, Kilian-Murphy bound, split sample at 2015,
              lambda sensitivity (0.05, 0.2, 0.5 and 1.0 around the baseline's 0.1)
    h2        channel counterfactuals (Brent, VIX, both held at 0), proxy SVARs on the baseline reduced form,
              H2b gap per +10% Brent (proxy vs sign-identified supply and vs the Känzig proxy)
    split     posterior test of D_pre - D_post (independent subsample posteriors); uses the pre2015/post2015
              draws of the specs step in the same call, otherwise re-estimates both
    hd        historical decomposition of NOK - SEK (contributions of the global shocks)
    lp        local projections: Newey-West (linear and with the 2015 interaction); lag-augmented with Eicker-Huber-White s.e.
              (Montiel Olea and Plagborg-Moller 2021); LP-IV with Anderson-Rubin sets (weak-IV robust)
    narr      the months in which the GPR index spikes, and the identified shocks in them
              (a plausibility check; the months are selected from the index, not from dated news)
    coint     Johansen rank on the full baseline system and on its I(1) subsets
    pvals     two-sided tail probabilities for every output (p = 2 min(P, 1 - P) for posterior probabilities)
Outputs (model output only, no data rows): tables and figures in output/ (see README.md for the list).

Run:  python scripts/02_baseline_and_robustness.py [--steps specs h2 ...] [--only baseline ladder_kilian ...]
```

## `scripts/03_data_description.py`

```text
Descriptive statistics, unit-root tests and the NOK/SEK/Brent figure for the data section. Estimates nothing.

Input: exactly the baseline model's input from core.load(baseline_spec()), 2001-04 - 2026-06 (303 months),
plus the level series behind it from the open panel.

Outputs (statistics only, no data rows; the restricted swap differential appears only as summary statistics):
    output/tables/data_summary.csv     mean, s.d., min, max, rho1 in display units; ADF and KPSS
                                       (constant) on the model form, levels and first differences
    output/tables/data_periods.csv     changes in NEER NO, NEER SE, NOK - SEK and real Brent over
                                       sub-periods (log points)
    output/figures/fig_nok_sek_brent.png/.pdf   (a) NEER NO and SE, 2001-04 = 100; (b) real Brent, 2026-06 USD

Run:  python scripts/03_data_description.py
```

## `scripts/04_march_2026_dummy.py`

```text
The baseline with March 2026 treated by an impulse dummy, next to the baseline itself.

March 2026 has the largest supply shock of the sample (closure of the Strait of Hormuz), so the thesis reports
the headline results with and without an impulse dummy for that month. This script estimates both versions with
the same prior rule as baseline_spec in 02_baseline_and_robustness.py and the same number of draws, so they can
be compared directly. check_spec() gives the other scripts the same specifications.

Output (model output only, no data rows): output/tables/march2026_dummy.csv

Run:  python scripts/04_march_2026_dummy.py
```

## `scripts/05_h1b_gap.py`

```text
The second half of H1b: aggregate demand against supply at the same oil-price size.

H1b says that an aggregate-demand shock that raises the oil price strengthens NOK relative to SEK, but by less
than a supply shock. The headline table answers the first half (the sign of the aggregate-demand response).
Separate medians do not give the posterior of a difference, so this script computes the second half draw by
draw, in the same way as the H2b gap (core.h2_gap):

    gap_h = 10 * ( D_ad,h / brent_ad,0  -  D_sup,h / brent_sup,0 ),

where D is the NOK effective rate minus the SEK effective rate (percent) and brent_.,0 the impact response of
real Brent (percent). A negative gap means less appreciation after the aggregate-demand shock than after a
supply shock of the same oil-price size, as H1b predicts. Both impact responses are positive in every draw by
the sign restrictions, so the scaling never changes a sign. The unscaled difference (one-standard-deviation
shocks) is reported next to it, as is the oil-specific demand shock for completeness.

Two versions: the baseline (10,000 draws, reproduces baseline_nok_minus_sek.csv) and the baseline with an
impulse dummy for 2026-03 (5,000 draws, as in 04_march_2026_dummy.py). Same seed and prior rule.

Output (model output only, no data rows): output/tables/h1b_gap.csv

Run:  python scripts/05_h1b_gap.py
```

## `scripts/06_h2b_news_screened.py`

```text
The H2b gap with the baseline instrument after a news screen of all 175 in-sample episodes.
(V40, 2026-12-08: H2b is no longer a hypothesis of the thesis; this step gives the whole-file-threshold numbers in the
note of Table D.1 in Appendix D, whose main version is step 21.)

The screening rule was fixed in advance.
Input: data/inputs/h2b_episode_news_screen.csv (class G, C, N or U per episode, with the event and its source).
Same estimation as the H2b step of 02_baseline_and_robustness.py (baseline, 5000 draws, same seed); the
instruments use no random numbers, so every variant uses the same posterior draws.
Instruments: baseline; screened-all (drop C and N); screened-strict (drop C, N and U).
Calendar-month check (added 2026-11-30, after the results, so post hoc): the baseline, screened-all and
screened-all-no-hormuz instruments with each trading-day Brent change booked to its own calendar month
instead of the month of the episode's first flagged day (core.geo_instrument, booking="calendar"). These
instruments enter the same estimation, so they use the same posterior draws, and the rows of
h2b_news_screened.csv are unchanged.
First-day versions with the news screen (added 2026-11-30, after the results, so post hoc): the instrument that keeps
only the window around the first flagged day of each episode (onset), unscreened, screened (drop C and N) and screened
without Hormuz. Each first-day episode takes the class of the episode of the rule that contains its first flagged day,
and the Hormuz first-day episodes are those inside the three Hormuz episodes of the rule.
First-day news screen (added 2026-11-30, rule frozen before judging; data/inputs/h2b_onset_news_screen.csv): each
first-day window classed on news inside that window only (120 windows equal to the screened window keep their class,
52 re-judged). Instruments onset-fd-screened (drop C and N) and onset-fd-screened-no-hormuz; onset-fd-drop-N and
onset-fd-drop-N-no-hormuz keep the confounded (C) episodes and drop only N (added 2026-11-30 at Tomas's request).
Full first-day re-sweep (added 2026-11-30, rule frozen before the sweep; data/inputs/h2b_onset_news_sweep.csv): every
first-day window searched again; instruments onset-sw-screened, onset-sw-screened-no-hormuz, onset-sw-drop-N and
onset-sw-drop-N-no-hormuz.
First day before the news check, without Hormuz (added 2026-12-03, after the results, so post hoc; Tomas's request,
decision 2026-12-03-h2b-reporting-structure): onset-no-hormuz drops only the first-day episodes inside the three Hormuz
episodes and no news class, to compare with onset-sw-drop-N-no-hormuz on the same footing.
Whole run before the news check, without Hormuz (added 2026-12-03, after the results, so post hoc; Tomas's request):
baseline-no-hormuz drops only the three Hormuz episodes, so Panel B of Table F.2 mirrors Panel A.
Outputs: output/tables/h2b_news_screened.csv, h2b_screen_shares.csv, h2b_calendar_booking.csv, h2b_onset_screened.csv
Run: python scripts/06_h2b_news_screened.py
```

## `scripts/07_h2b_screened_extensions.py`

```text
Further results for the news-screened H2b instruments: the gap to the Känzig proxy and LP-IV.
(V40, 2026-12-08: H2b is no longer a hypothesis of the thesis; this step gives the whole-file-threshold numbers in the
note of Table D.1 in Appendix D, whose main version is step 21.)

Input: data/inputs/h2b_episode_news_screen.csv (class per episode).
Same estimation as the H2b step of 02_baseline_and_robustness.py (baseline, 5000 draws, same seed); the
instruments use no random numbers, so the baseline rows reproduce h2b_gap.csv and lp_iv.csv.
Instruments: baseline (geo_threats_sd2); screened (drop C and N); screened-no-hormuz (also drop the three episodes of
the 2026 Hormuz war, first flag days 2026-02-27, 2026-06-09, 2026-06-26); kanzig (supply benchmark).
First-day instruments (added 2026-12-01, Tomas's request; V10 headline): onset-sw-drop-N and onset-sw-drop-N-no-hormuz,
built exactly as in 06_h2b_news_screened.py (window around the first flagged day of each episode; classes from
data/inputs/h2b_onset_news_sweep.csv, N dropped; 'no-hormuz' also drops the first-day episodes inside the three
Hormuz episodes of the rule). Adding them leaves the earlier rows unchanged (instruments use no random numbers).
Also onset-sw-screened and onset-sw-screened-no-hormuz (C and N dropped; added 2026-12-01, Tomas's request).
Outputs: output/tables/h2b_screened_extensions_gap.csv, h2b_screened_extensions_irf.csv,
         h2b_screened_extensions_lp_iv.csv, h2b_onset_sweep_shares.csv (classes of the 172 first-day windows and their
         share of the sum of absolute Brent changes; Table G.1)
Run: python scripts/07_h2b_screened_extensions.py
```

## `scripts/08_geopolitical_event_check.py`

```text
Event check of the geopolitical shock series (H2a) and of the proxy-identified geopolitical oil-price shock
(H2b). A check, not a restriction: nothing is re-estimated or dropped.

The event lists and rules were fixed in advance.

Baseline, 10,000 draws, same seed (reproduces baseline_nok_minus_sek.csv). Per draw:
    geopolitical-risk shock   eps_geo,t from the identified impact matrix (unit variance)
    proxy shock (H2b)         e_t = b' Sigma_g^-1 u_g,t, b the impact vector of core.proxy_irf for the baseline
                              instrument geo_threats_sd2 (signed so that Brent rises); unit variance by construction
Outputs (model output only, no data rows), in output/tables/:
    geopolitical_events_series.csv   per month: posterior median, 16/84 percentiles and P(>0) of both series
    geopolitical_events_lists.csv    lists A (known events), B (top 10 eps_geo), C (placebo), top 10 proxy shock
Run:  python scripts/08_geopolitical_event_check.py
```

## `scripts/09_explosive_draws.py`

```text
Where the explosive draws come from, and whether rejecting them matters.

1. Roots: for the baseline without and with the 2026-03 impulse dummy, and the baseline ending 2026-02 (the three
   rows of Table C.2), draw 3000 reduced forms from the same posterior as core.estimate (same lambda and DIO phi
   by marginal likelihood, same seed) and split the largest companion root by block. With block exogeneity
   the companion matrix is block triangular, so its roots are those of the global block and of the country
   block's own lags. For explosive global-block draws, the variable with the largest entry in the root's
   eigenvector is counted (a rough pointer: the variables are on different scales).
2. Keep vs reject: the baseline without and with the dummy, re-estimated with explosive draws kept (spec field
   keep_explosive).

Outputs (model output only, no data rows): output/tables/explosive_roots.csv, explosive_keep.csv

Run:  python scripts/09_explosive_draws.py
```

## `scripts/10_ordering_and_sign_duration.py`

```text
Two identification checks: the ordering of GPR and VIX, and sign restrictions held beyond impact.

1. vix_first: VIX ordered before broad AI-GPR, so the geopolitical shock is the part of the GPR innovation
   orthogonal to the VIX innovation (the reverse of the baseline ordering).
2. Sign restrictions as in Peersman and Van Robays (2012): held beyond impact, with world activity weak
   ("not up" for supply and oil-specific demand, "not down" for aggregate demand), in levels. On impact a
   weak and a strict sign are the same restriction (a response of exactly 0 has probability 0), so the
   variant differs from the baseline only through the horizon: 0-11 months (their four quarters).

Same seed and draws as 04_march_2026_dummy.py, whose row `baseline` is the reference.

Output (model output only, no data rows): output/tables/ordering_and_sign_duration.csv

Run:  python scripts/10_ordering_and_sign_duration.py
```

## `scripts/11_rotation_sampler_check.py`

```text
Does the rotation sampler matter? The sampler used here against the Arias-Rubio-Ramirez-Waggoner posterior.

identify.identify_oil_block keeps each reduced-form draw phi and redraws the rotation Q (up to 5000 times) until
the sign restrictions hold. That samples phi from its posterior, trimmed to draws where the signs can hold, with
Q uniform over the admissible rotations given phi (the conditionally uniform prior; Giacomini and Kitagawa 2021,
Algorithm 1, step 2.3 does the same). Arias, Rubio-Ramirez and Waggoner (2018) draw a new phi after every failed
Q, so their posterior weights each phi by p(phi), the Haar probability that a random Q passes the signs.

Check 1 (reweighting): estimate p(phi) for every accepted draw from M random rotations and reweight the
existing draws by it. The weighted draws target the ARW posterior. Run for the baseline with and without the
March 2026 dummy (the two reported versions), same seed and draws as 04_march_2026_dummy.py.
Check 2 (direct, --direct): run the ARW sampler itself for the baseline (one Q per reduced-form draw).

Outputs (model output only, no data rows): output/tables/rotation_sampler_nok_minus_sek.csv, rotation_sampler_info.csv

Run:  python scripts/11_rotation_sampler_check.py [--direct]
```

## `scripts/12_no_block_exogeneity.py`

```text
The baseline without block exogeneity (2001-04 - 2026-06), without and with the 2026-03 dummy.

Block exogeneity (Norway and Sweden do not affect the global variables) is an identifying assumption on the lags;
this run relaxes it. Only the reduced-form class changes (bvar.BlockBVAR -> bvar_full.FullBVAR, one lambda for
the whole system by marginal likelihood), through the spec field block_exog=False. Identification, seed,
explosive-draw rejection and the prior rule of baseline_spec in 02_baseline_and_robustness.py (own-lag prior mean 0.9
for the I(0) variables, lambda and the DIO weight phi re-chosen by marginal likelihood in each model) are
unchanged. On impact the two models are identical (the country variables load on the global shocks through
Sigma_dg Sigma_gg^-1); only the lag matrices differ, so Norway and Sweden may feed back into the global block with
a lag.

Versions (the two the thesis reports):
    no dummy       10 000 draws, as the baseline run (baseline_nok_minus_sek.csv)
    dummy 2026-03  impulse dummy for 2026-03 in every equation; 5000 draws, as the dummy row of
                   march2026_dummy.csv (spec march2026_dummy)
Each version first re-estimates the block-exogenous reference (same seed and number of draws) and checks it
against the baseline run: log ML to 1e-6 and the NOK - SEK rows within rounding (no dummy), and the summary row
(dummy). A control run per version keeps the model without block exogeneity but fixes lambda at the block
model's 0.1 (the prior rule picks 0.05 without block exogeneity), so the effect of the lag restriction can be
told apart from the effect of a tighter prior.

Outputs (model output only, no data rows), in output/tables/:
    no_block_exogeneity_nok_minus_sek.csv                    no dummy (same columns as baseline_nok_minus_sek.csv)
    no_block_exogeneity_march2026_dummy_nok_minus_sek.csv    2026-03 dummy
    no_block_exogeneity_lambda_01[_march2026_dummy]_nok_minus_sek.csv   control with lambda fixed at 0.1
    no_block_exogeneity_run_info.csv   one row per run (6): lambda, phi, log ML, explosive share, diagnostics, and
                                       for the references the largest gap to the baseline run
    no_block_exogeneity_compare.csv    block vs no block in both versions: NOK - SEK median, 68% and 90% bands,
                                       P(D > 0), every shock, h = 0, 3, 6, 12, 24 (block = re-estimated reference);
                                       --add-r appends the bsvarSIGNs rows of the R check (no dummy, stable draws;
                                       bsvarsigns.csv)
    no_block_exogeneity_log_ml.csv     log marginal likelihood of both models at their own lambda/phi (by ML) and
                                       at equal lambda (0.05, 0.1, 0.2; phi by ML at each), both versions

Run:  python scripts/12_no_block_exogeneity.py           (about 4 minutes)
      python scripts/12_no_block_exogeneity.py --add-r   (adds the R results; see r/bsvarsigns_check.R)
```

## `scripts/13_additional_results.py`

```text
Four further results on the baseline specification: the oil-only step of the model ladder on the baseline
prior, the historical decomposition with the March 2026 dummy, the responses of every variable, and how the
response of NOK - SEK per unit of each shock's defining variable differs before and after 2015.

Steps (--steps, default all):
    m0      The oil-only step of the model ladder (the reduced-form Brent innovation, Brent alone in the global
            block, Cholesky) on the baseline prior rule: lambda per block and the dummy-initial-observation weight
            phi by marginal likelihood, own-lag prior mean 0.9 for the swap differential (as the other ladder
            steps and the baseline).
    hd      Historical decomposition of NOK - SEK as in the hd step of 02_baseline_and_robustness.py (1000 draws,
            same seed) for the baseline with an impulse dummy for 2026-03 (march2026_dummy of
            04_march_2026_dummy.py).
    mech    Responses of every variable to the five identified global shocks in the baseline (10 000 draws, same
            seed). The log marginal likelihood and the NOK - SEK rows are checked against the baseline run first.
            World IP growth is cumulated to a level. Also the largest posterior-median shock of each type before
            2026 and in 2026 (how exceptional March 2026 is).
    scales  The impact of each global shock on its defining variable (the GPR index for the geopolitical-risk
            shock, the VIX for the global-risk shock, real Brent for the three oil shocks; positive in every draw
            by construction) in the models estimated before and after 2015 (pre2015: 2001-04 to 2014-12; post2015:
            2015-01 to 2026-06), and the NOK - SEK response per unit of it at 0, 12 and 24 months. Draw i of the
            pre-2015 posterior is paired with draw i of the post-2015 posterior (independent posteriors). Both
            subsample runs are first checked against their tables (pre2015_nok_minus_sek.csv,
            post2015_nok_minus_sek.csv).

Outputs (model output only, no data rows), in output/tables/:
    ladder_oil_only.csv                 the oil-only model on the baseline prior, NOK - SEK per +10% Brent on impact
    ladder_oil_only_info.csv            its lambda, phi, log ML and explosive share
    decomposition_periods_march2026_dummy.csv   period changes of NOK - SEK by component, 68% bands, P(> 0)
    baseline_irf_all_variables.csv      every variable and shock, h = 0-24: median, 68% and 90% bands, P(> 0)
    largest_shocks.csv                  per shock: month and size (s.d.) of the largest median shock before 2026 and in 2026
    mix_vs_response_scales.csv          impact on the defining variable before and after 2015, and the NOK - SEK
                                        response per unit of it at 0, 12 and 24 months

Run:  python scripts/13_additional_results.py [--steps m0 hd mech scales]
```

## `scripts/14_figures.py`

```text
Figures of the baseline results on 2001-04 - 2026-06: the NOK - SEK responses month by month, the historical
decomposition since 2013 (--hd) and the robustness forest plot (--forest).

The specs step of 02_baseline_and_robustness.py keeps the responses only at h = 0, 3, 6, 12, 24. This script
re-estimates the baseline with the same seed and number of draws (10 000) and keeps every month 0-24. Before it
draws anything it checks the re-run against the baseline run: the log marginal likelihood must match (same data,
prior and hyperparameters), and the table at h = 0, 3, 6, 12, 24 must agree up to Monte Carlo noise. The same
seed does not give identical draws on every machine: once one borderline explosive-root or sign check goes the
other way, the random stream shifts. Across two machines the log ML matched to 1e-9, the explosive share
differed by 0.004, medians by at most 0.010 and band edges by at most 0.015.

Outputs (model output only, no data rows):
    output/tables/baseline_irf_path.csv     NOK - SEK by shock and month 0-24: median, 68% and 90% bands,
                                            P(D > 0), NO and SE medians
    output/figures/fig_irf_nok_minus_sek.pdf/.png   five panels, one per identified global shock

With --hd: the hd step of 02_baseline_and_robustness.py keeps only the period changes (decomposition_periods.csv).
This re-runs it with the same seed and 1000 draws, checks the period medians against that table, and keeps every
month from December 2013:
    output/tables/decomposition_path.csv    change in NOK - SEK since 2013-12 by month and component: median and
                                            68% band (model output only; the actual change is read from the data
                                            when the figure is drawn)
    output/tables/decomposition_periods_figure_run.csv   the periods plus 2025-12 to 2026-06 and (from V40) 2016-12 to
                                                         2025-12, from the re-run (stored 2026-12-08, V40 R10, on the
                                                         computer that made the other stored results)
    output/tables/decomposition_periods_2016m12_2025m12.csv   its 2016-12 to 2025-12 rows on their own (Table 6.7)
    output/tables/decomposition_path_2001.csv   the same from 2001-10 to 2013-12, measured since 2001-10 (added
                                                2026-12-01 for the two-panel figure)
    output/figures/fig_decomposition_two_panel.pdf/.png   (a) 2001-10 to 2013-12, (b) 2013-12 to the sample end, each
                                                          panel rebased to zero at its start (Figure 6.2 in V10-V11;
                                                          an appendix figure from 2026-12-02)
    output/figures/fig_decomposition_since_2013.pdf/.png  panel (b) alone (Figure 6.2 from 2026-12-02)
    output/figures/fig_decomposition_2001.pdf/.png        panel (a) alone, drawn lower (the appendix figure from
                                                          2026-12-03, replacing the two-panel figure there)

With --forest: NOK - SEK at 12 months after the geopolitical-risk and supply shocks in the baseline and the 32
robustness alternatives, read from the per-specification tables (<spec>_nok_minus_sek.csv); no estimation. The
32 are the rows of model_summary.csv minus the baseline, the ladder steps ladder_kilian and ladder_gpr and the
split halves pre2015 and post2015. Versions without bands
(10_ordering_and_sign_duration.py, the 2026-03 dummy run, the local projections) are not plotted.
    output/figures/fig_robustness_h12.pdf/.png   two panels, median with 68% and 90% bands (Figure 6.3)
    output/figures/fig_robustness_dots_h12.pdf/.png   the same 33 medians as dots, one row per shock (Figure C.1
                                                      from V40, 2026-12-09)

Run:  python scripts/14_figures.py [--hd | --forest] [--force | --plot-only]
    --hd         historical decomposition instead of the impulse responses
    --forest     robustness forest plot; always drawn from the tables
    --force      write the figure even if the re-run differs from the earlier table by more than MC_TOL / HD_TOL
    --plot-only  redraw the figure from the path table (no estimation)
```

## `scripts/15_derived_numbers.py`

```text
Three sets of numbers in the thesis that are arithmetic on tables of earlier steps. Nothing is estimated.

    shares  Shares of real Brent's impact variance by shock, in the full sample and before and after 2015:
                w_k = b_k^2 / sum_j b_j^2,
            where b_k is the median impact response of real Brent (percent) to a one-standard-deviation shock k
            over the five identified global shocks. Medians, not computed draw by draw, so there are no bands and
            the shares are indicative. Read from baseline_, pre2015_ and post2015_nok_minus_sek.csv.
    forms   The supply shock in three model forms: levels (the baseline), the I(1) variables in first
            differences, and the global block in growth rates. Real Brent and NOK - SEK at h = 0, 3, 6, 12, 24
            (medians, one standard deviation), and NOK - SEK per +10% Brent on impact:
                10 * D_h / brent_0,
            from the medians (the draw-by-draw version of the baseline is supply_per10_median in h1b_gap.csv).
            Read from baseline_, first_differences_ and global_growth_rates_nok_minus_sek.csv.
    hd      The baseline historical decomposition of NOK - SEK since 2013-12, read at 2025-12 (the month before
            the 2026 conflict months), with 68% bands, and the change from 2025-12 to 2026-06. Read from
            decomposition_path.csv and decomposition_periods_figure_run.csv (both from 14_figures.py --hd). The
            actual change is taken from the open panel (data/processed/monthly_panel.parquet).

Outputs (model output only, no data rows), in output/tables/:
    brent_variance_shares.csv           sample, shock, Brent impact median, share
    supply_model_forms.csv              form, h, Brent median, NOK - SEK median, NOK - SEK per +10% Brent on impact
    decomposition_at_2025m12.csv        period, component, median, 68% band

Run:  python scripts/15_derived_numbers.py
```

## `scripts/16_narrative_checks.py`

```text
The supplementary file of the thesis (Section 5.8): the news checks of the geopolitical-risk shock (H2) and of the
instrument for geopolitical oil-price shocks (Appendix D, formerly H2b) in one table.
Nothing is estimated; the rows come from tables of earlier steps and from the news checks of the H2b instrument.
(V40, 2026-12-08: the H2a rows are labelled H2, as the thesis has three hypotheses; the
first-day windows and whole runs are those of the whole-file threshold of scripts 06 and 07. Appendix D's main version,
with the threshold over 2001-2026 (script 21), keeps 86 windows, 65 of them among these 172 and 21 that take the class
of their whole run. The H2b rows are labelled Appendix D, and the column in_headline_instrument is now
in_first_day_instrument: Appendix D reports the whole-file version only in its table note.)

    H2, dated events       the geopolitical-risk shock in known events (list A), in its ten largest months (B)
                             and in placebo months with financial or OPEC news (C); from geopolitical_events_lists.csv
                             (08_geopolitical_event_check.py). The events behind the ten largest months are our
                             own labels of the news in those months (TOP10_EVENTS below). Each event, top-10 and
                             placebo month has one dated news report, checked by hand (data/inputs/h2a_event_sources.csv).
    H2, GPR spike months     the months in which broad AI-GPR is more than 2 s.d. above its level or trend, and the
                             identified shocks in them; from gpr_spike_months.csv (step narr of 02).
    H2b, first-day windows   the 172 first-day windows of the main (headline) H2b instrument with the class checked by
                             hand (data/inputs/h2b_onset_news_sweep.csv); whether the window belongs to the 2026 Hormuz
                             war, and whether it is in the headline instrument, which drops the non-geopolitical (N)
                             windows and the Hormuz war (onset-sw-drop-N-no-hormuz in 07_h2b_screened_extensions.py).
    H2b, whole runs          the 175 whole runs of the earlier H2b instrument with their news classification
                             (data/inputs/h2b_episode_news_screen.csv); whether the run belongs to the Hormuz war, and
                             whether it is in the screened whole-run instrument without Hormuz, which drops the
                             confounded (C) and non-geopolitical (N) runs (screened-no-hormuz in 07). The headline
                             column is empty for these rows, as the headline instrument uses the first-day windows.
    (V32, 2026-12-07: the first-day windows added and the headline column corrected; until
    then it marked the screened whole-run instrument.)

Output (model output and the hand-classified news screen; no data rows): output/tables/narrative_checks.csv

Run:  python scripts/16_narrative_checks.py
```

## `scripts/17_validation.py`

```text
Tests of the estimation code on simulated data and against two published studies.

Code under test: model/bvar.py, identify.py and irf.py (the estimation and identification code of the model).

Simulated data (default): data from a known block-exogenous SVAR shaped like the model (oil block of 4 with the
first shock Cholesky-first and three sign-identified shocks; country block of 2), checking that
1. with a very loose prior the posterior mean equals OLS (the BVAR algebra is right);
2. the posterior covers the true reduced-form coefficients;
3. the Cholesky-first shock is recovered (exactly in a long sample);
4. the true sign-identified impact responses lie inside the identified set;
5. FEVD shares sum to 1;
6. the historical decomposition adds back to the data.

Real data (--real): the recursive VAR of Kilian (2009) and a sign-identified block BVAR for Norway as in
Peersman and Van Robays (2012), on our data.

Outputs: output/tables/validation_simulated.csv, validation_simulated_monte_carlo.csv, validation_kilian2009.csv,
         validation_peersman_van_robays2012.csv; output/figures/fig_validation_simulated.png,
         fig_validation_kilian2009.png, fig_validation_peersman_van_robays2012.png
Run:  python scripts/17_validation.py           (simulated data)
      python scripts/17_validation.py --real    (Kilian 2009 and Peersman and Van Robays 2012)
```

## `scripts/18_export_for_r.py`

```text
Write the baseline model's input data for the cross-check in R (r/bsvarsigns_check.R).

The file holds the transformed variables in model order and the exogenous regressors (11 month dummies and the
COVID dummies for 2020-03 to 2020-06), exactly as core.load builds them. It contains the LSEG swap
differential, so it is written to data/processed/restricted/ and must not be distributed.

Output:  data/processed/restricted/bsvarsigns_input.csv
Run:     python scripts/18_export_for_r.py      (then: Rscript r/bsvarsigns_check.R)
```

## `scripts/19_further_checks.py`

```text
Further checks added for V11 of the thesis (2026-12-01), each answering a point from the V10 reviews.

Steps (--steps, default all):
    gas     The baseline with the real European natural gas price (IMF via FRED PNGASEUUSDM, deflated by US CPI)
            as a sixth global variable, ordered last. The three oil shocks keep their impact signs; the fourth
            rotated column is an unrestricted shock orthogonal to them (as in the VIX-last alternative). Prior rule
            as the baseline (lambda and phi by marginal likelihood). 5,000 draws.
    gk      Prior-robust bounds for the sign-identified oil shocks (Giacomini and Kitagawa 2021). For each of 1,000
            reduced-form draws of the baseline posterior (same seed as the baseline), 20,000 uniform rotations are
            drawn; the admissible ones give the identified set of the supply and aggregate-demand responses of
            NOK - SEK. Reported: the set of posterior means (mean lower and upper bound), the robust 90% credible
            region (shortest interval that contains the whole identified set in 90% of the draws) and the
            posterior lower and upper probabilities of a positive response. Also the H1b gap (aggregate demand
            minus supply, per 10% rise in real Brent on impact) over the same rotations.
    split   The models before and after January 2015 with the baseline prior held fixed (lambda, phi and the own-
            lag prior means of the full-sample baseline), next to the subsample models of step 02 that reselect
            their prior. Draw i before 2015 is paired with draw i after (independent posteriors). Per pair: the
            shares w_k of the five global shocks in the impact variance of real Brent, the response of NOK - SEK
            per 1% Brent on impact and after 12 months, the oil beta sum_k w_k r_k at both horizons and its change,
            split into a mix part sum_k (w_k,after - w_k,before) r_k,before and a response part
            sum_k w_k,after (r_k,after - r_k,before) (App. E, Eq. E.3), and the reverse ordering.
    h2b     90% bands of the H2b gap G_h (Eq. 5.4) for the first-day instrument (without and with Hormuz) and the
            earlier whole-run instrument without Hormuz, same draws as 07_h2b_screened_extensions.py.
    m0      The oil-only ladder model (M0) per one-standard-deviation Brent innovation, next to the per-10% version
            of 13_additional_results.py (checked against ladder_oil_only.csv).
Added 2026-12-02 (review of V11):
    fevd    Forecast-error variance decomposition of NOK - SEK (and of NEER NO, NEER SE and real Brent) in the
            baseline (10,000 draws, the baseline's own draws) and with the March 2026 dummy (5,000 draws). Per draw:
            the share of each shock in the h-step forecast-error variance, with all ten shocks (five global, five
            country-block) in the denominator. The three sign-identified oil shocks are rotated among themselves
            only, so their joint share, the two Cholesky shares and the joint country-block share do not depend on
            the rotation within a draw (checked numerically); only the split among the three oil shocks does.
    end2025 The baseline on the sample 2001-04 to 2025-12, before the 2026 events, with the same prior rule
            (lambda and phi by marginal likelihood on that sample). 5,000 draws. Headline responses, run
            information and the H1b gap (aggregate demand minus supply per 10% real Brent on impact).
    march   The four treatments of March 2026 side by side: baseline, impulse dummy (re-run, 5,000 draws, to get the
            impact response), Student-t errors (stored) and the sample to 2025-12 (step end2025, run it first).
    split_keep  The common-prior split of step split with explosive draws kept in both subsamples.

Outputs, in output/tables/: gas_nok_minus_sek.csv, gas_run_info.csv, gk_bounds.csv, split_common_prior.csv,
    h2b_gap_bands.csv, ladder_oil_only_sd.csv, fevd_nok_minus_sek.csv, sample_to_2025m12_nok_minus_sek.csv,
    sample_to_2025m12_run_info.csv, sample_to_2025m12_h1b_gap.csv, march2026_versions.csv,
    split_common_prior_explosive_kept.csv
Run:  python scripts/19_further_checks.py [--steps gas gk split h2b m0 fevd end2025 march split_keep]
```

## `scripts/20_robustness_register.py`

```text
The robustness register as a supplementary file: the baseline and the 32 alternatives of the thesis (Appendix B,
robustness register; Figure 'forest') in one long table, for every identified shock and stored horizon.

Nothing is estimated. The rows come from the per-specification tables of 02_baseline_and_robustness.py
(<spec>_nok_minus_sek.csv) and the number of accepted posterior draws from model_summary.csv. The specifications,
their labels and groups are those of the forest plot (FOREST_ROWS in 14_figures.py), so the file, the figure and the
register table in the thesis list the same 33 rows. Values are copied as stored (4 decimals), not rounded again.

Proposed 2026-12-03: the register table could leave the PDF and be handed in as this file,
next to supplementary/narrative-checks.csv (vault decision 2026-12-03-appendix-registers-to-csv, proposed).

Output (model output only; no data rows): output/tables/robustness_register.csv

Run:  python scripts/20_robustness_register.py
```

## `scripts/21_h2b_threshold_window.py`

```text
Appendix D (Table D.1): the instrument for geopolitical oil-price shocks with the 2-s.d. flag threshold computed over
the model sample (April 2001 to June 2026) instead of the whole daily file (1960-2026-09).

    python scripts/21_h2b_threshold_window.py                       the Appendix D version (w2001), outputs below
    python scripts/21_h2b_threshold_window.py <threshold> [<outdir>] [--episodes-only]

Output (default threshold w2001, to output/tables/): h2b_all_w2001.csv (first stage, responses and gaps of every
instrument variant), lp_iv_w2001.csv (local projections on the instruments, Anderson-Rubin sets), episodes_onset_w2001.csv
and episodes_whole_w2001.csv (the flagged windows and runs: dates, Brent changes and news classes, all from public data).
Table D.1 uses the row onset-sw-drop-N-no-hormuz (first-day windows, N windows and the 2026 war dropped) at 12 months.

    threshold: w2001 = mean and s.d. over the model sample 2001-04-01 .. 2026-06-30 (Appendix D, the default)
               full  = the rule of scripts 06 and 07 (mean and s.d. over the whole daily file); reproduces their tables
                       (the Table D.1 note)
               w2021 = mean and s.d. over 2021-04-01 .. 2026-06-30 (Appendix D.3: F 0.2)
(V40, 2026-12-08: copied into the package from tools/checks/h2b_ref.py, added 2026-12-07, so that Appendix D can be reproduced from the zip; only this header, ROOT (one folder up), the default arguments and the
output folder changed.)

Everything else is as in scripts 02 (h2 + lp c), 06, 07 and 19 (h2b): baseline reduced form, 5000 draws, seed 2026, the
same posterior draws for every instrument. News classes: every new whole run lies inside one run of the thesis rule and
takes its hand-checked class; a new first-day window whose first day is a first day of the thesis rule takes that
window's hand-checked class (sweep) and the AI-proposed first-day class (fd); any other new first-day window takes the class of
its parent run (checked for the run, not for the window) and is counted as 'not window-checked'. Hormuz = the new
episodes inside the three Hormuz runs of the thesis rule.
```

## `scripts/22_lag_choice.py`

```text
The lag choice of Section 5.1.2 ("Levels, lags and deterministic terms"): the log marginal likelihood of
the baseline at p = 1 to 12 lags.

Two versions:
    common  every p on the same effective sample, 2002-04 to 2026-06 (the first 12 months are presample for all p);
            the comparison the thesis reports (six lags highest; three and twelve lags 5.4 and 2.8 lower)
    native  each p on its own effective sample (T - p observations); not comparable across p, as the data differ
In both, the tightness lambda (per block) and the DIO weight phi are re-chosen by marginal likelihood at each p,
exactly as the baseline does (core._lambda, core._persistence_grid). Everything else is the baseline specification.
(V40, 2026-12-09: moved into the package from tools/checks/lag_ml.py, added 2026-12-07, so that the
lag evidence can be reproduced; the numbers are unchanged.)

Output (model output only, no data rows): output/tables/lag_ml.csv
    version, p, effective start, T, lambda per block, phi, log ML (total, global block, country block),
    difference from six lags (vs_p6) and from the best p (vs_best)

Run:  python scripts/22_lag_choice.py          (about 10 minutes)
```
