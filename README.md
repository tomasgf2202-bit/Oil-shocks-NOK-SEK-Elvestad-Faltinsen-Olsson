# The Oil Price Paradox: Why the Cause Matters for the Norwegian Krone (code and data)

Morgan Kristiansen Elvestad, Tomas Gjedrem Faltinsen and Hans Bertil Olsson. Project thesis (TIØ4550 Specialization Project), Department of Industrial Economics and Technology Management, Norwegian University of Science and Technology (NTNU), December 2026. Supervisors: Sjur Westgaard and Morten Risstad.

This package reproduces the empirical results of the project thesis *The Oil Price Paradox: Why the Cause Matters for the Norwegian Krone (Oil-shock types and the Norwegian and Swedish currencies)*. The GitHub repository also holds the thesis itself (`thesis.pdf`). It estimates one monthly Bayesian structural VAR (2001-04 to 2026-06), in which broad geopolitical risk and the VIX are ordered first, three oil shocks (supply, aggregate demand, oil-specific demand) are identified by sign restrictions, and the Norwegian and Swedish effective exchange rates sit in a block-exogenous country block. The headline result is the response of NOK relative to SEK. The package also contains every robustness check and figure that the thesis reports.

## Requirements

- Python 3.13 with the packages in `requirements.txt` (pinned to the versions the results were made with):

  ```
  python -m venv .venv
  .venv\Scripts\activate          (Windows; on macOS/Linux: source .venv/bin/activate)
  pip install -r requirements.txt
  ```
- Optional, for the cross-check in R only: R 4.6 with the package `bsvarSIGNs` 3.0.
- The LSEG swap rates (see [Restricted data](#restricted-data)). Without them the data tables can be rebuilt, but no model can be estimated.
- From the GitHub repository only: the raw files whose terms do not allow us to pass them on (every FRED series, including the VIX, and three files in `other/`). Download them once with `python scripts/00_download_data.py` (see [Data](#data)). The zip handed in with the thesis already holds them.

## Running

```
python scripts/00_download_data.py from the GitHub repository only: the raw files the repository does not ship
python run_all.py                  steps 01-16 and 19-22, about 50 minutes on a laptop; outputs to output/
python run_all.py --validation     also step 17, the tests of the code on simulated data and published benchmarks
python compare_results.py          compares output/ with the stored results in results/
```

`run_all.py --list` shows the steps, and `--from <step>` resumes at a step. Each script can also be run on its own (`python scripts/05_h1b_gap.py`); `CODE.md` says what each script does, what it reads and writes, and how to run it. A script reads the outputs of earlier steps from `output/`, so run them in order the first time.

**What to expect.** On the same machine the data tables and marginal likelihoods are reproduced exactly, and the tables built from posterior draws to the fourth decimal (a run from the unpacked zip in a fresh environment, 9 December 2026: 88 of 154 tables identical, the rest within 0.001, and no number printed in the thesis changed). The posterior draws use a fixed seed, but on another computer one borderline explosive-root or sign check can go the other way and shift the random stream. The data tables and marginal likelihoods then still match exactly, while tables built from posterior draws differ by Monte Carlo noise: up to about 0.02 in response medians and about 1 log point in the historical decomposition. `python compare_results.py --tol 0.02` reports those as within tolerance.

## Layout

| Folder or file | Contents |
|---|---|
| `run_all.py`, `compare_results.py` | run everything; compare a run with the stored results |
| `thesis.pdf` | the thesis (GitHub repository only; the zip is handed in with it) |
| `CODE.md` | what each file in `model/` and `scripts/` does, what it reads and writes, and how to run it |
| `REFERENCES.md` | the works the thesis cites, with DOI or URL links |
| `LICENSE`, `CITATION.cff` | MIT licence for the code (not for the raw data); how to cite |
| `model/` | the estimation code: `bvar.py` (block-exogenous BVAR), `bvar_full.py` (without block exogeneity), `identify.py` (Cholesky and sign restrictions), `irf.py` (responses and decompositions), `core.py` (data loading, specifications, estimation), `config.py` (folders) |
| `scripts/` | one script per analysis, numbered in run order (below) |
| `r/bsvarsigns_check.R` | the baseline estimated with the R package bsvarSIGNs |
| `data/raw/` | the open raw data, by source (below); in the GitHub repository only the files whose terms allow passing them on, the rest from `scripts/00_download_data.py` |
| `data/inputs/` | the news classification of the 175 episodes of the instrument of Appendix D (called H2b in the code) (`h2b_episode_news_screen.csv`): class, event and news source per episode; the same for the 172 first-day windows (`h2b_onset_news_screen.csv`, and the full re-sweep `h2b_onset_news_sweep.csv`; checks). `h2a_event_sources.csv`: a dated news report for each event, top-10 month and placebo month of the geopolitical-risk check (Section 6.4), found by web search and checked by hand by Hans Bertil (`verified_by`); step 16 writes them into the supplementary file. One sheet that no script reads: `h2b_whole_run_sources_proposed.csv`, proposed news sources for 81 whole runs of the instrument with a weak source, found by web search and not checked by hand (`verified_by` is empty) |
| `data/restricted/` | empty: place the LSEG swap files here |
| `data/processed/` | written by step 01 |
| `results/` | the tables (`tables/`, CSV) and figures (`figures/`) reported in the thesis |
| `output/` | written by a run |

## Scripts

| Step | What it does | Main outputs |
|---|---|---|
| `00_download_data` (not in `run_all.py`) | downloads the raw files that the GitHub repository does not ship; not needed with the zip | `data/raw/fred/`, three files in `data/raw/other/` |
| `01_build_panel` | monthly panel from the raw files | `data/processed/`, `panel_coverage.csv` |
| `02_baseline_and_robustness` | prior search; the baseline; every one-change alternative (model ladder, GPR measures, risk variable, priors and errors, lags and transformations, variables, peer currencies, Kilian–Murphy bound, split at 2015, prior tightness); H2b instrument and proxy SVARs; split-sample test; historical decomposition; local projections; cointegration | `baseline_nok_minus_sek.csv`, `<alternative>_nok_minus_sek.csv`, `model_summary.csv`, `prior_search.csv`, `h2b_gap.csv`, `split_2015_test.csv`, `decomposition_periods.csv`, `local_projections.csv`, `lp_iv.csv` |
| `03_data_description` | summary statistics, unit-root tests, the NOK/SEK/Brent figure | `data_summary.csv`, `data_periods.csv`, `fig_nok_sek_brent` |
| `04_march_2026_dummy` | the baseline with an impulse dummy for March 2026, next to the baseline | `march2026_dummy.csv` |
| `05_h1b_gap` | aggregate demand against supply at the same oil-price size (H1b) | `h1b_gap.csv` |
| `06_h2b_news_screened` | the H2b gap after the news screen of the instrument episodes | `h2b_news_screened.csv`, `h2b_calendar_booking.csv`, `h2b_onset_screened.csv` |
| `07_h2b_screened_extensions` | the screened instrument against the Känzig proxy, and LP-IV | `h2b_screened_extensions_*.csv` |
| `08_geopolitical_event_check` | the geopolitical shock in dated events and placebo months | `geopolitical_events_*.csv` |
| `09_explosive_draws` | where explosive draws arise, and keeping them | `explosive_roots.csv`, `explosive_keep.csv` |
| `10_ordering_and_sign_duration` | VIX ordered first; sign restrictions held for 12 months | `ordering_and_sign_duration.csv` |
| `11_rotation_sampler_check` | the Arias–Rubio-Ramírez–Waggoner sampler instead of ours | `rotation_sampler_*.csv` |
| `12_no_block_exogeneity` | the baseline without block exogeneity; adds the R results | `no_block_exogeneity_*.csv` |
| `13_additional_results` | oil-only model on the common prior, the decomposition with the March 2026 dummy, responses of every variable, responses per unit of each shock before and after 2015 | `ladder_oil_only.csv`, `decomposition_periods_march2026_dummy.csv`, `baseline_irf_all_variables.csv`, `largest_shocks.csv`, `mix_vs_response_scales.csv` |
| `14_figures` | the response figure, the decomposition (since 2013, and in two panels from 2001), the robustness figure | `fig_irf_nok_minus_sek`, `fig_decomposition_since_2013`, `fig_decomposition_two_panel`, `fig_robustness_dots_h12`, `fig_robustness_h12` |
| `15_derived_numbers` | no estimation: shares of the shocks in real Brent's impact variance (full sample, before and after 2015), the supply shock in the three model forms, the decomposition since 2013-12 read at 2025-12 | `brent_variance_shares.csv`, `supply_model_forms.csv`, `decomposition_at_2025m12.csv` |
| `16_narrative_checks` | no estimation: the news checks of the two geopolitical shocks in one table (the supplementary file of Section 5.8: H2 events and spike months; for the instrument of Appendix D, the 172 first-day windows and the 175 whole runs of the whole-file threshold) | `narrative_checks.csv` |
| `19_further_checks` | checks added for V11 of the thesis: the European gas price in the global block, prior-robust (Giacomini-Kitagawa) bounds for the oil shocks, the models before and after 2015 with the baseline prior and the mix/response split of the oil beta (draw by draw), 90% bands of the H2b gap, M0 per one-standard-deviation shock; added later: the forecast-error variance decomposition, the sample to 2025-12, four treatments of March 2026 side by side, the 2015 split with explosive draws kept | `gas_nok_minus_sek.csv`, `gas_run_info.csv`, `gk_bounds.csv`, `split_common_prior.csv`, `h2b_gap_bands.csv`, `ladder_oil_only_sd.csv`, `fevd_nok_minus_sek.csv`, `sample_to_2025m12_nok_minus_sek.csv`, `sample_to_2025m12_run_info.csv`, `sample_to_2025m12_h1b_gap.csv`, `march2026_versions.csv`, `split_common_prior_explosive_kept.csv` |
| `21_h2b_threshold_window` | Appendix D: the instrument for geopolitical oil-price shocks with the flag threshold over 2001-04 to 2026-06 (first stage, responses, gaps against the sign-identified supply shock and the Känzig proxy, LP-IV with Anderson–Rubin sets); `python scripts/21_h2b_threshold_window.py full` reproduces the whole-file numbers of steps 06 and 07 | `h2b_all_w2001.csv`, `lp_iv_w2001.csv`, `episodes_onset_w2001.csv`, `episodes_whole_w2001.csv` |
| `20_robustness_register` | no estimation: the baseline and the 32 robustness alternatives in one long table, every identified shock at 0, 3, 6, 12 and 24 months, from the per-specification tables (proposed 2026-12-03 as a supplementary file in place of the register table in the appendix) | `robustness_register.csv` |
| `22_lag_choice` | the lag choice: log marginal likelihood of the baseline at 1 to 12 lags, on a common sample from 2002-04 and on each lag's own sample, with the prior re-chosen at each lag length (about 10 minutes) | `lag_ml.csv` |
| `17_validation` (with `--validation`) | the code on simulated data from a known SVAR; Kilian (2009) and Peersman and Van Robays (2012) on our data | `validation_*.csv` |
| `18_export_for_r`, then `r/bsvarsigns_check.R` | the baseline input for R (restricted), and the R estimation | `bsvarsigns.csv`, `bsvarsigns_compare.csv` |

The R check is not part of `run_all.py`. To run it: `python scripts/18_export_for_r.py`, then `Rscript r/bsvarsigns_check.R` (about 25 minutes), then `python scripts/12_no_block_exogeneity.py --add-r`.

## Where each table and figure from the thesis comes from

Numbers as in the final version of the thesis (V40, December 2026). Each file is in `results/tables/` (figures in `results/figures/`), with the step that writes it in brackets.

| Thesis | Content | File (step) |
|---|---|---|
| Table 4.2 | summary statistics and unit-root tests | `data_summary.csv` (03); the period changes in Section 4.4: `data_periods.csv` (03) |
| Section 4.3, text | Johansen trace tests (rank three in the full system, one among the six integrated series, none for real Brent with the two effective rates) | `johansen.csv` (02) |
| Figure 4.1 | NOK and SEK effective rates and real Brent | `fig_nok_sek_brent` (03) |
| Section 5.1.2, text | six lags give the highest marginal likelihood of one to twelve; three and twelve lags 5.4 and 2.8 lower | `lag_ml.csv` (22; rows `common`, column `vs_p6`) |
| Section 4.4, text | the March 2026 supply shock (9.6 s.d.) against the largest before 2026 (2.4) | `largest_shocks.csv` (13) |
| Table 6.1 | the model ladder | `ladder_oil_only.csv` (13), `ladder_oil_only_sd.csv` (19), `ladder_kilian_nok_minus_sek.csv`, `ladder_gpr_nok_minus_sek.csv`, `baseline_nok_minus_sek.csv` (02) |
| Table 6.2 | responses to the five global shocks, with and without the March 2026 dummy | `baseline_nok_minus_sek.csv` (02), `march2026_dummy.csv` (04) |
| Figure 6.1 | impulse responses, months 0 to 24 | `fig_irf_nok_minus_sek`, `baseline_irf_path.csv` (14) |
| Table 6.3 | the individual currencies, global variables and country differentials | `baseline_irf_all_variables.csv` (13) |
| Table 6.4 | the supply shock across model versions (model forms, March 2026, local projections) | `supply_model_forms.csv` (15), `first_differences_nok_minus_sek.csv`, `first_differences_run_info.csv`, `global_growth_rates_run_info.csv`, `local_projections.csv`, `lp_lag_augmented.csv` (02), `no_block_exogeneity_compare.csv`, `no_block_exogeneity_run_info.csv` (12; the R row from `bsvarsigns_compare.csv`), `march2026_versions.csv`, `sample_to_2025m12_h1b_gap.csv` (19) |
| Section 6.4, text | the geopolitical-risk shock in dated events, placebo months and GPR spike months | `geopolitical_events_lists.csv` (08); `gpr_spike_months.csv`, `gpr_spike_joint.csv` (02) |
| Table 6.5 | aggregate demand against supply per 10 percent real Brent (H1b) | `h1b_gap.csv` (05); the sample to 2025M12: `sample_to_2025m12_h1b_gap.csv` (19) |
| Table 6.6 | forecast-error variance decomposition | `fevd_nok_minus_sek.csv` (19) |
| Table 6.7 | historical decomposition by period | `decomposition_periods.csv` (02), `decomposition_periods_figure_run.csv` (14 `--hd`; the columns to 2025M12 and the 2025M12 to 2026M06 change); the column 2016M12 to 2025M12 on its own: `decomposition_periods_2016m12_2025m12.csv` (14 `--hd`); the reading at 2025M12: `decomposition_at_2025m12.csv` (15), with the 90% bands of that column from `decomposition_path.csv` (14 `--hd`, rows dated 2025-12); panel B: `decomposition_periods_march2026_dummy.csv` (13) |
| Figure 6.2 | historical decomposition since December 2013 with 90% bands | `fig_decomposition_since_2013`, `decomposition_path.csv` (14 `--hd`) |
| Table 6.8 | shock shares and responses before and after 2015 with the baseline prior | `split_common_prior.csv` (19) |
| Figure 6.3 | the baseline and the 32 alternatives after 12 months, with credible bands | `fig_robustness_h12` (14 `--forest`), `<alternative>_nok_minus_sek.csv` and `model_summary.csv` (02) |
| Table C.1 | log marginal likelihood over the prior hyperparameters | `prior_search.csv` (02) |
| Table C.2 | with and without block exogeneity, and in bsvarSIGNs | `no_block_exogeneity_compare.csv` (12; the R rows from `bsvarsigns_compare.csv`) |
| Table C.3 | explosive draws | `explosive_roots.csv` (09), `model_summary.csv` (02) |
| Figure C.1 | the medians of Figure 6.3 as dots, one row per shock | `fig_robustness_dots_h12` (14 `--forest`), `<alternative>_nok_minus_sek.csv` (02) |
| Table C.4 | local projections and identification checks | `local_projections.csv`, `lp_lag_augmented.csv`, `posterior_tail_probabilities.csv`, `h2b_proxy_irfs.csv` (02), `ordering_and_sign_duration.csv` (10) |
| Table C.5 | local-projection interaction from January 2015 | `local_projections.csv` (02) |
| Table C.6 | prior-robust bounds for the supply and aggregate-demand shocks | `gk_bounds.csv` (19) |
| Appendix C, text | tests of the code; the alternative sampler; residual autocorrelation | `validation_*.csv` (17), `rotation_sampler_*.csv` (11), `model_summary.csv` (columns `LB12_p_NO`, `LB12_p_SE`) |
| Table D.1 | the instrument for geopolitical oil-price shocks at 12 months, threshold over 2001–2026 (row `onset-sw-drop-N-no-hormuz`) | `h2b_all_w2001.csv`, `lp_iv_w2001.csv` (21); the whole-file numbers in its note: `h2b_onset_screened.csv` (06), `h2b_screened_extensions_gap.csv` (07), `h2b_gap_bands.csv` (19); the band of the gap against the Känzig proxy: `python scripts/21_h2b_threshold_window.py full` (`h2b_all_full.csv`) |
| Supplementary file `narrative-checks.csv` | the news checks of Section 5.8 and Appendix D, one row each | `narrative_checks.csv` (16) |
| Supplementary file `robustness-register.csv` | the baseline and the 32 alternatives, every identified shock at 0, 3, 6, 12 and 24 months | `robustness_register.csv` (20) |

Tables 2.1, 2.2, 3.1, 4.1, 5.1, 5.2, B.1, B.2 and C.7 and Figures 3.1 and 5.1 come from no code: they report the literature, the expected signs, the definitions of the variables, restrictions and assumptions, the data sources and the modelling choices, and the two figures are drawn in LaTeX.

A few outputs support the reported ones but are not printed in the thesis: one `<spec>_run_info.csv` per specification (collected in `model_summary.csv`), `ladder_oil_only_info.csv` (13), `geopolitical_channels.csv` (02), `geopolitical_events_series.csv` (08), the gas price in the global block and the other checks of step 19 that the text does not print, the other H2b tables of steps 02, 06 and 07 (the earlier instrument versions behind Appendix D), the figure `fig_decomposition_two_panel` (14 `--hd`, both periods) and the three validation figures `fig_validation_*` (17).

## Data

All data except the two-year swap rates are public. The raw files used for the thesis were downloaded between 19 October and 3 November 2026. The zip handed in with the thesis, which goes only to the examiners, holds all of them in `data/raw/`. The GitHub repository holds only the files that their publishers' terms clearly or very likely let us pass on (BIS, Eurostat, IMF, Statistics Sweden, Statistics Norway, EIA, Känzig and AI-GPR; see the terms table below). `scripts/00_download_data.py` downloads the rest from their sources: every FRED file (FRED's terms do not allow passing on stored FRED content, and Cboe's do not allow passing on the VIX) and `gpr_monthly.xls`, `bex_indices_20261005.xlsx` and `cpb_wtm_2026m08.xlsx`, whose terms are unclear. Several sources revise their history (FRED, the BIS and the EIA revise recent months, and the AI-GPR index may be revised), so a fresh download can move the results slightly.

| File in `data/raw/` | Source | Series |
|---|---|---|
| `bis/WS_EER_M.N.B.NO.csv`, `..SE.csv` | Bank for International Settlements | nominal broad effective exchange rates, Norway and Sweden |
| `fred/NBCABIS.csv`, `NBAUBIS.csv` | BIS via FRED | nominal broad effective exchange rates, Canada and Australia |
| `fred/RNNOBIS.csv`, `RNSEBIS.csv` | BIS via FRED | real narrow effective exchange rates, Norway and Sweden |
| `eurostat/sts_inpr_m_M.PRD.C.SCA.I21.{NO,SE}.csv` | Eurostat | industrial production, manufacturing (C), seasonally and calendar adjusted |
| `fred/MCOILBRENTEU.csv`, `DCOILBRENTEU.csv` | EIA via FRED | Brent spot price, monthly and daily |
| `fred/PNGASEUUSDM.csv` | IMF via FRED | European natural gas price (only the gas check of step 19 uses it, but every specification loads it) |
| `fred/CPIAUCSL.csv` | BLS via FRED | US consumer prices (to deflate Brent) |
| `fred/EXNOUS.csv`, `EXSDUS.csv`, `EXUSEU.csv` | Federal Reserve via FRED | NOK, SEK and EUR exchange rates against the USD |
| `fred/IR3TIB01NOM156N.csv`, `IR3TIB01SEM156N.csv` | OECD via FRED | 3-month interbank rates, Norway and Sweden |
| `fred/IGREA.csv` | Federal Reserve Bank of Dallas via FRED | Kilian index of global real economic activity |
| `fred/VIXCLS.csv` | Cboe via FRED | VIX |
| `imf/NOR.CPI._T.IX.M.csv`, `SWE.CPI._T.IX.M.csv` | IMF | consumer prices, Norway and Sweden |
| `other/eia_intl_bulk.zip` | EIA | international energy statistics (world crude oil production) |
| `other/cpb_wtm_2026m08.xlsx` | CPB Netherlands Bureau for Economic Policy Analysis | World Trade Monitor, August 2026 release (world industrial production) |
| `other/ai_gpr_daily.csv` | Iacoviello and Tong | AI-based geopolitical risk index, daily, with oil-related threats and acts |
| `other/gpr_monthly.xls` | Caldara and Iacoviello (2022) | geopolitical risk index, monthly |
| `other/bex_indices_20261005.xlsx` | Bekaert, Engstrom and Xu (2022) | risk aversion index |
| `other/kanzig_oilsupplynews_2025M12.xlsx`, `kanzig_VARdata.xlsx` | Känzig (2021), CC BY 4.0 | oil supply news shocks and the data of his VAR |
| `scb/TAB443_*.csv` | Statistics Sweden | monthly GDP indicator |
| `ssb/09190_*.csv` | Statistics Norway | GDP Mainland Norway, quarterly |

### Terms of use of the raw files

Checked against each publisher's published terms on 28 November 2026. This is our reading of those terms, not legal advice. Cite every source as in the thesis's data appendix.

| File(s) | Terms | May the file be passed on? |
|---|---|---|
| `scb/TAB443_*.csv` | Statistics Sweden: CC0 | yes; "Source: Statistics Sweden" recommended |
| `ssb/09190_*.csv` | Statistics Norway: CC BY 4.0 (applies to StatBank and its API) | yes, crediting Statistics Norway with a link to the licence |
| `eurostat/*.csv` | Eurostat: reuse allowed with the source acknowledged (Commission Decision 2011/833/EU) | yes; cite the dataset (`sts_inpr_m`) and the access date |
| `bis/*.csv` | BIS statistics: use is unrestricted, provided the BIS is cited and not implied to endorse the use | yes, citing the BIS |
| `imf/*.csv` | IMF special terms for statistical data: may be copied and passed on if shown accurately, with the IMF cited as the source | yes; "Source: International Monetary Fund, International Financial Statistics / CPI" |
| `other/eia_intl_bulk.zip` | EIA: US government data, public domain | yes; attribution requested |
| `other/kanzig_*.xlsx` | Känzig: CC BY 4.0 (README of `dkaenzig/oilsupplynews`) | yes, citing Känzig (2021) and the vintage |
| `other/ai_gpr_daily.csv` | Iacoviello and Tong: CC BY 4.0 stated on the AI-GPR web page; the page does not say in so many words that the data files are covered | very likely yes, citing Iacoviello and Tong (2026) |
| `fred/EXNOUS.csv`, `EXSDUS.csv`, `EXUSEU.csv`, `IGREA.csv` | FRED label "Public Domain: Citation Requested" (checked for `EXNOUS` and `IGREA`; the other two are in the same Federal Reserve G.5 release) | yes, citing the source and FRED |
| `fred/MCOILBRENTEU.csv`, `DCOILBRENTEU.csv`, `CPIAUCSL.csv` | EIA and BLS data, public domain at the source; the FRED label was not checked | very likely yes, citing the source and FRED |
| `fred/NBCABIS.csv`, `NBAUBIS.csv`, `RNNOBIS.csv`, `RNSEBIS.csv` | FRED label "Copyrighted: Citation Required" (BIS copyright, BIS terms apply); checked for `NBCABIS` and `RNNOBIS` | yes under the BIS terms; FRED's general terms bar passing on archived FRED content, so taking these from the BIS directly is cleaner |
| `fred/IR3TIB01NOM156N.csv`, `IR3TIB01SEM156N.csv` | FRED label "Copyrighted: Citation Required" (OECD Main Economic Indicators); OECD's own licence not checked | open: check the OECD terms, or take the series from the OECD directly |
| `fred/PNGASEUUSDM.csv` | IMF Primary Commodity Prices via FRED; the FRED label and the IMF terms for this series were not checked | open; the GitHub repository downloads it, like every FRED file |
| `other/cpb_wtm_2026m08.xlsx` | CPB: publications may be copied and passed on with CPB acknowledged; nothing says whether the data files are covered | open: ask CPB (wtm@cpb.nl) |
| `other/gpr_monthly.xls` | Caldara and Iacoviello: no licence or terms found | open: ask the authors |
| `other/bex_indices_20261005.xlsx` | Bekaert, Engstrom and Xu: no licence or terms stated, only a request to cite the paper | open: ask the authors |
| `fred/VIXCLS.csv` | FRED label "Copyrighted: Citation Required"; Cboe copyright, "Reprinted with permission". Cboe's terms allow one copy for personal, non-commercial use and bar passing data on without its written consent | **no**, unless Cboe agrees (permissions@cboe.com) |

FRED's general terms also bar passing on stored FRED content to third parties, so the GitHub repository downloads every `fred/` file instead of shipping it, together with the three files in `other/` marked "open". The 3-month interbank rates (OECD via FRED, marked "open") are FRED files and are downloaded too.

### Restricted data

The two-year NOK and SEK interest-rate swap rates come from LSEG (Refinitiv) under an academic licence that does not allow redistribution, so they are not in this package. The swap differential is in the country block of every specification, so the model results cannot be reproduced without them. See `data/restricted/README.md` for the files and fields the code expects.
