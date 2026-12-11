# Restricted data (not included)

The two-year interest-rate swap rates for Norway and Sweden come from LSEG (Refinitiv) under an academic licence that does not allow redistribution, so they are not in this package. Every model uses the swap differential, so the model results cannot be reproduced without them.

To run the models, place the daily LSEG exports in this folder (or point `RESTRICTED_DIR` to the folder that holds them):

| File | Instrument (RIC) | Field used |
|---|---|---|
| `lseg_NOKAB6O2Y_eq_daily_<first date>_<last date>.csv` | NOK 2-year swap against 6-month NIBOR, `NOKAB6O2Y=` | `MID_PRICE` |
| `lseg_SEKAB3S2Y_eq_daily_<first date>_<last date>.csv` | SEK 2-year swap against 3-month STIBOR, `SEKAB3S2Y=` | `MID_PRICE` |

Each file has one row per trading day with a `date` column. `scripts/01_build_panel.py` averages the daily `MID_PRICE` to months (the two SEK months without a `MID_PRICE`, 2005-02 and 2009-01, are interpolated) and writes the model input to `data/processed/restricted/`, which must not be distributed either.

**How we retrieved them.** With the LSEG Workspace Python library (`lseg.data.get_history`), daily interval, field `MID_PRICE` (the mid of the swap rate, in percent), requested from 1980 and downloaded on 21 October 2026 under an NTNU student licence. The files hold whatever history LSEG returned for each RIC.
