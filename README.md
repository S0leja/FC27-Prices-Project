# FC27 Ultimate Team price model

Predicts the PC market price of EA Sports FC 27 Ultimate Team player cards from what is on the card (rating, position,
face stats, skill moves, weak foot, detailed attributes), and points out cards the market prices well above or below
what their stats suggest.

For each card it predicts three things, each with an 80% range and a confidence flag:

- **Launch price**: median of the first 3 days the card had a price (the September launch spike).
- **Settled price**: median of the last 14 days (late October to 9 November 2026).
- **Rise or drop**: how far the card moves from launch to settled, given its real launch price.

A separate card-entry model prices a card from its face alone (for example a promo you type in), and the same trees
run in the browser through `src/card_entry.js`.

## Results

Scored on 86 cards that were locked away before any modelling choice and never used for training or tuning
(stats + Futbin role rating and rank, no popularity):

| Target | Median error | Within 20% of the real price | 80% range holds the real price |
|---|---|---|---|
| Settled price | **6.5%** (95% CI 3.8 to 9.1) | 74% | 77% |
| Rating-only baseline, settled | 13.2% | | |
| Constant (train median), settled | 43.5% | | |
| Launch price | 24.7% (95% CI 16.0 to 37.0) | 45% | 88% |

- **Rise or drop:** direction right on 90% of test cards that moved more than 20%; AUC 0.93 for "fell over 20%" and 0.87 for
  "rose over 20%"; mean absolute log error 0.26 against 0.53 for a constant guess.
- **Card-entry model (face only):** settled 4.2% to 4.9% median error depending on which optional inputs are given,
  launch 18.5% to 33.6%.
- **By confidence flag (settled):** high (predicted under 3K) 3.8% on 63 cards, medium (3K to 20K) 9.3% on 15 cards,
  low (20K and above) 113% on 8 cards.

### Where it fails

Cards above about 20K. Their price depends on things few cards share and the stats only partly show: pace combined with a
high rating, weak foot, acceleration and agility, and how the card plays in game. Only about 30 cards in the data are in
that group, so the model flags every prediction above 20K as low confidence. Read those as "expensive", not as a price.

Other limits: one game, one platform (PC), 55 days of prices, base gold cards rated 82 to 91. The test set is small (86
cards, 8 above 20K), so every number has a wide interval, and it has been scored 7 times over the project (each look is
logged), so it is not perfectly untouched.

## What drives price

- The market has two regimes. Most cards follow a **rating ladder** set by squad-building demand (outfield cards with pace
  under 85 have medians of roughly 1.2K at 84, 5.6K at 86, 12K at 88 and 62K at 90). **Fast cards rated 88+** break away
  from it: pace 90+ cards sell for 8x the ladder at 88 and over 30x at 90.
- Within a rating, **pace** is the strongest single stat (Spearman 0.56 with rating-adjusted log price), but what matters is
  burst (acceleration and agility) more than the pace number, plus **weak foot** among fast cards.
- **Futbin's best-role rating and rank** capture most of this in one number. Cards ranked in the top 25 at their best role
  sell at 2x to 5x their rating's median; below that rank there is no premium.
- Body type, acceleration type, playstyles and community chemistry styles add nothing measurable on their own.

## How it works

1. **Data.** Attributes come from the Kaggle dataset
   [EA Sports FC 27 player ratings](https://www.kaggle.com/datasets/mikedpad/ea-sports-fc27-player-ratings) (base cards, no
   prices). Daily PC prices for every base gold card rated 82+ (446 cards, 16 September to 9 November 2026) and the role
   ratings were read from public Futbin player pages. A price of 0 means no listing and is treated as missing.
2. **Join.** `price_join.py` links a price row to a Kaggle player only if it is the exact base ("Normal") version and the
   rating, six face stats, skill moves and weak foot all agree, so a promo can never be matched to a base card. 445 of 446
   cards link; 428 have both a launch and a settled price.
3. **Locked split.** `holdout.py` splits the cards once, 342 train and 86 test, stratified by price band and saved to
   disk, and refuses to redraw it. Settings are chosen by cross-validation inside the train cards only.
4. **Model.** Each card's log price is predicted relative to a monotonic rating ladder (isotonic regression of median log
   price per rating), with scikit-learn's `HistGradientBoostingRegressor` learning the rest from stats and role features.
   The settled model fits absolute error, which targets the median price.
5. **Ranges.** 80% ranges come from held-out errors inside the train cards, per predicted-price band (split conformal),
   and a nested cross-validation inside train checks that they hold about 80% of unseen cards. Nothing is predicted
   below 650 coins, the market floor.
6. **Value list.** Every card is compared with a price from a model that never saw it (5-fold inside train for train cards,
   the frozen model for test cards). A card is called under- or overvalued only when its real price falls outside its 80%
   range.
7. **Earlier stage.** Before the final dataset, the project used 14 days of hourly prices for 258 cards. From that stage
   come `train.py` (median-price model with popularity and role features), `price_dataset.py` (no-look-ahead daily
   features) and `direction.py` (walk-forward test of whether a price is lower 1, 3 or 7 days later: 1-day AUC 0.75 and 66%
   accuracy against 54% for the majority class; no edge at 3 or 7 days).

## Repository layout

| File | What it does |
|---|---|
| `src/kaggle_players.py`, `src/kaggle_features.py` | Load the Kaggle ratings and build about 100 price-free features |
| `src/price_join.py` | Base-card-only join between price rows and Kaggle players |
| `src/final_dataset.py` | Loader for the 446-card price dataset and the launch / settled targets |
| `src/holdout.py` | Locked train/test split, train-only setting selection, logged test runs |
| `src/portable.py` | Final model: train, test, per-card report, value list, export, predict |
| `src/card_entry.py`, `src/card_entry.js` | Card-face model and its browser version |
| `src/train.py`, `src/price_dataset.py`, `src/direction.py`, `src/price_query.py`, `src/futbin_features.py` | Earlier stage (258-card hourly history) |
| `src/similar.py`, `src/snapshot_diff.py` | Look-alike players; rating changes between two Kaggle snapshots |
| `src/check_*.py` | Self-checks (see below) |
| `scripts/check_secrets.py`, `.githooks/pre-commit` | Pre-commit scan for secrets and data files |

## Running it

Python 3.12. Node.js is optional (used by one check).

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export PYTHONPATH=src

.venv/bin/python src/portable.py train                 # fit on the 342 train cards
.venv/bin/python src/portable.py report "Mbappe"       # one card: prices, ranges, value verdict, what moves its price
.venv/bin/python src/portable.py value                 # under/overvalued list
.venv/bin/python src/card_entry.py predict --rating 88 --pos ST --pac 92 --sho 85 --pas 79 --dri 90 --def 60 --phy 73 --sm 4 --wf 5
```

**The data is not included.** The Kaggle file can be downloaded from the link above into `data/kaggle/`. The price data is
third-party content and is not redistributed, so the model commands need your own copy in the layout `final_dataset.py`
describes. These self-checks run on synthetic data and need no download:

```
.venv/bin/python src/check_price_dataset.py     # changing future prices must not change any feature (no look-ahead)
.venv/bin/python src/check_futbin_features.py   # role-feature parsing and join
```

The other checks need the data files: `check_price_join.py` (a promo, lowercase variant or duplicate card must never link to
a base card), `check_final_dataset.py`, `check_portable.py` (range maths, price floor, the split is 342/86 and disjoint, the
model was trained on exactly the train cards) and `check_card_entry.py` (the browser predictor matches Python on every
card).

## Data and licence

Code is under the MIT licence. Player data belongs to its sources (EA Sports via the Kaggle dataset, prices via Futbin)
and is not part of this repository or its licence. This is a personal, non-commercial project and is not affiliated with
EA Sports or Futbin.
