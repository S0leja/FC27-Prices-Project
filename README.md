# FC27 Ultimate Team price model

Predicts the PC market price of EA Sports FC 27 Ultimate Team player cards from what is on the card: rating, position,
face stats, skill moves, weak foot and detailed attributes. It also flags cards the market prices well above or below
what their stats suggest. It is for anyone who wants to study how card stats drive Ultimate Team prices, or to price a
card that is not in the data, such as a promo.

For each card it predicts three things, each with an 80% range and a confidence flag:

- **Launch price**: median of the first 3 days the card had a price.
- **Settled price**: median of the last 14 days (to 9 November 2026).
- **Rise or drop**: the move from launch to settled, given the real launch price.

## Prerequisites and installation

- Python 3.12
- Node.js (optional, used only by `src/check_card_entry.py`)

```bash
git clone https://github.com/S0leja/FC27-Prices-Project.git
cd FC27-Prices-Project
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Pinned dependencies: pandas 3.0.6, numpy 2.5.4, scikit-learn 1.9.1, joblib 1.6.0.

**The data is not included.** Download the Kaggle dataset
[EA Sports FC 27 player ratings](https://www.kaggle.com/datasets/mikedpad/ea-sports-fc27-player-ratings) into
`data/kaggle/` (the code reads `data/kaggle/players.csv`). The price data is third-party content and is not
redistributed. The model commands need your own copy in `data/pulls/20261110/`, in the layout `src/final_dataset.py`
describes.

## Quickstart

Run every command from the project root with `PYTHONPATH=src`, because the scripts import each other by module name.

```bash
export PYTHONPATH=src
.venv/bin/python src/portable.py train            # fit on the 342 train cards
.venv/bin/python src/portable.py report "Mbappe"  # one card: prices, ranges, value verdict, what moves its price
.venv/bin/python src/portable.py value            # under/overvalued list
```

Price a card from its face alone, for example an 85-rated centre-back:

```bash
.venv/bin/python src/card_entry.py train
.venv/bin/python src/card_entry.py predict --rating 85 --pos CB --pac 70 --sho 45 --pas 68 --dri 70 --def 86 --phy 84 --sm 2 --wf 3
```

```text
inputs used: face
  launch         3,075  (80% range 946 to 9,996, medium confidence)
  settled        2,865  (80% range 2,509 to 3,271, high confidence)
```

Add `--acc` and `--agi` (acceleration and agility) or `--fbr` (Futbin best-role rating) to use a model trained with
those inputs. Leave them out and the command uses a model trained without them. For goalkeepers, pass the six card
stats in card order (diving, handling, kicking, reflexes, speed, positioning) as `--pac` to `--phy`.

The value list ends with a summary line:

```text
428 cards; verdicts {'fair': 343, 'overvalued': 60, 'undervalued': 25}; median out-of-fold error 4.9% -> data/models/value_v4.csv
```

### Results

Scored on 86 test cards locked away before any modelling choice (stats + Futbin role rating and rank, no popularity):

| Target | Median error | Within 20% | 80% range holds the real price |
|---|---|---|---|
| Settled price | 6.5% (95% CI 3.8 to 9.1) | 74% | 77% |
| Settled, rating-only baseline | 13.2% | | |
| Launch price | 24.7% (95% CI 16.0 to 37.0) | 45% | 88% |

- **Rise or drop:** direction right on 90% of test cards that moved more than 20%.
- **Card-entry model:** settled 4.2% to 4.9%, launch 18.5% to 33.6%, depending on the optional inputs.
- **Weak spot:** cards above about 20K (113% median error on 8 test cards). Every such prediction is flagged as low
  confidence. Read it as "expensive", not as a price.

Limits: one game, one platform (PC), 55 days of prices, base gold cards rated 82 to 91.

## What drives price

- **Two regimes.** Most cards follow a rating ladder set by squad-building demand: outfield cards with pace under 85
  have medians of roughly 1.2K at 84, 5.6K at 86, 12K at 88 and 62K at 90. Fast cards rated 88+ break away: pace 90+
  cards sell for 8x the ladder at 88 and over 30x at 90.
- **Pace, then burst.** Within a rating, pace is the strongest single stat (Spearman 0.56 with rating-adjusted log
  price). Acceleration and agility matter more than the pace number itself. Among fast cards, weak foot separates them
  most.
- **Best-role rank.** Futbin's best-role rating and rank capture most of this in one number. Cards ranked in the top 25
  at their best role sell at 2x to 5x their rating's median. Below that rank there is no premium.
- **What adds nothing on its own:** body type, acceleration type, playstyles (including PlayStyle+) and community
  chemistry styles.

## How it works

1. **Data.** Attributes come from the Kaggle dataset (base cards, no prices). Daily PC prices for every base gold card
   rated 82+ (446 cards, 16 September to 9 November 2026) and role ratings come from public Futbin player pages. A
   price of 0 means no listing and is treated as missing.
2. **Join.** `price_join.py` links a price row to a Kaggle player only if it is the exact base ("Normal") version and
   the rating, six face stats, skill moves and weak foot all agree. A promo can never match a base card. 445 of 446 cards
   link; 428 have both a launch and a settled price.
3. **Locked split.** `holdout.py` splits the cards once (342 train, 86 test, stratified by price band), saves the split
   and refuses to redraw it. Settings are chosen by cross-validation inside the train cards only.
4. **Model.** Each card's log price is predicted relative to a monotonic rating ladder (isotonic regression of median
   log price per rating). scikit-learn's `HistGradientBoostingRegressor` learns the rest from stats and role features.
   The settled model fits absolute error, which targets the median price.
5. **Ranges.** 80% ranges come from held-out errors inside the train cards, per predicted-price band (split conformal).
   A nested cross-validation inside train checks that they hold about 80% of unseen cards. Nothing is predicted below
   650 coins, the market floor.
6. **Value list.** Every card is compared with a price from a model that never saw it (5-fold inside train for train
   cards, the frozen model for test cards). A card is called under- or overvalued only when its real price falls
   outside its 80% range.
7. **Earlier stage.** Before the final dataset, the project used 14 days of hourly prices for 258 cards. `train.py`,
   `price_dataset.py` and `direction.py` come from that stage. The up/down model had an edge only one day ahead (AUC
   0.75, 66% accuracy against 54% for the majority class), none at 3 or 7 days.

## Configuration

There are no environment variables or config files. Behaviour is set by command-line arguments.

**`src/portable.py <command> [name] [options]`**

| Command | What it does |
|---|---|
| `select-launch` | Choose launch-model settings by cross-validation on the train cards |
| `train` | Fit on the 342 train cards and save `data/models/price_v4.joblib` |
| `test` | Score the 86 locked test cards (each run is logged) |
| `card "Name"` | Predictions, ranges and actual prices for one player |
| `report "Name"` | Prices, rise/drop, value verdict and what moves the price |
| `value` | Under/overvalued list, each card scored by a model that never saw it |
| `export` | Write every card to `data/models/cards_v4.csv` |
| `predict` | Predict every card in a Kaggle players file |

| Option | Default | Used by |
|---|---|---|
| `--players PATH` | `data/kaggle/players.csv` | `predict` |
| `--out PATH` | `data/models/predictions.csv` (`predict`), `data/models/value_v4.csv` (`value`) | `predict`, `value` |
| `--min-rating N` | `82` | `predict` |
| `--top N` | `15` | `value` |

**`src/card_entry.py train | test | predict`**

`predict` needs `--rating`, `--pac`, `--sho`, `--pas`, `--dri`, `--def`, `--phy`, `--sm` and `--wf`. It also takes
`--pos` (default `ST`; one of GK, CB, LB, RB, CDM, CM, CAM, LM, RM, LW, RW, ST) and `--female` for a women's card.
The optional inputs are `--acc`, `--agi` and `--fbr`.

**`src/holdout.py split | select | test`** creates the locked train/test split once (it refuses to redraw it), selects
settled-price settings on the train cards only, and runs a logged test.

## Project structure

```text
.
├── src/
│   ├── kaggle_players.py      # load the Kaggle ratings
│   ├── kaggle_features.py     # about 100 price-free features
│   ├── price_join.py          # link price rows to base cards only
│   ├── final_dataset.py       # 446-card price dataset, launch and settled targets
│   ├── holdout.py             # locked split, train-only selection, logged tests
│   ├── portable.py            # final model: train, test, report, value, export, predict
│   ├── card_entry.py          # card-face model
│   ├── card_entry.js          # same predictor in JavaScript
│   ├── train.py, price_dataset.py, direction.py, price_query.py, futbin_features.py
│   │                          # earlier stage: 258-card hourly history
│   ├── similar.py             # look-alike players
│   ├── snapshot_diff.py       # rating changes between two Kaggle snapshots
│   └── check_*.py             # self-checks
├── scripts/check_secrets.py   # pre-commit scan for secrets and data files
├── .githooks/pre-commit
├── requirements.txt
└── LICENSE
```

`data/` is gitignored. It holds the Kaggle file, the price pull, the locked split and the trained models.

## What I learned

- **Lock the test set first.** Early on I tuned settings with cross-validation over all cards. A setting that looked
  2 points better turned out to be noise once scored on cards locked away beforehand. With one small dataset, every
  look at the test set has to be counted.
- **Stats price most of the market well.** The settled price is predictable from stats to about 4% for cards under 3K
  and about 9% for cards between 3K and 20K.
  Above 20K, price depends on how a card plays in game and on how few cards share its profile. With about 30 such cards,
  no setting fixed that; the honest answer is a wide range and a low-confidence flag.
- **One derived number beats many raw ones.** Futbin's best-role rating and rank did more than any hand-built pace,
  burst or playstyle feature, because it already folds pace, finishing and dribbling into "how elite is this card at
  its best role".
- **Tempting inputs can leak.** Futbin popularity cut the error sharply, but it is partly caused by price, so it never
  became a model input.
- **Match the loss to the metric.** Fitting absolute error, the same median the results report, was the only change
  that beat the tuned model on held-out cards.
- **More of the same data would not help.** The learning curve was flat from about 170 training cards. Better
  accuracy on expensive cards needs different information, not more cards like these.
- **Launch is noise around a predictable destination.** Launch prices are hard to predict (about 25% error), but how far
  a card falls or rises afterwards is mostly how far its launch price sat from its stats-implied settled price.

## Contributing

- Work on a branch and open a pull request against `main`.
- Enable the pre-commit hook: `git config core.hooksPath .githooks`. It runs `scripts/check_secrets.py`, which blocks
  secrets and files under `data/`.
- Run the self-checks before a pull request. These need no data:

  ```bash
  .venv/bin/python src/check_price_dataset.py     # changing future prices must not change any feature
  .venv/bin/python src/check_futbin_features.py   # role-feature parsing and join
  ```

  These need the data files: `check_price_join.py`, `check_final_dataset.py`, `check_portable.py` and
  `check_card_entry.py`.
- Never tune settings on the test cards. Select them by cross-validation inside the train cards.

## License

Code is under the [MIT licence](LICENSE). Player data belongs to its sources (EA Sports via the Kaggle dataset, prices
via Futbin) and is not part of this repository or its licence. This is a personal, non-commercial project and is not
affiliated with EA Sports or Futbin.
