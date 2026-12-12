# DS 669 Final Project, Group 19: UCB-RS on real Avazu shoppers

Paper: Nguyen-Thanh et al., "Recommendation System-based Upper Confidence Bound for Online
Advertising", REVEAL Workshop, ACM RecSys 2019. https://arxiv.org/abs/1909.04190

The authors published no code. All agents are written from the paper's equations.
The layout follows the course labs: options live in `get_args.py`, you pick the experiment
with `-method`, and the code is split into `codebase_*.py` files.

## Files

| File | What it does |
|---|---|
| `get_args.py` | Every option and its default. Change a default here or pass it on the command line. |
| `codebase_main.py` | Runs the experiment you choose with `-method`. |
| `codebase_data.py` | Reads Avazu and builds the 7 popularity levels, the test shoppers, and the reference set. |
| `codebase_agents.py` | e-Greedy, UCB1, EXP3, EXP3S, UCB-RS I/II/III, plus the new agents: Recency UCB-RS, UCB-RS + EXP3S, and K-means UCB-RS. |
| `codebase_replay.py` | Replay scoring, 95% bootstrap CIs, reach, and scored steps per shopper. |
| `util.py` | Plots and tables. |
| `.vscode/launch.json` | One-click runs for every experiment from VS Code's Run and Debug panel. |
| `requirements.txt` | Python packages: NumPy, pandas, matplotlib. |
| `results/` | CSVs and plots from our final runs (listed below). |
| `screenshots/` | Proof the code runs: the `test-data` run in VS Code, and the worked-example output. |

`train.gz` is not included (1.1 GB). Download it as described in Setup.

## Setup (once)

1. Open Terminal and run:
   ```
   conda activate ds669
   pip install -r requirements.txt
   ```
   This is the same `ds669` environment as Lab 3. Any Python 3.10 or newer works.
2. Download `train.gz` from https://www.kaggle.com/c/avazu-ctr-prediction/data (free Kaggle account;
   accept the competition rules). Copy it into this folder. Don't unzip it.
3. In VS Code, go to File > Open Folder and pick this folder.
4. Press Cmd+Shift+P, choose "Python: Select Interpreter", and pick `ds669`.

## System used

- MacBook Pro, 13-inch, M1, 2020: Apple M1 chip, 16 GB memory, macOS Tahoe 26.6.2.
- CPU only; no GPU is needed.
- Anaconda environment `ds669` with Python 3.11, run from VS Code.
- The loader reads only 5 of Avazu's 24 columns, so memory needs are modest.

## Settings used for the final runs

These are the defaults in `get_args.py`, so the commands in "Run order" reproduce our results:

- Data: the first 3,000,000 rows of `train.gz` (`-nrows`). This covers less than one day of Avazu.
- K = 50 ads, 7 popularity levels, 150 test shoppers per level, 2,000 reference shoppers.
- Test shoppers need at least 60 impressions (`-min_test_events`). We raised this from 1M rows and
  20 impressions, which gave only about 0.45 scored steps per shopper. The new settings give about 1.5.
- 40% of each timeline is treated as organic views; 5 seeds for every run except `test-data`.
- UCB-RS: alpha = 0.05, theta = 1.0, N = 15, lambda = 0.5, T = 1,000.
- Baselines: epsilon = 0.1, UCB1 alpha = 0.5, EXP3/EXP3S gamma = 0.1, EXP3S delta = 0.01.
- New agents: tau = 24 hours (recency), beta = 5 (hybrid), 20 K-means centres.

## Differences from the Part 3 runs

Part 3 of the final slides (replicated experiments and one-setting sweeps) was run with Dave's own
code. The runs in this folder use Bhumi's code and differ in these ways, so absolute numbers do not match exactly.
Compare rankings and trends, not exact values.

| Setting | Dave's runs (Part 3) | Bhumi's runs (this folder) |
|---|---|---|
| Rows read from `train.gz` | 1,000,000 | 3,000,000 |
| Default theta (weight on browsing) | 0.5 (slide 23) | 1.0 |
| Popularity levels: spread of ad shares (std) | 1.27% at level 1, 4.93% at level 7 | 0.01% at level 1, 4.61% at level 7 |
| Minimum impressions per test shopper | To confirm (assumed to be 20) | 60 |
| "Tuned" settings on slide 23 (alpha 0.10, theta 0.25, N 25) | To confirm (assumed to come from Dave's sweep charts) | Not among the values in our sweeps; tested as given in `-method combined` |

Our levels are built differently. Level 1 thins every ad to an equal share (near-uniform),
and level 7 thins them to a power law with exponent 1.2 (see "How Avazu stands in for RecoGym").

## Run order

You can use the Run and Debug panel (pick a run and click the green Run button) or the terminal.
`-seeds 5` repeats each run with 5 different draws of test shoppers and agent randomness, and pools the results.

| # | Command | Answers |
|---|---|---|
| 1 | `python codebase_main.py -method test-data` | Are there enough shoppers at each level? Prints each level's ad-share std, shopper counts, and expected scored steps per shopper. |
| 2 | `python codebase_main.py -method example` | Worked numbers for one shopper: UCB1 vs UCB-RS III scores. |
| 3 | `python codebase_main.py -method skew -seeds 5` | Replication: every agent at all 7 levels, the CDF at level 7, and scored steps per shopper. |
| 4a-e | `python codebase_main.py -method sweep -sweep_param lam -seeds 5` (repeat with `top_n`, `alpha`, `theta`, `num_products`) | One parameter at a time, like the paper's Figs. 4-6. |
| 5 | `python codebase_main.py -method grid -seeds 5` | lambda and N changed together. |
| 6 | `python codebase_main.py -method split -seeds 5` | Organic share of 20 / 40 / 60%. |
| 7 | `python codebase_main.py -method hybrid -seeds 5` | New agents at levels 5-7: recency-weighted look-alikes, UCB-RS + EXP3S, and K-means speed-up. |
| 8 | `python codebase_main.py -method combined -seeds 5` | Slide 23 of the final slides: do the tuned settings still help when changed together? Default (alpha 0.05, theta 0.5, N 15, lambda 0.5) vs tuned (alpha 0.10, theta 0.25, N 25, lambda 0.5), UCB-RS I/II/III, all 7 levels. Change the values with `-combo_default` and `-combo_tuned` (order: alpha theta N lambda). |

Measured run times on our machine: `test-data` 0.2 min, `split` 0.5 min, `hybrid` 0.8 min, `combined` about 3 min.

Every run prints its tables and its total run time.
It also saves CSVs and plots to `results/`. File names carry the settings, e.g. `skew-K50-users150-seeds5.png`.

To change a setting, either add it to the command (`-lam 0.7 -top_n 25`) or edit its default in
`get_args.py`. To run only some levels: `-levels 5 6 7`.

If `test-data` prints a warning about too few test shoppers, raise `-nrows` or lower `-min_test_events`.

## What is in `results/`

| Run | Files |
|---|---|
| 1 `test-data` | `test_data-K50-users150-seeds1.csv`: shoppers and expected scored steps per level |
| 2 `example` | `example-level7.csv`: UCB-RS III's scores for one shopper, term by term |
| 3 `skew` | `skew-*.csv` / `.png` (CTR and reach by level), `cdf-level7-*.png`, `scored_steps-level7-*.png` |
| 4a-e `sweep` | `sweep_lam`, `sweep_top_n`, `sweep_alpha`, `sweep_theta`, `sweep_num_products`: a CSV and a plot each |
| 5 `grid` | `grid_II-*.csv`, `grid_III-*.csv` and heat maps of mean CTR and reach |
| 6 `split` | `split-*.csv` and bar charts of mean CTR and reach |
| 7 `hybrid` | `hybrid-*.csv` and bar charts of mean CTR, reach and run time |
| 8 `combined` | `combined-*.csv` and `combined-*.png` (default vs tuned, 95% CI, one panel per variant) |

Every file name ends with `K50-users150-seeds5` (ads, test shoppers per level, seeds).

## How Avazu stands in for RecoGym

- **Ad (arm):** one of the K = 50 most frequent values of `C14`, the ad-creative id.
- **Shopper:** `device_ip` + `device_model`.
- **Organic views:** the first 40% of each shopper's impressions, counted per ad. Avazu has no browsing log, so earlier ad exposure is the closest stand-in.
- **Bandit steps:** the remaining 60%, replayed in time order. A step is scored only when the agent picks the ad Avazu showed (Li et al., 2011).
- **Popularity levels:** the paper varies product popularity (sigma_mu). Here, level 1 thins each ad's impressions to equal shares, and level 7 thins them to a power law (exponent `-max_skew`, default 1.2).
- **Reference set:** up to 2,000 shoppers outside the test set with more than 8 impressions or at least one click. Their click rate comes from their whole timeline, and their views from their first 40%.

## Metrics

- **mean_ctr_%** is the mean CTR per shopper, on scored steps, over shoppers who were scored at least once. **ci_low_% / ci_high_%** are its 95% bootstrap CI (1,000 resamples). We use it for every result.
- **reach_%** is the share of all test shoppers who clicked at least once.
- **zero_click_%** is the share of scored shoppers with 0% CTR. It is where each CDF curve starts.
- **scored_mean / scored_median** are scored steps per shopper. **no_scored_%** is the share of shoppers never scored.

## Things to know when reading the results

- With 50 ads, only about 1 step in 50 is scored, so each shopper gets only 1-2 scored steps on average. Read CTR together with `scored_mean` and the CI.
- Replay gives more scored steps to agents that pick the ads Avazu already showed often. UCB-RS III leans toward ads the shopper has seen, so it is scored more often. That is a property of replay, not proof of a better agent.
- EXP3 and EXP3S learn only on scored steps. With so few, EXP3S's forgetting rarely kicks in, and the two can give the same numbers.
- Recency UCB-RS made no difference in our runs: 3M rows cover less than one day, so with tau = 24 h
  almost every look-alike gets the same weight. Testing it properly needs several days of data,
  which was outside the scope of this class.
- In `combined`, tuned UCB-RS III reaches fewer shoppers (lower theta means it leans less on browsing,
  so it is scored less often). Read its CTR together with `reach_%` and `scored_mean`.
- `-method make-sample` writes `sample.gz`, a small synthetic file in Avazu's format. It is only for checking that the code runs. Its results are not meaningful.
