# ENSF 612 Group 9: Scalable movie recommendation on MovieLens 20M

We compare five top-10 recommenders on MovieLens 20M (20,000,263 ratings, 138,493 users) on Spark:
a popularity baseline, exact user-kNN, MinHash-LSH user-kNN, Monte Carlo personalized PageRank (PPR)
and implicit ALS. All five use the same cleaning, splits and evaluation. We measure accuracy
(Precision/Recall/NDCG@10 with bootstrap intervals), approximation quality and scalability (time
against users and cores, shuffle volume and memory).

- Final report: [`report/report.pdf`](report/report.pdf) (source: `report/report.md`)
- Result tables: `reports/results.md`; every run's metrics: `results/<method>/<split>/<run>/metrics.json`

Group members: Vineeth Donthamsetty, Godfred Nanoa, Iruobe Akpatason, Ravan Maharramli.

## 1. Required packages

| Package | Version | Used for |
|---|---|---|
| Python | 3.10 or newer (3.11 on Windows) | everything |
| Java | 17 or 21 | runtime for Spark |
| pyspark | 4.0.1 | Spark SQL, DataFrames, `mapPartitions`, broadcast; MLlib ALS |
| numpy | >= 1.24 | sparse rows, MinHash, random walks, top-k |
| scipy | >= 1.10 | sparse matrices for exact PPR (`tools/ppr_exact.py`) |
| matplotlib | >= 3.7 | figures |
| pytest | >= 7 | tests |

All are in `requirements.txt`. The data (`ml-20m.zip`) is not in the repository; see Section 3.

## 2. What we developed and what comes from libraries

**From existing libraries:**
- Spark (PySpark 4.0.1): the execution engine, DataFrames, Parquet I/O, joins and window functions.
- Spark MLlib `ALS`: the matrix factorisation itself (training). We wrote the tuning, the scoring of
  all users in batches and the top-k selection around it (`src/methods/als.py`).
- NumPy and SciPy: array and sparse-matrix operations.

**Developed by the group** (everything else in `src/` and `tools/`):
- Data checks, cleaning and dense ids (`src/ingest.py`); the `user_time` and `global_time` splits and
  nested pilot samples (`src/split.py`).
- The evaluation: Precision/Recall/NDCG@10, coverage, bootstrap intervals (`src/evaluate.py`) and paired
  bootstrap comparisons (`tools/compare.py`).
- Popularity, exact user-kNN, MinHash-LSH with banding and exact verification, and Monte Carlo PPR with
  the RP3beta penalty (`src/methods/`), with the shared batching, broadcast index and top-k code
  (`src/methods/_shared.py`). None of these use a library implementation.
- Exact PPR by power iteration (`tools/ppr_exact.py`), LSH neighbour recall (`tools/lsh_recall.py`),
  the scalability runs, growth fits and break-even sizes (`tools/scale.py`, `tools/growth.py`), and
  shuffle and memory measurement through the Spark REST API (`tools/sysmetrics.py`).
- Tests (`tests/`) and the scripts that build the tables and figures.

## 3. Setup and data

You need Python 3.10 or newer (exactly 3.11 on Windows), Java 17 or 21, and about 10 GB of free disk space.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q                # 17 tests, a few minutes; checks that Spark runs on your machine
```

**Windows: use Python 3.11.** With Python 3.12 or newer, every PySpark 4.0.x step that runs
Python code crashes on Windows with `Python worker exited unexpectedly (crashed)` (Spark bug
SPARK-53759). Create the venv with 3.11: `py -3.11 -m venv .venv`. Linux, macOS and WSL2 are
not affected.

**Windows: Hadoop files.** Spark on Windows cannot write Parquet without two extra Hadoop files.
- Easiest option: use WSL2 (Ubuntu) and follow the Linux steps above.
- Native Windows option: install JDK 17 and set `JAVA_HOME`. Download `winutils.exe` and
  `hadoop.dll` for Hadoop 3.x (PySpark 4.0.1 ships Hadoop 3.4.1) and put them in `C:\hadoop\bin`.
  Then set `HADOOP_HOME=C:\hadoop` and add `%HADOOP_HOME%\bin` to `PATH`. Without them you get
  `HADOOP_HOME and hadoop.home.dir are unset` or `UnsatisfiedLinkError` on the first write.
- Keep the project outside OneDrive and other synced folders: sync locks the files Spark writes.

**Memory.** The scripts start Spark with an 8 GB heap. On an 8 GB laptop add `--driver-memory 5g`.

**Data.** Download `ml-20m.zip` from <https://grouplens.org/datasets/movielens/20m/> and unzip it so
that `data/raw/ml-20m/ratings.csv` and `data/raw/ml-20m/movies.csv` exist. The GroupLens licence asks
each user to download the data from them, so it is not committed.

## 4. Running the code

Run from the project root, in this order.

**Prepare the data** (about 5 minutes):

```bash
python -m src.ingest      # checks, cleaning, dense ids, reports/data_profile.md and data_quality.json
python -m src.split       # user_time and global_time splits, 10% pilot samples, reports/split_stats.md
```

**One run** of any method on any split and stage:

```bash
python -m src.run --method <popularity|knn|lsh|ppr|als> --split <user_time|global_time|user_time_10pct|global_time_10pct> \
                  --stage <val|test> [--param key=value ...] [--cores N] [--driver-memory 8g]
```

Results go to `results/<method>/<split>/<stage>[__tag]/` (recommendations, per-user metrics, `metrics.json`).

**Final test results** (Table 2 of the report), with the parameters in `tools/chosen.json`:

```bash
python tools/member.py test <method>                 # test stage on user_time and global_time
python tools/rebuild_summary.py && python tools/summarize.py && python tools/verify_results.py
python tools/compare.py results/als/user_time/test results/knn/user_time/test   # paired bootstrap
```

**Approximation quality (RQ2):**

```bash
python tools/lsh_recall.py --split user_time --n-hashes 256 --bands 128 --similarity cosine --n-neighbours 100 --users 2000
python tools/ppr_exact.py                            # Monte Carlo vs exact PPR, 2,000 users, W = 100 to 2,500
```

**Scalability (RQ3)** on the `user_time` validation stage (the test part is never used here):

```bash
python tools/scale.py --driver-memory 14g            # 30 runs: 10/25/50/100% users on 4 cores, 25% on 1/2/4 cores
python tools/growth.py && python tools/plots.py      # growth exponents, break-even, figures
python tools/sysmetrics.py --driver-memory 14g       # shuffle bytes and peak memory per run
python tools/fill_report.py                          # writes the RQ2/RQ3 numbers into report/report.md
```

**Quick check without the real data** (about two minutes):

```bash
python tools/make_synthetic.py --out data/raw/synthetic --dirty
python -m src.ingest --raw data/raw/synthetic
```

The synthetic data overwrites `data/processed`, so run `python -m src.ingest` and `python -m src.split`
again on the real data afterwards.

## 5. Experimental configuration

**Data and splits.** A like is a rating of 4.0 or more. `user_time`: per user, the last 20% of ratings
are test and the 10% before them validation. `global_time`: the latest 20% of all ratings are test and
the 10% before them validation. Tuning used 10% user samples (`*_10pct`); test runs used all users.
Seed 612 everywhere. Details in Section 7.

**Chosen parameters** (`tools/chosen.json`, picked by NDCG@10 on the 10% validation pilot):

| Method | Parameters |
|---|---|
| popularity | most-liked movies in training, none rated by the user |
| exact kNN | cosine similarity, 100 neighbours |
| MinHash-LSH | 256 hash functions, 128 bands, max bucket 2,000, exact cosine on the candidates, 100 neighbours |
| Monte Carlo PPR | alpha 0.3, 2,500 walkers, 20 steps, beta 0.3, min visits 10 |
| ALS (MLlib) | rank 128, alpha 1.0, reg 0.1, 10 iterations, likes as implicit feedback |

**Evaluation.** k = 10; 1,000 bootstrap resamples of users for 95% intervals; paired bootstrap for
differences between methods.

**Machines.** Spark 4.0.1 in local mode, Python 3.11, all cores. Tuning and the popularity and kNN test
runs: Windows, 4 CPUs, 8 GB driver memory. LSH, PPR and ALS test runs and all scalability, shuffle and
memory runs: macOS 27.0.1 on Apple Silicon, 10 CPUs, 24 GB RAM, 14 GB driver memory (8 GB ran out of
memory for LSH). The scalability runs used `--cores 1/2/4` and `--driver-memory 14g` in every run.
Each run's machine and command are saved in its `metrics.json`.

## 6. Results

Final test NDCG@10 (95% intervals, precision, recall and coverage in `reports/results.md`):

| Method | user_time | global_time |
|---|---|---|
| ALS | 0.1474 | 0.2221 |
| exact kNN | 0.1367 | 0.2130 |
| MinHash-LSH | 0.1366 | 0.2125 |
| Monte Carlo PPR | 0.0985 | 0.1589 |
| popularity | 0.0806 | 0.1438 |

Scalability: `reports/growth.md`, `reports/sysmetrics.md`, `report/figures/`. PPR against exact PPR:
`reports/ppr_exact.md`.

## 7. Design decisions

**Cleaning** (`src/ingest.py`). Every rule is counted in `reports/data_quality.json`, even when the
count is 0:
1. Drop rating rows with a missing or unparseable field.
2. Drop ratings outside 0.5–5.0 or not on a half-star step.
3. Drop ratings with a timestamp outside the collection period (9 Jan 1995 – 31 Mar 2015).
4. Drop ratings whose `movieId` is not in `movies.csv`.
5. When the same user–movie pair appears twice, keep the latest rating.

Movies without any rating get no dense id, because no method can recommend them. Users and movies
are never removed for being unusual, for example for having very many ratings.

**Likes.** A rating of 4.0 or more is a like.

**user_time split.** Each user's ratings are sorted by (timestamp, item). The last ceil(20% of n)
ratings are test and the ceil(10% of n) before them are validation. The item id breaks ties,
because many ratings share a timestamp. Every user has at least 20 ratings, so every user keeps at
least 13 for training (21 ratings give 5 to test and 3 to validation).

**global_time split.** Two cut-off timestamps shared by all users. The latest 20% of all ratings
are test and the 10% before them are validation. The dates are in `reports/split_stats.md`.

**Pilot samples.** `user_time_10pct` and `global_time_10pct` keep 10% of users with all their
ratings. `common.user_sample` picks users by a hash of the id, so samples are nested (10% ⊂ 25% ⊂ 50%)
and do not depend on the number of cores.

**Stages.** `--stage val` trains on train and scores on validation; tune here as often as you need.
`--stage test` trains on train + validation and scores on test. Run it once per method, with the
parameters chosen on validation.

**Evaluation** (`src/evaluate.py`):
- A user is evaluated if they have at least one liked item in the target part and at least one
  training rating.
- An evaluated user without a list scores 0. A method cannot gain by skipping hard users.
- Precision@10 = hits/10, Recall@10 = hits/liked target items, NDCG@10 with binary relevance and
  1/log2(rank+1) discounts. All are averaged over evaluated users.
- Coverage = distinct recommended items / items in the training part.
- 95% intervals come from 1,000 bootstrap resamples of users. Per-user values are saved in
  `results/.../per_user`, so methods can later be compared user by user (paired bootstrap).
- The evaluation rejects duplicate items, duplicate ranks and ranks outside 1..k. It warns when a
  method recommends a movie the user already rated.

## 8. Repository layout

```
src/common.py          constants (like threshold, split sizes, k, seed), paths, Spark session, user_sample
src/ingest.py          raw CSV -> data/processed/{ratings,users,movies}
src/split.py           data/processed/ratings -> data/splits/<split>/{train,val,test}
src/evaluate.py        ground truth, Precision/Recall/NDCG@k, coverage, bootstrap intervals
src/run.py             runs any method on a split and stage, then evaluates it
src/methods/           one file per method: popularity, knn, lsh, ppr, als (+ _template.py);
                       _shared.py holds the numpy index, batching and top-k code the last four share
tools/run.ps1          Windows helper: sets JAVA_HOME/HADOOP_HOME and logs a run to logs\<name>.log
tools/make_synthetic.py  fake data in the ml-20m format, for testing
tools/member.py        group workflow: check / pilot / test / push for one member (Section 9)
tools/rebuild_summary.py, verify_results.py, summarize.py, compare.py   tables and checks for the report
tools/growth.py        RQ3: growth exponents, break-even size and 10x prediction from the scale runs
tools/ppr_exact.py     RQ2: Monte Carlo PPR against exact PPR on 2,000 sampled users (validation stage)
tools/sysmetrics.py    RQ2/RQ3: shuffle bytes and peak memory per run (Spark REST API + process memory)
tools/fill_report.py   writes the ppr_exact and sysmetrics results into report/report.md
tasks/                 one step-by-step task file per member
report/                final report (report.md, report.pdf), member sections, figures
tests/                 hand-checked unit tests
reports/               generated tables for the report: data_profile.md, data_quality.json,
                       split_stats.md, rating_distribution.csv, ratings_per_year.csv, ...
results/<method>/<split>/<stage>/   recs, per_user metrics, metrics.json
results/summary.csv    one line per run; not in git, rebuilt by tools/rebuild_summary.py
```

Every Parquet table uses the same columns: `user` and `item` (dense ids starting at 0),
`rating`, `ts` (Unix seconds) and `like` (rating >= 4.0). `data/processed/users` and

## 9. Adding a method and group workflow

Every method is one file in `src/methods/` with `recommend(spark, train, k=10, **params)`, which takes the
training DataFrame and returns `(user, item, rank)` with rank 1..k (template: `src/methods/_template.py`).
A method never recommends an item the user rated in training and never reads the validation or test files.

Each member worked from a task file in `tasks/` and the helper below; branches `member/<method>` were
merged into `main`.

```bash
python tools/member.py check <method>    # machine ready, data and splits identical to the group's
python tools/member.py pilot <method>    # reproduces the group's validation numbers on the 10% pilot
python tools/member.py test  <method>    # final test runs, once per split, chosen parameters only
python tools/member.py push  <method>    # commits the member's own files to branch member/<method>
```
