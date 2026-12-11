# Predicting the Carbon Intensity of the New England Electric Grid
by Max O'Meara

### Video Presentation Link: https://youtu.be/zac2oZhXhFw

## Intro

Electricity doesn't always have a fixed carbon cost. Every hour, the grid is fed by a changing mix of power sources: gas plants, nuclear, hydro, wind, solar, imports, and oil. Carbon intensity is the CO2 emitted per unit of electricity delivered, usually in grams of CO2 per kWh. It changes hour to hour because the ratio of sources changes. These changes are caused mostly by outside factors such as changes in weather and power demand. By making a model that can forecast the Carbon intensity a day ahead, it allows both the grid and consumers to become proactive rather than reactive, driving down carbon emissions and stabilization costs. This makes it both beneficial for the enviroment, consumers and producers.

## Contents:
1. [How to Build and Run](#how-to-build-and-run)
2. [Goals](#goals)
3. [Data Collection](#the-data)
4. [Data Cleaning](#data-cleaning)
5. [Features](#features)
6. [Exploratoration Analysis](#exploratoration-analysis)
7. [Models and Training](#models-and-training)
8. [Results](#results)
9. [Limitations and Failure Cases](#limitations-and-failure-cases)
10. [Future Work](#future-work)

## How to Build and Run

### Quick start
```bash
git clone https://github.com/Max0Meara/CarbonEmissionsPredictions.git
cd CarbonEmissionsPredictions
make # creates .venv, installs dependencies, reproduces every figure and result using data from the repo
make test # runs the tests
```

An API key was needed to aquire the data for this project. But, `make` uses the processed dataset stored at `data/processed/hourly.csv`, so no API key is needed to reproduce the results. All figures and result tables are written to `figures/`.

### All commands
| Command | What it does |
|---|---|
| `make` | Creates a virtual environment, installs pinned dependencies, runs `explore.py`, `classify.py`, `regress.py` |
| `make test` | Runs the pytest tests (also runs on every push via GitHub Actions) |
| `make data` | Re-downloads all raw data and rebuild `hourly.csv` (requires an EIA API key, see below) |
| `make clean` | Deletes generated figures and caches (keeps the data) |
| `make clean-all` | Also deletes the virtual environment and raw downloads |

### Re-downloading the data (optional)
1. Get a free API key at <https://www.eia.gov/opendata/register.php>.
2. Copy `.env.example` to `.env` and paste the key: `EIA_API_KEY=your_key`. (`.env` is gitignored.)
3. Run `make data`.

### Supported environment
- **macOS** (tested on Apple Silicon) and **Linux** (tested by GitHub Actions on Ubuntu)
- **Python 3.13**; exact package versions are pinned in `requirements.txt`
- On macOS, XGBoost may need OpenMP: `brew install libomp`
- Windows is not supported directly (the Makefile uses `.venv/bin/python`). You can use WSL for linux.

### Contributing
1. Fork the repo and create a branch: `git checkout -b my-change`.
2. Make your change and run `make test`; add a test if you change feature or target logic.
3. If you change modeling code, run `make` and check that `figures/` still regenerates.
4. Open a pull request describing what changed and why. The GitHub Actions check must pass.

### Testing
`make test` runs 8 tests in `tests/`:
 
| Test file | What it checks |
|---|---|
| `test_carbon_intensity.py` | The target is computed correctly: a hand-calculated example, a zero-emission mix, and battery charging not counted as generation |
| `test_no_leakage.py` | No feature uses future data: every value after the forecast issue time is changed, and the next day's features must not move. Also checks the cyclic hour encoding |
| `test_processed_data.py` | The committed dataset has a complete, unique hourly index, plausible intensities (0–1,100 g/kWh), under 1% missing values, and an evening demand peak in local time |

### Repository structure
```
├── Makefile                 # install, reproduce, test
├── requirements.txt         # pinned dependencies
├── data/processed/hourly.csv  # cleaned hourly dataset (committed)
├── src/
│   ├── fetch_eia.py         # EIA API download (monthly chunks, retries)
│   ├── fetch_weather.py     # Open-Meteo weather download (8 cities)
│   ├── build_dataset.py     # cleaning, carbon intensity, weighted weather -> hourly.csv
│   ├── explore.py           # heatmap, PCA, k-means day types
│   ├── classify.py          # clean-hour classifiers
│   └── regress.py           # day-ahead intensity regression (main model)
├── tests/                   # pytest suite
├── helper/                  # data cleaning calculations
├── figures/                 # all generated figures and result tables
└── .github/workflows/tests.yml
```
 
---

## Goals

**Primary goal:** At noon each day, predict New England's carbon intensity (gCO₂/kWh) for **each of the 24 hours of the next day**, using only information available at that time, and beat persistence baselines on held-out 2025 data.
 
**Secondary goals:**
- Find recurring "day types" in the data with clustering.
- Classify whether each hour of the next day will be clean (below an emissions threshold), a simpler version of the forecast that maps directly onto "should I charge now?".
 
A day-ahead was choosen instead of hour-ahead or month-ahead becasue hour-ahead is very trivial and the "same as last hour" is very hard to beat and too late to plan around and monthly intensity is mostly seasonal. Day-ahead is when scheduling decisions are actually made.

### The Data:

**Weather Data**

Fetching the weather data involved making API calls to open-meteo from ranges 2023-01-01 to 2025-12-31 and using the latitude and longitude values for Connecticut (Hartford), Northeast MA (Boston), West/Central MA (Worcester), Southeast MA (Brockton), Maine (Portland), New Hampshire (Manchester), Rhode Island (Providence), and Vermont (Burlington) to aquire data temperature_2m, wind_speed_100m , shortwave_radiation and cloud_cover for each every hour. These were all compiles into their own respective csv files.

**EIA Data**

Fetching the EIA Data involved fetching the data in chunks due to their free limit of at most 5000 pages at a time. Matching the weather data, I got hourly data on eia_fuel_type, eia_region, eia_subregion and eia_interchange for each region in the time period from 2023-01-01 to 2025-12-31. Each of these sub data sets had their own information which had to be combined using the process below

| Source | Dataset | Used for |
|---|---|---|
| [U.S. EIA Hourly Electric Grid Monitor](https://www.eia.gov/electricity/gridmonitor/about) (API key needed) | Generation by energy source | Computing the target and fuel-mix features |
| | Demand, **day-ahead demand forecast**, net generation, interchange | ISO-NE's own demand forecast as an input and data quality checks |
| | Demand by subregion (8 load zones) | Weights for combining weather across states |
| | Interchange with neighboring regions | Net imports feature |
| [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | Hourly temperature, wind at 100 m, solar radiation, cloud cover | Weather features |

**Period:** January 2023 – December 2025, hourly (26,304 hours).
 
**How it's collected** (`make data`):
- `fetch_eia.py` calls the EIA API one month at a time with automatic retries. Querying three years at once timed out on the EIA server when I tried. Each month is cached, so a failed run resumes where it stopped.
- `fetch_weather.py` downloads one representative city per ISO-NE load zone: Portland ME, Manchester NH, Burlington VT, Hartford CT, Providence RI, Boston, Brockton and Worcester MA.
- All timestamps are requested in UTC so the two sources join correctly across daylight-saving changes.

---

## Data Cleaning
 
`build_dataset.py` joins everything into one table, `hourly.csv`, with one row per UTC hour. This table is included in the repo.

```
intensity (gCO₂/kWh) = Σ (generation of fuel × emission factor) ÷ total generation
```

- Emission factors (gCO₂/kWh): coal 820, gas 490, oil 740 ([World Nuclear Association](https://world-nuclear.org/information-library/energy-and-the-environment/carbon-dioxide-emissions-from-electricity) lifecycle values). Nuclear, hydro, wind, solar and storage count as zero.
- Negative generation (batteries or pumped storage charging) is clipped to 0, since charging is consumption, not generation.
- **Imports are not included**: the target is the intensity of power *generated in* New England.

### Cleaning steps and the evidence behind them
| Issue | Decision | Reasoning/Evidence |
|---|---|---|
| Timestamps in different formats and timezones | Convert everything to UTC and reindex to a complete hourly range | Demand peaks at 00:00 UTC (7–8 pm local), confirming the UTC alignment |
| Cyclical hour and month encodings | Convert each hour to an angle: angle = 2π × hour / 24. One full day = 2π radians, the full circle, so each hour is 1/24 of the way around. We use the point’s coordinates on that circle as two features: cos(angle) and sin(angle) | Model will see hour 23 and hour 0 and not think they are 23 units apart when they are only 1 since it's a circle. |
| Coal missing in 1,925 hours, oil in 986 | **Fill with 0** (the plant wasn't running) | In those hours, the remaining fuels still add up to EIA's reported net generation (median gap 0%, max 1.2%), so nothing is actually missing (calulated in helper/gap_and_quantity.py) |
| Battery, pumped storage and solar+battery missing in ~16,200 hours | Fill with 0 | These categories only start appearing in late 2024: EIA added them as new fuel codes |
| Fuel totals disagreeing with reported net generation | Set intensity to NaN when the gap exceeds **5%** | 99.98% of hours agree within 1.2%. Only 6 hours exceed 5%: two where every fuel reported zero, one 17% short, and three consecutive hours on May 31–June 1, 2025 that were 7–8% over |
| Remaining unknowns | Left as NaN in `hourly.csv`; each analysis handles them explicitly | 9 NaN intensity hours (0.03%), 5 NaN interchange hours |

### Demand-weighted weather
Weather varies by location, so the 8 cities are combined into one New England value per variable, **weighted each hour by each zone's share of total demand**. On average the weights are Connecticut 23%, NE Massachusetts 21%, W/Central MA 14%, SE MA 12%, New Hampshire 10%, Maine 10%, Rhode Island 7%, Vermont 4%. The weather that matters for demand is the weather where people use electricity.
 
*Caveat:* demand weighting is right for temperature (which drives demand) but imperfect for wind and solar (which drive supply): wind farms are concentrated in Maine, which gets a low weight.
 
---

## Features

Every feature must be **known at noon on the day before the target hour**. Each row is one target hour, so one forecast produces 24 predictions.
 
| Group | Feature | Known at forecast time because… |
|---|---|---|
| Calendar | Hour of day, month (each as sin/cos), weekend flag | Always known. The sin/cos encoding puts 11 pm next to midnight and December next to January |
| Demand | `demand_forecast` | ISO-NE publishes it the day before |
| Weather | Temperature, wind at 100 m, solar radiation, cloud cover | Observed values stand in for a day-ahead weather forecast (a [limitation](#limitations-and-failure-cases)) |
| Intensity lags | Same hour 48 h earlier, same hour 168 h earlier, 24-h mean ending 48 h earlier | ≥ 48 hours old |
| At issue time | Latest intensity at 11 am the day before, and its 24-h mean | The freshest data available when the forecast is made |
| Fuel mix at issue time (regression only) | 24-h average shares of nuclear, gas, oil, hydro, wind; net imports | Captures slow-moving conditions like a nuclear refueling outage or an ongoing cold snap |
 
**I choose 48 hours because at 24 hours all the forecast data wouldnt be complete.** For example at noon Tuesday, a forecast for Wednesday at 6 pm can't use Tuesday at 6 pm as it hasn't happened yet. The worst case (Wednesday 11 pm) needs a lag of at least 36 hours. So 48 is the smallest safe lag that lines up the same hour of day.
 
**What's deliberately excluded:** same-hour generation, demand and net interchange. Carbon intensity is computed from same-hour generation, so including it would let the model calculate the answer instead of predicting it. `tests/test_no_leakage.py` enforces this too.

I also did not initially start training with the "at issue time" features until after some initial testing. I go more into depth on this in the model results section.
 
The classifiers use the first five groups (14 features); the regressor also uses the fuel-mix group (21 features).
 
---

## Exploratoration Analysis

`explore.py` clusters the 1,090 complete days (each a 24-hour intensity curve) and visualizes them.

### Heat Map

![Heat Map](figures/k=6_figures/heatmap.png)

This heat map shows every hour of the three years. Date on the x-axis, hour of day (UTC) on the y-axis, color = intensity. I specifically choose a heat map because it shows two time scales, daily and seasonal, in one image, which a line plot can't do for 26,000 points.

- Here we can see that the stripes are vertical so whole days are clean or dirty together, so day-to-day variation matters the most.

- Bright yellow spikes around Feb 2023, Jan 2025 and Dec 2025 reach about 500 g/kWh. This was unexpected but I later did more research to find that: 

    - Carbon intensity measures emissions per kWh instead of total emissions. This means the day being clean or dirty comes down to what share of each hour’s power comes from fossil fuels. This is most likely caused by 4 things happening:

    1. Summer demand gets filled with gas. New England uses the most electricity in summer, because of air conditioning. Nuclear (about 3.3 GW) and in-region hydro produce roughly the same amount regardless of demand, so when demand rises, gas plants cover almost all of the extra. Nuclear’s share shrinks, gas’s share grows, and intensity rises. These gas plants are also often ran with Carosine in high demand to help get the plants running faster but cause more Carbon intensity.

    2. Winter heating mostly isn’t electric. Most New England homes heat with oil or gas furnaces, so electricity demand in winter rises less than in summer. ISONE is still a summer-peaking grid, which is why winter isn’t as dirty as you might expect.

    3. Spring has more zero carbon supply. Snowmelt raises hydro output from roughly March through May, and wind is usually stronger in winter and spring than in summer. Combined with the low demand of the shoulder seasons, that makes spring the cleanest stretch.

    4. Winter has a few outliers. On extremely cold days, natural gas pipelines prioritize home heating, gas plants run short of fuel, and oil plants come on. 

- Spring is darker (cleaner) and summer and fall are greener (dirtier)


### K-Means Choosing K

![Elbow](figures/k=6_figures/elbow.png)

This graph shows inertia (within-cluster squared error) and silhouette score (how well clusters separate) for k = 2 to 10. This was computed on the full 24-dimensional data.

For the rest of the figures I will be choosing k = 6 given its near the pleateu of the graph.


### PCA Kmeans 

![clusters](figures/k=6_figures/clusters_pca.png)

This graph shows each day plotted by its PC1 score (overall level, 87%) and PC2 score (daytime vs. night contrast, 7%), colored by cluster, with the projected cluster centers marked. I did this by running PCA on the data and then running Kmeans with k = 6. Each dot is one day kept as 24 separate numbers, one carbon intensity value per hour (intensity (gCO₂/kWh) = Σ (generation of each fuel × that fuel’s emission factor) ÷ total generation). PCA then collapses the 24 numbers into 2 coordinates in 2D.

- We can see that types 2, 0, 3, 4, and 1 are adjacent vertical bands along PC1 with no gaps between them, so k = 6 slices a continuum more finely rather than finding separate groups.

- Type 5’s points are spread across PC1 ≈ 620–1120, and its center falls in empty space between them. It’s a catch-all for extreme days, not a tight group.

In an attempt to boost the amount of variance showed in the graph, I added a third access for PC3. 

![3D PCA](figures/k=6_figures/HTML/3d_plot.png)

- From the graph we can see that PC3 only adds 2% of variance. So PC1–PC3 explain about 96%.

- The graph also allows you hover over any point to see the exact date, hour, and intensity. Which makes identifying the type 5 spike days and the odd-shaped outlier days easy.

This 3D graph can be accessed using the HTML code in the HTML folder after running 'make'.


### Day Types by Month

![clusters](figures/k=6_figures/day_types_month.png)

This graph shows how many days of each cluster fall in each calendar month, pooled across 2023–2025. Each bar totals about 90 days.

- We can see that the clean types (0 and 2) dominate January–May. Type 2, the cleanest, is concentrated in February–May.

- July has no clean days at all, only types 1, 3, and 4.

- The extreme type (5) appears only in December–February, which fits the winter outlier hypothesis.

- October has an unexpectedly large number of type 1 days (second-dirtiest) without any AC demand to explain it. A possible cause is fall nuclear refueling outages.


### Daily carbon-intensity profiles

![clusters](figures/k=6_figures/day_types.png)

This graph plots the average 24-hour curve for each cluster, with the number of days in each.

- We can see that the five clusters are roughly parallel bands of overall level, from about 170 to 335 g/kWh.

- Type 2 is the exception: it has the deepest midday dip (about noon–2 pm local), so it’s the first cluster that differs in shape, likely because of spring solar.

- Type 5 (6 days, about 415–450 g/kWh) isolates the spike days, so they no longer inflate the averages of the normal clusters.


### PCA loadings

![clusters](figures/k=6_figures/pca_components.png)

This graph shows the weight (loading) each principal component puts on each hour. A day's PC score is a weighted sum of its centered hourly values, using these loadings as the weights.

- We can see that PC1 (87%) is flat at about 0.2 for every hour so it measures the overall daily level.

- PC2 (7%) is negative at night and positive during the day so it measures how a day's daytime-vs-night contrast differs from the average day's.

## Models and Training

### Evaluation setup (all models)
- **Time-based split:** train on 2023–2024, test once on 2025. No shuffling, since that would leak future information.
- **Validation:** when a choice had to be tuned (decision threshold, number of XGBoost trees, MLP architecture), the model was trained on 2023 and the choice made on 2024, then the final model was retrained on 2023–2024.
- **Baselines:** persistence rules that copy a known past value. Any useful model must beat these.

### Task A: clean-hour classification (`classify.py`)
- **Label:** an hour is "clean" if its intensity is below **225 g/kWh**, the 25th percentile of the training years (computed on training data only). Clean share: 25% of training hours, 22% of test hours.
- I specifically choose the bottom 25% of the training hours because it represents a good clearly cleaner than typical hour, with plenty of examples in the training data. Instead if I had choosen 10%, then there would not be as many days to classify as clean. The 225 g/kWh is also low enough were grid companies could schedule flexible electricity use for cleaner hours which would cut emissions and lower operating costs.
- **Metric:** with only ~22% positive hours, accuracy is misleading (always predicting "dirty" scores 77.6%). I compare models by **average precision (AP)**, the area under the precision-recall curve. It doesn't depend on any decision threshold, it focuses on the clean class, and random guessing scores about 0.22.
- **Models:** decision tree (depth 6, balanced class weights), Gaussian Naive Bayes, linear SVM (scaled features), XGBoost (early stopping on 2024 picked 108 trees), and a small MLP.
- **Threshold tuning:** for the tree and Naive Bayes I also chose a cutoff on 2024 to reach 60% precision, the operating point most useful for EV charging (a few trustworthy clean hours matter more than finding all of them).
 
### Task B: carbon-intensity regression, the main model (`regress.py`)
- **Target:** hourly carbon intensity in g/kWh. **Metrics:** MAE (average error in g/kWh) and RMSE (penalizes large misses).
- **Ridge regression** as the linear reference.
- **MLP regressor:** 48 configurations (architectures from `(32,)` to `(128, 64, 32)`, 4 L2 penalties, 2 learning rates) × 5 random seeds = 240 training runs. Each run trains on 2023 one epoch at a time and **stops early when 2024 validation MAE stops improving**.
- **Final model:** the best configuration (`(128, 64)`, α = 0.1, learning rate 1e-3, 2 epochs, validation MAE 16.7 ± 0.4) retrained on 2023–2024 with each of the 5 seeds; their predictions are averaged.
 
---

## Results


### Clean-hour classification (2025)
![model comparison](figures/models/comparison/model_comparison.png)
 
| Model | AP | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline: same hour 2 days earlier | — | 0.463 | 0.473 | 0.468 |
| Baseline: same hour 1 week earlier | — | 0.425 | 0.432 | 0.429 |
| Decision tree | 0.596 | 0.456 | 0.853 | 0.594 |
| Decision tree (cutoff tuned on 2024) | — | 0.561 | 0.634 | 0.595 |
| Naive Bayes | 0.643 | 0.505 | 0.786 | 0.615 |
| Naive Bayes (cutoff tuned on 2024) | — | 0.471 | 0.819 | 0.598 |
| **Linear SVM** | **0.769** | 0.539 | 0.884 | 0.669 |
| **XGBoost** | **0.768** | 0.533 | 0.867 | 0.660 |
| MLP `(16,)` | 0.756 | 0.646 | 0.697 | 0.671 |
 
Precision, recall and F1 are for the clean class at the default cutoff unless noted.

**What I learned from each model:**

- **Every model beats both persistence baselines** at every point on the precision-recall curve, not just at one cutoff.
- **Decision tree:** a clear improvement over persistence, but it only outputs a few distinct probabilities (one per leaf), so the precision-recall curve is a staircase and the cutoff can only be set coarsely.
- **Naive Bayes:** ranks hours better than the tree despite violating its independence assumption (the lag features are strongly correlated). Double-counting evidence makes its probabilities overconfident but leaves the *ordering* of hours mostly intact, and AP measures ordering. However, its cutoff chosen on 2024 did *not* transfer to 2025 (precision fell from 0.60 to 0.47), because its scores shifted between years. Lesson: compare models with threshold-free metrics.
- **Linear SVM ≈ XGBoost ≈ MLP (AP ≈ 0.76–0.77):** a straight-line decision boundary does as well as hundreds of boosted trees or a neural network, so the signal is **mostly additive**.
- **Fresher inputs mattered more than the choice of model.** I initially did not have the "latest value at issue time" features during initial training. Adding them  raised AP by +0.04 to +0.06 for the best models, while switching from SVM to XGBoost changed AP by about zero. Showing that adding more data was more meaningful than model architecture for this task.


### Carbon-intensity regression (2025): main result
| Model | MAE (g/kWh) | RMSE | Bias |
|---|---|---|---|
| Baseline: same hour 2 days earlier | 31.5 | 44.2 | −0.6 |
| Baseline: latest value at issue | 35.1 | 45.1 | −12.6 |
| Ridge regression | 22.1 | 29.6 | +12.7 |
| **MLP (5-seed ensemble)** | **18.7** | **26.5** | +5.8 |


- The MLP cuts error by **41% vs. persistence** and **15% vs. ridge**. Unlike classification, the neural network clearly beats the linear model here. A likely reason: the classifier only has to decide which side of 225 g/kWh an hour falls on, a narrow low-intensity range, while the regressor must get the size right across the whole range, including nonlinear oil-driven spikes.
- Both models **overpredict on average** (positive bias), suggesting 2025 was slightly cleaner than the features implied.
- The "latest value at issue" baseline underpredicts (−12.6) because it copies the 11 am value, a relatively clean solar hour, to all 24 hours.
- The 5 seeds individually score between 18.6 and 20.1 MAE. Doubling to 10 seeds gave the same result, so the remaining error comes from missing information, not training randomness.
 
![full year](figures/models/regression/regression_full_year.png)
![error by month](figures/models/regression/regression_error_month.png)
 
The MLP is the most accurate model in 10 of 12 months. The exceptions are January and February, where ridge wins, and winter is the hardest season for every model. An interactive hourly version of the full year (zoom and hover) is in `figures/models/regression/regression_full_year.html`
 
---
 
## Limitations and Failure Cases
 
### The main failure: cold snaps
![dirtiest week](figures/models/regression/regression_week.png)
 
The bottom panel shows the dirtiest week of 2025 (January 20–23 cold snap):
1. **The models miss the onset.** On January 20, intensity jumped to ~480 g/kWh while both models predicted ~250. That forecast was made at noon on January 19, before the spike began, and nothing in the features signaled it.
2. **They catch up one day late**, with a visible step at midnight on January 21, when the issue-time features first reflect the spike (each issue-time feature is one value for all 24 target hours).
3. **They still undershoot**, peaking around 380 (MLP) and 340 (ridge) against an actual 450–500.
 
On the 8 dirtiest test days, MAE is 75.4 for the MLP and 70.6 for ridge, versus 17.4 and 21.0 on all other days. The MLP is better on normal days but **worse than ridge on extremes**: a linear model extrapolates its trend, while the MLP flattens out at the edges of what it saw in training.
 
![scatter](figures/models/regression/regression_scatter.png)
 
The scatter plot shows the same thing across all hours: **regression toward the mean**. Clean hours are overpredicted, dirty hours underpredicted, and hours above 400 g/kWh are predicted at only 250–420.
 
### Other limitations
- **Observed weather stands in for weather forecasts.** A deployed model would only have forecasts, so real-world error would be somewhat higher. The models missed the cold snap even with perfect knowledge of the temperature, which suggests the cause (natural gas supply constraints) isn't captured by weather alone.
- **Imports aren't counted** in carbon intensity. New England is a net importer (`net_interchange` is mostly negative), and whether that power is Québec hydro or New York gas changes the true intensity of what consumers use.
- **Lifecycle emission factors** are used for fossil fuels while all other sources count as zero, which mixes two accounting conventions. Using direct (combustion-only) factors throughout, or lifecycle factors for every fuel, would be more consistent.
- **One test year.** Model rankings can shift between years: Naive Bayes scored AP 0.79 on 2024 validation but 0.64 on 2025.
- **The MLP regressor stops after 2 epochs**: validation error is lowest after two passes over 2023, and longer training overfits patterns specific to that year. This also means the L2 penalty had no measurable effect.
- **The classifier and regressor use different feature sets** (14 vs. 21 features).
- **Day types aren't discrete.** The k-means clusters partition a continuum, so they should be read as a summary, not as natural categories.
 
---
 
## Future Work
- **Sequence models (RNN/GRU):** learn directly from the raw hourly history instead of hand-built lag features.
- **Real weather forecasts** (e.g. Open-Meteo's Previous Runs API) instead of observed weather, to measure true deployed accuracy.
- **Gas-supply signals** such as natural gas prices or pipeline constraints, which could anticipate cold-snap oil use.
- **Load-shifting evaluation:** each day, schedule a 4-hour charge in the forecast's cleanest window and measure the CO₂ saved against a fixed overnight schedule and against perfect hindsight.
- **Include imports** in the intensity calculation using the neighboring regions' fuel mix.
- **Adjust demand weighting** for wind and solar as wind farms are concentrated in Maine, but get a low weight.