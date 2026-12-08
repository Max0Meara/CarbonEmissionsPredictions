# Project Proposal 1.5

##### Video Presentation Link: 

## Intro

Electricity doesn't always have a fixed carbon cost. Every hour, the grid is fed by a changing mix of power sources: gas plants, nuclear, hydro, wind, solar, imports, and oil. Carbon intensity is the CO2 emitted per unit of electricity delivered, usually in grams of CO2 per kWh. It changes hour to hour because the ratio of sources changes. These changes are caused by outside factors such as changes in weather, power demand and dispatch order. By making a model that can forecast the Carbon intensity a day ahead, it allows both the grid and consumers to become proactive rather than reactive, driving down carbon emissions and stabilization costs. This makes it both beneficial for the enviroment, consumers and producers.

## Contents:
1. [How to build and run](#how-to-build-and-run)
2. [Goals](#goals)
3. [Data collection](#the-data)
4. [Data cleaning](#data-cleaning)
5. [Features]()
6. [Exploratory analysis]()
7. [Models and training]()
8. [Results]()
9. [Limitations and failure cases]()
10. [Future work]()

## How to Build and Run

### Quick start
```bash
git clone https://github.com/Max0Meara/CarbonEmissionsPredictions.git
cd CarbonEmissionsPredictions
make # creates .venv, installs dependencies, reproduces every figure and result using data from the repo
make test # runs the tests
```

Two API keys were needed to aquire the data for this project. But, `make` uses the processed dataset stored at `data/processed/hourly.csv`, so no API key is needed to reproduce the results. All figures and result tables are written to `figures/`.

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
├── figures/                 # all generated figures and result tables
└── .github/workflows/tests.yml
```
 
---

## Goals

**Primary goal:** At noon each day, predict New England's carbon intensity (gCO₂/kWh) for **each of the 24 hours of the next day**, using only information available at that time, and beat persistence baselines on held-out 2025 data.
 
**Secondary goals:**
- Find recurring "day types" in the data with clustering.
- Classify whether each hour of the next day will be clean (below an emissions threshold), a simpler version of the forecast that maps directly onto "should I charge now?".
 
A day-ahead was choosen instead of hour-ahead or month-ahead becasue hour-ahead is very trivial and the "same as last hour" is very hard to beat and too late to plan around. Monthly intensity is mostly seasonal, and weather forecasts lose their skill after about two weeks. Day-ahead is when scheduling decisions are actually made.

### The Data:

**Weather Data**

Fetching the weather data involved making API calls to open-meteo from ranges 2023-01-01 to 2025-12-31 and using the latitude and longitude values for Connecticut (Hartford), Northeast MA (Boston), West/Central MA (Worcester), Southeast MA (Brockton), Maine (Portland), New Hampshire (Manchester), Rhode Island (Providence), and Vermont (Burlington) to aquire data temperature_2m, wind_speed_100m , shortwave_radiation and cloud_cover for each every hour. These were all compiles into their own respective csv files.

**EIA Data**

Fetching the EIA Data involved fetching the data in chunks due to their free limit of at most 5000 pages at a time. Matching the weather data, I got hourly data on eia_fuel_type, eia_region, eia_subregion and eia_interchange for each region in the time period from 2023-01-01 to 2025-12-31. Each of these sub data sets had their own information which had to be combined using the process below

| Source | Dataset | Used for |
|---|---|---|
| [U.S. EIA Hourly Electric Grid Monitor](https://www.eia.gov/electricity/gridmonitor/about) (API v2) | Generation by energy source | Computing the target; fuel-mix features |
| | Demand, **day-ahead demand forecast**, net generation, interchange | ISO-NE's own demand forecast as an input; data quality checks |
| | Demand by subregion (8 load zones) | Weights for combining weather across states |
| | Interchange with neighboring regions | Net imports feature |
| [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | Hourly temperature, wind at 100 m, solar radiation, cloud cover | Weather features |

**Period:** January 2023 – December 2025, hourly (26,304 hours).
 
**How it's collected** (`make data`):
- `fetch_eia.py` calls the EIA API one month at a time with automatic retries. Querying three years at once timed out because deep pagination on the EIA server gets slower with every page. Each month is cached, so a failed run resumes where it stopped.
- `fetch_weather.py` downloads one representative city per ISO-NE load zone: Portland ME, Manchester NH, Burlington VT, Hartford CT, Providence RI, Boston, Brockton and Worcester MA.
- All timestamps are requested in UTC so the two sources join correctly across daylight-saving changes.

---

## Data cleaning
 
`build_dataset.py` joins everything into one table, `hourly.csv`, with one row per UTC hour. This table is included in the repo.

```
intensity (gCO₂/kWh) = Σ (generation of fuel × emission factor) ÷ total generation
```

- Emission factors (gCO₂/kWh): coal 820, gas 490, oil 740 ([World Nuclear Association](https://world-nuclear.org/information-library/energy-and-the-environment/carbon-dioxide-emissions-from-electricity) lifecycle values). Nuclear, hydro, wind, solar and storage count as zero.
- Negative generation (batteries or pumped storage charging) is clipped to 0, since charging is consumption, not generation.
- **Imports are not included**: the target is the intensity of power *generated in* New England.

### Cleaning steps and the evidence behind them
| Issue | Decision | Evidence |
|---|---|---|
| Timestamps in different formats and timezones | Convert everything to UTC; reindex to a complete hourly range so missing hours become visible | 0 hours missing from EIA. Demand peaks at 00:00 UTC (7–8 pm local), confirming the UTC alignment |
| Coal missing in 1,925 hours, oil in 986 | **Fill with 0** (the plant wasn't running) | In those hours, the remaining fuels still add up to EIA's reported net generation (median gap 0%, max 1.2%), so nothing is actually missing |
| Battery, pumped storage and solar+battery missing in ~16,200 hours | Fill with 0 | These categories only start appearing in late 2024: EIA added them as new fuel codes |
| Fuel totals disagreeing with reported net generation | Set intensity to NaN when the gap exceeds **5%** | 99.98% of hours agree within 1.2%. Only 6 hours exceed 5%: two where every fuel reported zero, one 17% short, and three consecutive hours on May 31–June 1, 2025 that were 7–8% over |
| Remaining unknowns | Left as NaN in `hourly.csv`; each analysis handles them explicitly | 9 NaN intensity hours (0.03%), 5 NaN interchange hours |

### Demand-weighted weather
Weather varies by location, so the 8 cities are combined into one New England value per variable, **weighted each hour by each zone's share of total demand**. On average the weights are Connecticut 23%, NE Massachusetts 21%, W/Central MA 14%, SE MA 12%, New Hampshire 10%, Maine 10%, Rhode Island 7%, Vermont 4%. The weather that matters for demand is the weather where people use electricity.
 
*Caveat:* demand weighting is right for temperature (which drives demand) but imperfect for wind and solar (which drive supply): wind farms are concentrated in Maine, which gets a low weight.
 
---

EARLIER INFO BELOW

### Modeling and Features

##### The main features I plan to use with my models are hour, day of week, holidays, temperature (heating and cooling demand), wind and solar forecasts, the grid operator's own load forecast, and lagged intensity.

##### I plan to use the following model schemas and timeline:

| Task | Use | Timeline |
|-------- | -------- | -------- |
| Data Collection and Proposal | Fit data for models | Week 1|
| Clustering: | Run k-means on 24-hour daily intensity curves to find trends in day "types". | Week 2 |
| SVD: | Factor a day x hour matrix to see which few patterns explain most days. | Week 3-4 (in time for check in) |
| Classification: | Predict whether the next day at noon will be "clean" (below an emissions threshold), comparing trees, Naive Bayes, and SVMs. | Week 5 |
| Neural Network Regression (main model): | Predict carbon intensity directly with linear models. | Week 6-7 |
| Neural Network Evaluation | Finalize model accuracy and output | Week 8-9 (in time for check in) |
| Final Write Up and Visualizations | Complete project | Week 10 |

## October Check In

### Building Dataset



After combining the datasets, we are left with the following columns:

| Name | Value |
|-------- | -------- |
| period_utc | The hour this row covers, in UTC (6-7 pm EDT) |
| gen_NG | Natural gas generation in MWh that hour |
| gen_NUC | Nuclear generation |
| gen_SUN | Solar generation |
| gen_WAT | Hydro inside New England generation |
| gen_OTH | Other: wood, trash-to-energy, etc |
| gen_PS | Pumped storage hydro (negative when pumping) |
| gen_BAT | Battery storage, discharging (negative when charging) |
| gen_WND | Wind generation |
| gen_OIL | Oil generation |
| gen_SNB | Solar with integrated battery storage |
| gen_COL | Coal |
| net_generation | Total generation inside New England (sum the gen variables) |
| demand | How much electricity New England actually used (per sub region but we sum it) |
| demand_forecast | ISO-NEs day-ahead prediction of demand |
| net_interchange | Net flow with neighbors (Negative = importing) |
| carbon_intensity | gCO2 per kWh generated this hour |
| ne_temperature_2m | Demand weighted New England temperature (Celcius) [a temperature metric adjusted so that regions or weather stations with higher energy consumption or higher population get more weight than sparsely populated or low-energy areas] |
| ne_wind_speed_100m | Wind at 100 m height (km/h) |
| ne_shortwave_radiation | Sunlight reaching the ground (W/m2) |
| ne_cloud_cover | Percent of sky covered |

### Figures


#### Heat Map

![Heat Map](figures/k=6_figures/heatmap.png)

This heat map shows every hour of the three years. Date on the x-axis, hour of day (UTC) on the y-axis, color = intensity. I specifically choose a heat map because it shows two time scales, daily and seasonal, in one image, which a line plot can't do for 26,000 points.

- Here we can see that the stripes are vertical so whole days are clean or dirty together, so day-to-day variation matters the most.

- Bright yellow spikes around Feb 2023, Jan 2025 and Dec 2025 reach about 500 g/kWh. This was unexpected but I later did more research to find that: 

    - Carbon intensity measures emissions per kWh instead of total emissions. This means the day being clean or dirty comes down to what share of each hour’s power comes from fossil fuels. This is most likely caused by 4 things happening:

    1. Summer demand gets filled with gas. New England uses the most electricity in summer, because of air conditioning. Nuclear (about 3.3 GW) and in-region hydro produce roughly the same amount regardless of demand, so when demand rises, gas plants cover almost all of the extra. Nuclear’s share shrinks, gas’s share grows, and intensity rises. These gas plants are also often ran with Carosine in high demand to help get the plants running faster but cause more Carbon intensity.

    2. Winter heating mostly isn’t electric. Most New England homes heat with oil or gas furnaces, so electricity demand in winter rises less than in summer. ISONE is still a summer-peaking grid, which is why winter isn’t as dirty as you might expect.

    3. Spring has more zero carbon supply. Snowmelt raises hydro output from roughly March through May, and wind is usually stronger in winter and spring than in summer. Combined with the low demand of the shoulder seasons, that makes spring the cleanest stretch.

    4. Winter has a few outliers. On extremely cold days, natural gas pipelines prioritize home heating, gas plants run short of fuel, and oil plants come on. 

- Spring is darker (cleaner); summer and fall are greener (dirtier)


#### Choosing K

![Elbow](figures/k=6_figures/elbow.png)

This graph shows inertia (within-cluster squared error) and silhouette score (how well clusters separate) for k = 2 to 10. This was computed on the full 24-dimensional data.

For the rest of the figures I will be choosing k = 6 given its near the pleateu of the graph.


#### PCA Kmeans 

![clusters](figures/k=6_figures/clusters_pca.png)

This graph shows each day plotted by its PC1 score (overall level, 87%) and PC2 score (daytime vs. night contrast, 7%), colored by cluster, with the projected cluster centers marked. I did this by running PCA on the data and then running Kmeans with k = 6. Each dot is one day kept as 24 separate numbers, one carbon intensity value per hour (intensity (gCO₂/kWh) = Σ (generation of each fuel × that fuel’s emission factor) ÷ total generation). PCA then collapses the 24 numbers into 2 coordinates in 2D.

- We can see that types 2, 0, 3, 4, and 1 are adjacent vertical bands along PC1 with no gaps between them, so k = 6 slices a continuum more finely rather than finding separate groups.

- Type 5’s points are spread across PC1 ≈ 620–1120, and its center falls in empty space between them. It’s a catch-all for extreme days, not a tight group.


#### Day Types by Month

![clusters](figures/k=6_figures/day_types_month.png)

This graph shows how many days of each cluster fall in each calendar month, pooled across 2023–2025. Each bar totals about 90 days.

- We can see that the clean types (0 and 2) dominate January–May. Type 2, the cleanest, is concentrated in February–May.

- July has no clean days at all, only types 1, 3, and 4.

- The extreme type (5) appears only in December–February, which fits the winter outlier hypothesis.

- October has an unexpectedly large number of type 1 days (second-dirtiest) without any AC demand to explain it. A possible cause is fall nuclear refueling outages.


#### Daily carbon-intensity profiles

![clusters](figures/k=6_figures/day_types.png)

This graph plots the average 24-hour curve for each cluster, with the number of days in each.

- We can see that the five clusters are roughly parallel bands of overall level, from about 170 to 335 g/kWh.

- Type 2 is the exception: it has the deepest midday dip (about noon–2 pm local), so it’s the first cluster that differs in shape, likely because of spring solar.

- Type 5 (6 days, about 415–450 g/kWh) isolates the spike days, so they no longer inflate the averages of the normal clusters.


#### PCA loadings

![clusters](figures/k=6_figures/day_types.png)

This graph shows the weight (loading) each principal component puts on each hour. A day's PC score is a weighted sum of its centered hourly values, using these loadings as the weights.

- We can see that PC1 (87%) is flat at about 0.2 for every hour so it measures the overall daily level.

- PC2 (7%) is negative at night and positive during the day so it measures how a day's daytime-vs-night contrast differs from the average day's.


## November Check In

### 3D PCA

During my October check-in, it was recommended that I plot 3D PCA to show more variance so I made a 3D HTML plot. I can't embedded the file into this MD as Github does not permit it but it's listed in the figures folder in the HTML folder. Below is an image of the HTML file rendered:

![3D PCA](figures/HTML/3d_plot.png)

- From the graph we can see that PC3 only adds 2% of variance. So PC1–PC3 explain about 96%.

- The graph also allows you hover over any point to see the exact date, hour, and intensity. Which makes identifying the type 5 spike days and the odd-shaped outlier days easy.


regressor

justify 25%

Stronger Models

XGBoost

RNN

LSTM