# Connection Guard: protecting airline passenger connections

When an inbound aircraft is late, its passengers miss their next flight. Connection Guard predicts the arrival delay **the moment the aircraft takes off**, lists the connections at risk, and compares the cost of holding the next flight, rebooking the passengers or doing nothing. The Duty Manager in the airline's operations centre decides.

The project covers the whole path from business problem to tool in use: business case, data platform design, prediction model, and a working prototype with an adoption plan.

> University project (Data Analysis, Universidad Politécnica de Madrid). JetBlue is used as a case study on public data. The project is not affiliated with or endorsed by JetBlue.

**Authors:** [Alessio Pizzini](https://github.com/AlessioPi), [Davide Redaelli](https://github.com/WesleySnaiper)

## Results

Tested on 176,373 JetBlue flights from January to September 2026 that the model had never seen.

| | |
|---|---|
| Broken connections | **4.57% → 1.72%** (target: 2%) |
| Broken connections flagged at take-off | 89% |
| Alerts that are real | 56% (break-even: 15%) |
| Median time left to act | 91 minutes |
| Mean error of the predicted delay | 8.87 min, against 13.43 for the rule "arrives as late as it left" |
| Estimated net value | $137.7M a year, of which $6.9M is added by the model over the simple rule |

![Net value of each model over the simple rule](docs/images/business_value.png)

The chosen model is a **linear regression (ridge)**. A tuned neural network is more accurate (8.45 min) but gives the same business value, so we kept the model that explains every prediction exactly.

### Read with care

- Public data has no bookings, so connections are simulated: every pair of JetBlue flights at the same airport 40 to 300 minutes apart.
- The dollar values assume 10 passengers per broken connection, an upper bound. At 3.9 passengers the net value falls to about $22.9M a year.
- The result assumes that the Duty Manager resolves 70% of the connections correctly flagged. Seats on the next flight are not checked.

The [executive memo](docs/executive_memo.pdf) discusses these limits in full.

## Where to start

| Document | Written for | Content |
|---|---|---|
| [Executive memo](docs/executive_memo.pdf) | Everyone | The full project in one document |
| [Final presentation](docs/final_presentation.pdf) | Everyone | The project in slides |
| [Business case](docs/wp1_business_case.pdf) | Board | Problem, decision owner, KPI, expected value |
| [Data platform](docs/wp2_data_platform.pdf) | CTO | Sources, architecture, ETL, data model, quality tests |
| [Delay model](docs/wp3_delay_model.pdf) | Duty Manager | Features, candidate models, validation, explanations |

The three work-package decks show the project as it was at each stage. Where their numbers or design choices differ from the memo, **the memo is the final version**.

## Prototype

Replays three real days of 2026 as the Duty Manager would see them. Passengers are synthetic.

```bash
cd prototype
python -m http.server 8000
```

Then open <http://localhost:8000>.

## Repository

```
docs/         memo, final presentation and work-package decks
notebooks/    analysis, in the order below
src/          code shared by the wp3 notebooks (metrics, results table, encodings)
models/       the chosen linear model, trained on 2024
prototype/    Connection Guard screen and its replay data
```

| Notebook | What it does |
|---|---|
| `wp1_exploratory_analysis` | Airline benchmark, delay patterns, simulated connections, KPI baseline |
| `wp3_00_extract_flights` | JetBlue flights from the raw BTS files |
| `wp3_00b_airport_table` | Coordinates and time zones of the airports |
| `wp3_00c_weather_features` | Weather forecasts and observations |
| `wp3_00d_build_2026_test_set` | The three steps above for the 2026 test data |
| `wp3_00e_download_2026_flights` | Downloads the 2026 BTS files (run before 00d) |
| `wp3_01_feature_table` | All features, each checked to be known at take-off |
| `wp3_02_baselines` | Simple rules and first models |
| `wp3_03_categorical_encoding` | How to represent airports, routes and aircraft |
| `wp3_04_feature_groups` | Which groups of features reduce the error |
| `wp3_05_lightgbm_tuning`, `wp3_05b_overfitting_check` | Tuned LightGBM and its overfitting check |
| `wp3_06_neural_network_embeddings`, `wp3_06b_neural_network_tuning` | Neural network, airport embeddings, tuning |
| `wp3_07_prediction_intervals` | Range of likely delays for each flight |
| `wp3_08_test_2026_business_value` | 2026 test and business value |
| `wp3_09_explainability_scalability` | What drives each prediction, speed and cost |
| `wp4_01_prototype_data` | Data for the prototype |

Numbers match the code index in the memo. The confidence intervals quoted in the memo come from a day-level bootstrap that is not included here.

## Reproduce

The notebooks were run on Google Colab with files on Google Drive. The raw data is not included because of its size.

1. Install the packages with `pip install -r requirements.txt`, or use Colab.
2. Create a project folder with a `raw_data/` subfolder. Put in it the monthly BTS On-Time Performance files for 2024 and 2025. Notebook `wp3_00e` downloads 2026.
3. Copy `src/` into the project folder as `wp3_code/`, the name the notebooks expect.
4. In the first code cells of each notebook, replace `/content/drive/MyDrive/Data-Analysis-EIT` with your folder.
5. In `wp3_00_extract_flights`, set `RUN_SPLITS = ['train', 'val']`, then run `wp3_00`, `00b` and `00c`. Next run `00e` and `00d` for 2026, then `01` to `09` in order.
6. Run `wp4_01` to rebuild the prototype data. It looks for the model in `wp3_results/models/`.

Training uses 2024, model choice uses 2025, and 2026 is kept for the test. The neural network notebooks need a GPU.

## Data sources

- [US Bureau of Transportation Statistics](https://www.transtats.bts.gov/), Reporting Carrier On-Time Performance
- [Open-Meteo](https://open-meteo.com/), Historical Forecast API (ECMWF IFS)
- [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/), METAR archive
- [OurAirports](https://ourairports.com/data/), airports and runways
- [OpenFlights](https://openflights.org/data), airport time zones
