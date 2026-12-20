# Stockout planner

Which products will run out before a new order can arrive, and how much should we order now?

This tool forecasts weekly demand for 40 seasonal products, works out the chance of running out during the restocking time, and suggests order quantities. You can change demand, supplier delay and the service target and see the plan update straight away.

**All data is made up.** No real company's sales, stock or prices are used.

## See it

Open `output/index.html` in a browser. No installation is needed.

## Run it yourself

```
pip install -r requirements.txt
python -m planner.make_data     # create the sample data, with errors planted on purpose
python -m planner.run           # clean, test, replay 2026, plan orders (about 1 minute)
python -m planner.build_page    # write output/index.html
python -m pytest                # 7 checks
```

## How it works

| Step | File | What it does |
|---|---|---|
| Check | `planner/checks.py` | Finds duplicates, missing weeks, negative sales and entries ten times too high. Logs every change. |
| Forecast | `planner/forecast.py` | Compares last year's sales, seasonal smoothing, a random forest and a blend of the last two. |
| Plan | `planner/inventory.py` | Turns the forecast and its past errors into stockout risk, safety stock and an order quantity. |
| Show | `web/` | The interactive page. Its math is tested against the Python version. |

## Results on the sample data

| Forecast, scored on 2026 | Error (WAPE) |
|---|---|
| Same week last year | 33.9% |
| Seasonal smoothing | 24.7% |
| Random forest | 25.3% |
| **Blend (used)** | **24.4%** |

The method was chosen on 2025 data only. Picking a separate method for each product looked appealing, but did worse in a 2025 check (25.0% against 24.5%), so one method is used for all.

| 2026 replayed week by week | Average stock | Demand met | Lost sales |
|---|---|---|---|
| Last year's sales plus 2 weeks of cover | $6.1M | 96.8% | $4.8M |
| **This tool, 95% target** | **$6.0M** | **98.6%** | **$2.8M** |

## Limits

- Results show the method works on this sample. They are not savings achieved in a real business.
- Unmet demand is counted as lost. In practice some customers wait or switch.
- Future promotions are assumed to match last year's timing.
- Plant capacity, container loads and supplier minimums are not modeled.
- Data cleaning fills a gap using the weeks on both sides, so 50 repaired values out of 10,320 use later data.

## AI use

The code was written with Claude. The optional "Write the brief" button asks Claude to explain the plan, and works only where the page is hosted on claude.ai. Any brief that contains a number not found in the plan is blocked. The check does not catch a correct number attached to the wrong product, so a person should still read the brief before sending it.
