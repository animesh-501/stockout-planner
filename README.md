# Stockout planner

Which products will run out before a new order can arrive, and how much should we order now?

This tool forecasts weekly demand for 40 seasonal products, works out the chance of running out during the restocking time, and suggests order quantities. It also allows for suppliers that are sometimes late, using an on-time rate and typical delay measured from past deliveries. You can change demand, extra supplier delay and the service target and see the plan update straight away.

**All data is made up.** No real company's sales, stock or prices are used.

## See it

Open `output/index.html` in a browser. No installation is needed.

## Run it yourself

```
pip install -r requirements.txt
python -m planner.make_data     # create the sample data, with errors planted on purpose
python -m planner.run           # clean, test, replay 2026, plan orders (about 1 minute)
python -m planner.build_page    # write output/index.html
python -m pytest                # 13 checks (the browser-math check needs Node)
```

## How it works

| Step | File | What it does |
|---|---|---|
| Check | `planner/checks.py` | Finds duplicates, missing weeks, negative sales and entries ten times too high. Logs every change. |
| Forecast | `planner/forecast.py` | Compares last year's sales, seasonal smoothing, a random forest and a blend of the last two, 26 weeks ahead. |
| Suppliers | `data/deliveries.csv` | Past deliveries, promised against actual week. Each supplier type's on-time rate and typical delay (median weeks late, when late) are measured from them. |
| Plan | `planner/inventory.py` | Turns the forecast, its past errors and supplier reliability into stockout risk, safety stock and an order quantity. Open orders may arrive late, and the new order is sized to cover the weeks until it lands whether it arrives on time or late. |
| Show | `web/` | The interactive page. Its math is tested against the Python version. |

## Results on the sample data

| Forecast, scored on 2026 | Error (WAPE) |
|---|---|
| Same week last year | 34.0% |
| Seasonal smoothing | 24.7% |
| Random forest | 25.3% |
| **Blend (used)** | **24.4%** |

The method was chosen on 2025 data only. Picking a separate method for each product looked appealing, but did worse in a 2025 check (25.2% against 25.0%), so one method is used for all.

| 2026 replayed week by week, with late deliveries | Average stock | Demand met | Lost sales |
|---|---|---|---|
| Last year's sales plus 2 weeks of cover | $5.8M | 93.5% | $9.1M |
| **This tool, at the same stock** | **$5.8M** | **95.5%** | **$6.5M** |
| This tool, 95% target | $7.6M | 97.6% | $3.6M |

At the same stock, the tool loses 28% less in sales. Its "same stock" row is read off its replay curve (settings from 60% to 99%), on a straight line between the 85% and 90% settings, at the stock the rule holds. The rule keeps its usual 2 weeks of cover, chosen in advance.

In the replay, each order arrives late at the made-up rates (Domestic plant 90% on time, late ones 1–2 weeks; Import 75% on time, late ones 1–6 weeks). The tool and the rule get the same late deliveries. The tool only knows reliability measured from deliveries before 2026.

## Limits

- Results show the method works on this sample. They are not savings achieved in a real business.
- Unmet demand is counted as lost. In practice some customers wait or switch.
- Future promotions are assumed to match last year's timing.
- Plant capacity, container loads and supplier minimums are not modeled.
- Each order is either on time or late by its supplier type's typical delay, and orders are late independently of each other. Nothing arrives early.
- In the replay, orders already placed before 2026 are assumed to arrive on time.
- Data cleaning fills a gap using the weeks on both sides, so 50 repaired values out of 10,320 use later data.

## AI use

The code was written with Claude. The optional "Write the brief" button asks Claude to explain the plan, and works only where the page is hosted on claude.ai. Any brief that contains a number not found in the plan is blocked. The check does not catch a correct number attached to the wrong product, so a person should still read the brief before sending it.
