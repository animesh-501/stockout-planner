# Spec: supplier reliability

## Goal
Today the planner assumes every order arrives exactly when promised. The only delay is the page's "Supplier delay" slider, which pushes back every order by the same number of weeks. This change gives each supplier type (the `source` column in `data/skus.csv`: Domestic plant, Import) an **on-time rate** and a **typical delay**, both measured from a delivery history. Both the chance of running out and the order quantity take them into account.

All data stays made up.

## Decisions
| Topic | Decision |
|---|---|
| Delay model | Each order arrives on time with probability `p`, otherwise exactly `D` whole weeks late. Nothing arrives early. |
| Source of `p` and `D` | Measured from a made-up delivery history, the same way `cv` is measured from forecast errors. |
| Grouping | By supplier type (`source`), not by SKU. |
| Measuring `D` | Median weeks late among late deliveries, as a whole number, at least 1. |
| Several orders in flight | Each order is late independently of the others. |
| Risk window | Unchanged: weeks 0 to lead−1, the weeks today's order can't help. Open orders inside it may now arrive late. |
| Order quantity | Target set so demand is covered with the service probability across both cases, new order on time or `D` weeks late. |
| "Supplier delay" slider | Kept, as extra delay added on top of reliability for what-if scenarios. |
| 2026 replay | Simulates late deliveries, with the same draws for the tool and the rule. |
| Forecast horizon | `H` raised from 20 to 26 weeks. |

## 1. Data: delivery history (`planner/make_data.py`)
New file `data/deliveries.csv`, one row per past delivery:

| column | meaning |
|---|---|
| `sku` | product |
| `source` | supplier type, copied from `skus.csv` |
| `order_week` | week the order was placed |
| `promised_week` | `order_week` + lead time |
| `arrived_week` | week it arrived, never before `promised_week` |

- About one order every 4 weeks per SKU, from the start of the sales history up to the plan date.
- Generating rates (the "truth"):
  - **Domestic plant:** on time 90%. Late ones are 1–2 weeks late, median 1.
  - **Import:** on time 75%. Late ones are 1–6 weeks late, median 3.
- Fixed random seed, like the rest of `make_data`.
- `open_orders.csv` is unchanged. Its `arrives_in_weeks` is the *promised* arrival.

## 2. Measuring reliability (`planner/inventory.py`)
New function `supplier_reliability(deliveries, before=None)` that returns `{source: dict(on_time=p, late_by=D, deliveries=n)}`.
- `p` = share of deliveries with `arrived_week <= promised_week`.
- `D` = median of `arrived_week − promised_week` over late deliveries, as a whole number, at least 1.
- `before` keeps only deliveries that arrived before that date. This is the no-peeking rule: the replay uses deliveries that arrived before 2026-01-01, and today's plan uses all of them.

## 3. Math (`plan_sku`)
New arguments: `on_time=1.0, late_by=0`. With the defaults (or `late_by=0`), the function must return **exactly** today's results.

Let `L = lead + delay`, where `delay` is the slider.

**Risk (weeks 0 … L−1).** A SKU has `k ≤ 2` open orders, which gives 2^k on-time/late combinations `c`. The probability of each is `π_c` = the product of `p` (on time) or `1−p` (late) over its orders. In combination `c`, open order `j` arrives in week `a_j + delay + D·late_j`, which may fall outside the window. For each week `w`:
- `have_c,w` = on hand + orders that have arrived by `w` in combination `c`
- `mu = cum[w]`, `sd = max(mu·cv[w], 1e-9)`, `z_c,w = (have_c,w − mu) / sd`
- `risk_w = Σ_c π_c · sf(z_c,w)`
- `short_w = Σ_c π_c · sd · (pdf(z_c,w) − z_c,w · sf(z_c,w))`

`risk` is the largest `risk_w`. `risk_week` is the first week reaching it, with the same 1e-12 tie rule as today. `units_short` is the largest `short_w`. `value_at_risk` is `units_short × price`, as today.

**Order quantity.** The new order is on time with probability `p`, otherwise `D` weeks late:
- on time: `mu1 = cum[L]`, `sd1 = max(mu1·cv[L], 1e-9)`
- late: `mu2 = cum[L+D]`, `sd2 = max(mu2·cv[L+D], 1e-9)`

The `target` T solves `p·Φ((T−mu1)/sd1) + (1−p)·Φ((T−mu2)/sd2) = service`. When `p = 1` or `D = 0`, use today's closed form `mu1 + ppf(service)·mu1·cv[L]` (no 1e-9 floor) so today's numbers are reproduced exactly. When `D = 0`, the risk also uses a single all-on-time case for the same reason. Otherwise, solve by **bisection with 80 iterations**, between the two single-case targets `mu1 + ppf·sd1` and `mu2 + ppf·sd2`. The search runs the same way in Python and JS, so the order quantities match to the unit.
- `demand` = `p·mu1 + (1−p)·mu2` (expected demand to cover)
- `safety` = `target − demand`
- `position` is unchanged: on hand plus every open order, late or not
- Rounding up to pallets is unchanged

`run.py` passes each SKU the `p` and `D` for its source.

## 4. Forecast horizon (`planner/forecast.py`)
Raise `H` from 20 to 26. The worst case is an 11-week lead + 6-week slider + `D` of 3, which needs demand through week index 20, so 21 weeks. Twenty-six leaves room in case `D` grows. `cv` gets 26 entries.

The backtest needs `H` weeks of actuals after each forecast date. With `H = 26`, there are **7 forecast dates in 2025 (was 9) and 6 in 2026 (was 8)**. The model choice and the scores are recomputed, and the README results tables get updated to the new numbers.

## 5. 2026 replay (`simulate` in `run.py` and `inventory.py`)
- Before the replay, draw one late/on-time flag for every SKU-week, using the generating rates from section 1 and a fixed seed. An order placed in week t arrives at `t + lead + D_true·late[i, t]`, where `D_true` is a late delay drawn from the same distribution `make_data` uses.
- The same draws apply to the tool, to the "last year plus N weeks of cover" rule, and to every point on both service curves.
- The tool's weekly target uses the mixture target from section 3, with **2025 reliability** and `cv25` (no 2026 information).
- The rule ignores reliability, as a typical planner's rule would. It keeps its usual **2 weeks of cover**, fixed in advance and not tuned to the result (`replay.ruleCover`).
- **Equal-stock comparison:** the tool's service curve is read at the rule's average stock, on a straight line between the two nearest settings (`replay.equalStock`: stock, demand met, lost sales). The headline reports that result, whichever way it goes. If the rule's stock falls outside the tool's curve, the page says the two can't be compared.
- The starting pipeline (orders already placed before the replay starts) arrives on time.

## 6. Outputs
- `output/order_plan.csv`: add `on_time` and `late_by` columns.
- `output/results.json`: add `suppliers` = today's `{source: {onTime, lateBy, deliveries}}`. Each entry in `skus` already carries `source`.

## 7. Page (`web/planner.js`, `web/template.html`)
- `Planner.plan(s, cv, o)` takes `p` and `D` (from `R.suppliers[s.source]`) and uses the same math as section 3. The extra-delay slider still adds to `L` and to every open order.
- **Detail panel:** two new facts for the product's supplier type, "On time" (e.g. 75%) and "Late by" (e.g. 3 weeks, when late). The facts grid wraps to a second row if it needs to.
- **Stock chart:** keep the two lines (orders arrive on time). Add a lighter dashed line, "with the order, if orders arrive late": open orders and the new order all arrive `D` weeks late. The hover text gives all three values. `plan()` returns this as `withOrderLate`.
- The "Supplier delay" slider label becomes "Extra supplier delay". The presets are unchanged.
- **Brief facts:** each listed product line adds its supplier's on-time rate and typical delay, so those numbers pass the number check.
- Use US spelling throughout.

## 8. Tests (`tests/test_planner.py`)
1. **No change by default:** for every SKU, `on_time=1` (and separately `late_by=0`) gives the same result as today.
2. **By hand:** `fc = 100`/week, `cv = 0`, on hand 150, one open order of 300 promised for week 1, lead 3, pallet 50, `p = 0.5`, `D = 2`.
   - On time, stock never runs out. Late, the order arrives in week 3 (outside the window), so weeks 1–2 run short.
   - Expect `risk = 0.5`, `risk_week = 1`, `units_short = 75` (0.5 × 150 in week 2).
   - Target: on time covers 400, late covers 600. At service 0.95, target ≈ 600 → need 150 → order 150. At service 0.4, target ≈ 400 → order 0.
3. **Direction:** lowering `p`, or raising `D`, never lowers `risk` or `order`.
4. **Measurement:** the rates measured from `deliveries.csv` are close to the generating rates (on time within 3 points; `D` = 1 domestic, 3 import). The replay's reliability uses only deliveries that arrived before 2026-01-01.
5. **Simulation with late arrivals:** a hand case where a late order lands `D` weeks later, and every unit is still accounted for.
6. **Browser matches Python:** the existing test gets reliability added to its case grid (including `p = 1`, the real rates and `p = 0.5, D = 4`). `order` still has to match exactly.

## 9. Docs
- README: update the results tables and the number of checks, and add `deliveries.csv` and reliability to "How it works".
- README Limits, add:
  - lateness is modeled as on time or late by one typical delay
  - orders are late independently of each other
  - nothing arrives early
  - the starting pipeline in the replay is assumed on time
- Add a row to `AI_LOG.md`.

## Done means (from CLAUDE.md)
- Rebuild: `python -m planner.make_data && python -m planner.run && python -m planner.build_page`
- `python -m pytest` passes. Show the test output.
- `output/index.html` is rebuilt and opens with no errors.

## Assumptions made without asking (flag any you disagree with)
- Open orders count fully in `position`, even if they might be late.
- `demand` in the CSV becomes the probability-weighted demand to cover.
- The rule in the replay ignores reliability.
- The replay's late flags come from the generating rates, not from the measured ones.
- No sliders for the on-time rate or the typical delay. Reliability is always the measured value.
