# AI log

How I used Claude Code on this project: what I asked, what Claude proposed, and what I decided.

- **Starting point:** Claude built the original version (first commit). Everything below is my own work with Claude Code.

| Step | What I asked | What Claude proposed | What I accepted, changed or rejected, and why |
| --- | --- | --- | --- |
| 1 | Explain how plan_sku sets the Drawer tower order | Walked through demand, safety stock and pallets; reran the code to confirm 2,136 | Accepted. Matched my hand calculation. |
| 2 | Interview me, write SPEC.md, then build supplier reliability | On-time rate and typical delay per supplier type, measured from a made-up delivery history; risk and order quantity use them; forecast horizon raised to 26 weeks; replay simulates late deliveries and compares against 3 weeks of cover instead of 2 to keep stock level matched | Rejected moving the benchmark to 3 weeks of cover to keep the headline. Asked for an equal-stock comparison instead (row 4). |
| 3 | Suspected the late-delivery logic double-counted risk | Showed the weighted 95% formula in order_target and a 4-million-run simulation (95.03% covered) | Accepted. Double-counting would have added about 1,000 units. |
| 4 | Compare tool and rule at equal stock, same late deliveries, benchmark back at 2 weeks | Equal-stock reading of the curves; tool loses 28% less ($6.5M vs $9.1M) at $5.8M | Accepted. Smaller claim than the original version's 42%, but fair. |
| 5 | Asked why the forecast horizon changed | Raised from 20 to 26 weeks so the late case never reads past the forecast; scores barely moved (blend still 24.4%) | Accepted. Fewer test dates (6 in 2026), but the forecast now covers the worst-case delay. |
