// The same order math as planner/inventory.py, so the sliders can re-plan instantly.
// tests/test_planner.py runs both and fails if they ever disagree.
const Planner = (() => {
  const pdf = z => Math.exp(-(z ** 2) / 2) / Math.sqrt(2 * Math.PI);
  // Upper tail of the normal curve: series near zero, continued fraction further out.
  function sf(z) {
    if (z < 0) return 1 - sf(-z);
    if (z > 38) return 0;
    if (z < 3) {
      let term = z, sum = z;
      for (let k = 1; k < 120; k++) { term *= z * z / (2 * k + 1); sum += term; }
      return 0.5 - pdf(z) * sum;
    }
    let f = 0;
    for (let k = 100; k > 0; k--) f = k / (z + f);
    return pdf(z) / (z + f);
  }
  function ppf(p) {
    let lo = -8, hi = 8;
    for (let i = 0; i < 80; i++) { const m = (lo + hi) / 2; 1 - sf(m) < p ? lo = m : hi = m; }
    return (lo + hi) / 2;
  }
  function plan(s, cv, o) {
    const fc = s.fc.map(x => x * (1 + o.demand)), lead = s.lead + o.delay;
    const cum = []; fc.reduce((a, x, i) => cum[i] = a + x, 0);
    let risk = 0, riskWeek = null, short = 0;
    for (let w = 0; w < lead; w++) {
      const have = s.onHand + s.orders.reduce((a, [q, t]) => a + (t + o.delay <= w ? q : 0), 0);
      const sd = Math.max(cum[w] * cv[w], 1e-9), z = (have - cum[w]) / sd, r = sf(z);
      if (r > risk + 1e-12) { risk = r; riskWeek = w; }
      short = Math.max(short, sd * (pdf(z) - z * r));
    }
    const mu = cum[lead], safety = ppf(o.service) * mu * cv[lead], target = mu + safety;
    const position = s.onHand + s.orders.reduce((a, [q]) => a + q, 0);
    const order = Math.ceil(+(Math.max(0, target - position) / s.pallet).toFixed(9)) * s.pallet;
    // Expected stock at the end of each week, without and with the suggested order.
    const without = [], withOrder = [];
    let a = s.onHand, b = s.onHand;
    for (let w = 0; w < fc.length; w++) {
      const inb = s.orders.reduce((x, [q, t]) => x + (t + o.delay === w ? q : 0), 0);
      a = Math.max(0, a + inb - fc[w]); b = Math.max(0, b + inb + (w === lead ? order : 0) - fc[w]);
      without.push(a); withOrder.push(b);
    }
    return { risk, riskWeek, short, valueAtRisk: short * s.price, demand: mu, safety, target, position, order, fc, lead, without, withOrder };
  }
  return { plan, sf, ppf };
})();
if (typeof module !== "undefined") module.exports = Planner;
