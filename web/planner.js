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
  const cdf = z => sf(-z);
  // Same 80 halvings as order_target in planner/inventory.py.
  function orderTarget(p, mu1, sd1, mu2, sd2, service) {
    const z = ppf(service), a = mu1 + z * sd1, b = mu2 + z * sd2;
    let lo = Math.min(a, b), hi = Math.max(a, b);
    for (let i = 0; i < 80; i++) {
      const m = (lo + hi) / 2;
      p * cdf((m - mu1) / sd1) + (1 - p) * cdf((m - mu2) / sd2) < service ? lo = m : hi = m;
    }
    return (lo + hi) / 2;
  }
  // rel = {onTime, lateBy} for the product's supplier type: each order arrives on time with
  // probability onTime, otherwise lateBy weeks late, independently of the others.
  function plan(s, cv, o, rel = { onTime: 1, lateBy: 0 }) {
    const p = rel.onTime, D = rel.lateBy;
    const fc = s.fc.map(x => x * (1 + o.demand)), lead = s.lead + o.delay;
    const cum = []; fc.reduce((a, x, i) => cum[i] = a + x, 0);
    // Every on-time/late combination of the open orders, with its probability.
    const cases = [], pOn = D === 0 ? 1 : p;   // no delay: every combination is the same, so use one
    for (let m = 0; m < 2 ** s.orders.length; m++) {
      let prob = 1;
      const arr = s.orders.map(([q, t], j) => { const late = (m >> j) & 1; prob *= late ? 1 - pOn : pOn; return [q, t + o.delay + D * late]; });
      if (prob > 0) cases.push([prob, arr]);
    }
    let risk = 0, riskWeek = null, short = 0;
    for (let w = 0; w < lead; w++) {
      const sd = Math.max(cum[w] * cv[w], 1e-9);
      let r = 0, gap = 0;
      for (const [prob, arr] of cases) {
        const have = s.onHand + arr.reduce((a, [q, t]) => a + (t <= w ? q : 0), 0);
        const z = (have - cum[w]) / sd, tail = sf(z);
        r += prob * tail; gap += prob * sd * (pdf(z) - z * tail);
      }
      if (r > risk + 1e-12) { risk = r; riskWeek = w; }
      short = Math.max(short, gap);
    }
    let mu, safety, target;
    if (p >= 1 || D === 0) {
      mu = cum[lead]; safety = ppf(o.service) * mu * cv[lead]; target = mu + safety;
    } else {
      const mu1 = cum[lead], mu2 = cum[lead + D];
      target = orderTarget(p, mu1, Math.max(mu1 * cv[lead], 1e-9), mu2, Math.max(mu2 * cv[lead + D], 1e-9), o.service);
      mu = p * mu1 + (1 - p) * mu2; safety = target - mu;
    }
    const position = s.onHand + s.orders.reduce((a, [q]) => a + q, 0);
    const order = Math.ceil(+(Math.max(0, target - position) / s.pallet).toFixed(9)) * s.pallet;
    // Expected stock at the end of each week: without the order, with it, and with it if every order is late.
    const path = (extra, newOrder) => {
      const out = []; let a = s.onHand;
      for (let w = 0; w < fc.length; w++) {
        const inb = s.orders.reduce((x, [q, t]) => x + (t + o.delay + extra === w ? q : 0), 0);
        a = Math.max(0, a + inb + (w === lead + extra ? newOrder : 0) - fc[w]);
        out.push(a);
      }
      return out;
    };
    return { risk, riskWeek, short, valueAtRisk: short * s.price, demand: mu, safety, target, position, order, fc, lead,
             without: path(0, 0), withOrder: path(0, order), withOrderLate: path(D, order), onTime: p, lateBy: D };
  }
  return { plan, sf, ppf };
})();
if (typeof module !== "undefined") module.exports = Planner;
