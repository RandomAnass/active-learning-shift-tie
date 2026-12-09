/* Formulas used by the page. Every function cites the equation of the camera-ready paper
   (Active Preference Learning Under Deployment Shift and Ties, FLLMPT @ NeurIPS 2026)
   that it implements. Shared by the browser (window.APLMath) and by tests/check_math.js (node). */
(function (root, factory) {
  'use strict';
  var api = factory();
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.APLMath = api;
})(typeof window !== 'undefined' ? window : this, function () {
  'use strict';

  // ------------------------------------------------------------------ Bradley-Terry (Section 3)
  function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
  // Information a binary label carries about the margin: sigma(xi)(1 - sigma(xi)).
  function btInfo(xi) { var s = sigmoid(xi); return s * (1 - s); }

  // ------------------------------------------------------------------ Rao-Kupper, Eq. (1)
  // xi = reward margin, nu >= 1 tie parameter, kappa = log nu.
  // Returns probabilities, scores in xi and kappa, and the information entries computed
  // directly from the scores (independent of the closed forms below).
  function rk(xi, nu) {
    var t = Math.exp(xi), a = nu + t, b = 1 + nu * t;
    var pP = t / a, pM = 1 / b, p0 = (nu * nu - 1) * t / (a * b);
    var sP = nu / a, sM = -nu * t / b, s0 = nu * (1 - t * t) / (a * b);       // App. B.5
    var lam = pP * sP * sP + pM * sM * sM + p0 * s0 * s0;
    var gam = 0, tau = 0;
    if (nu > 1 + 1e-12) {
      var kP = -nu / a, kM = -nu * t / b, k0 = 2 * nu * nu / (nu * nu - 1) - nu / a - nu * t / b; // Eq. (kappa-scores)
      gam = pP * sP * kP + pM * sM * kM + p0 * s0 * k0;
      tau = pP * kP * kP + pM * kM * kM + p0 * k0 * k0;
    }
    return { pP: pP, pM: pM, p0: p0, lam: lam, gam: gam, tau: tau };
  }
  function tieRateAtZero(nu) { return (nu - 1) / (nu + 1); }            // p0(0), Section 3

  // Lemma 1, Eq. (9): information about the margin for known nu.
  function lambda(xi, nu) {
    var t = Math.exp(xi);
    return nu * nu * t * (nu * t * t + 2 * t + nu) / Math.pow((nu + t) * (1 + nu * t), 2);
  }
  // App. B.6, Eq. (joint-fisher): cross information gamma and tie-parameter information tau.
  function gamma(xi, nu) {
    var t = Math.exp(xi), D = (nu + t) * (1 + nu * t);
    return -nu * nu * nu * t * (t * t - 1) / (D * D);
  }
  function tau(xi, nu) {
    var t = Math.exp(xi), D = (nu + t) * (1 + nu * t);
    return nu * nu * t * (nu * (nu * nu + 3) * (t * t + 1) + 2 * (3 * nu * nu + 1) * t) / ((nu * nu - 1) * D * D);
  }
  // App. B.6, Eq. (schur): efficient information when nu is estimated from the same comparisons.
  function effInfo(xi, nu) {
    var u = Math.exp(xi) + Math.exp(-xi);
    return 4 * nu * nu / (nu * (nu * nu + 3) * u + 2 * (3 * nu * nu + 1));
  }
  // App. B.6, Eq. (lamJ): independent prior information J about kappa, per new comparison.
  function lamJ(xi, nu, J) {
    if (J === Infinity) return lambda(xi, nu);
    var g = gamma(xi, nu);
    return lambda(xi, nu) - g * g / (tau(xi, nu) + J);
  }
  // App. B.6, Eq. (Jcrit): prior information above which off-zero maxima return (nu > 3).
  function Jcrit(nu) {
    if (nu <= 3) return Infinity;
    return 2 * nu * nu * (nu * nu + 3) / ((nu - 3) * (nu - 1) * Math.pow(nu + 1, 3));
  }
  // Lemma 1, Eq. (10).
  function tNu(nu) {
    if (nu <= 3) return 1;
    var a = nu - 3 / nu;
    return 0.5 * (a + Math.sqrt(a * a - 4));
  }
  function peak(nu) { return nu <= 3 ? 0 : Math.log(tNu(nu)); }
  // Eq. (15): information at the peak relative to zero margin.
  function gainRatio(nu) { return nu <= 3 ? 1 : (nu + 1) * (nu + 1) / (8 * (nu - 1)); }
  // App. B.6: value of the information at the peak, nu^2 / (4 (nu^2 - 1)).
  function lambdaAtPeak(nu) { return nu <= 3 ? lambda(0, nu) : nu * nu / (4 * (nu * nu - 1)); }
  // App. B.5, Eq. (pA-deriv): d lambda / d t, with Q(t) = nu t^2 + (3 - nu^2) t + nu.
  function Q(t, nu) { return nu * t * t + (3 - nu * nu) * t + nu; }
  function dLambdaDt(t, nu) {
    return -nu * nu * nu * (t - 1) * (t + 1) * Q(t, nu) / (Math.pow(nu + t, 3) * Math.pow(1 + nu * t, 3));
  }
  // Location of the maximum of lamJ over xi >= 0 (numerical; the paper proves there is one
  // switch, at J = Jcrit). Grid then golden-section refinement.
  function argmaxLamJ(nu, J) {
    var best = -1, arg = 0, i, x, v;
    for (i = 0; i <= 600; i++) { x = 8 * i / 600; v = lamJ(x, nu, J); if (v > best + 1e-15) { best = v; arg = x; } }
    var lo = Math.max(0, arg - 8 / 600), hi = arg + 8 / 600, g = 0.6180339887498949;
    for (i = 0; i < 80; i++) {
      var c = hi - g * (hi - lo), d = lo + g * (hi - lo);
      if (lamJ(c, nu, J) >= lamJ(d, nu, J)) hi = d; else lo = c;
    }
    x = 0.5 * (lo + hi);
    return lamJ(x, nu, J) >= lamJ(0, nu, J) + 1e-14 ? x : 0;
  }

  // ------------------------------------------------------------------ Two sources, Section 4
  // The paper's two-source instance (App. A.3): theta = (1, 0), H = (4, 1), V = (1, 9).
  var INSTANCE = { th1: 1, th2: 0, H1: 4, H2: 1, V1: 1, V2: 9 };

  // m1 = share of labels from source 1, q1 = deployment share of source 1, T = budget.
  function sources(m1, q1, T, S) {
    S = S || INSTANCE;
    var m2 = 1 - m1, q2 = 1 - q1;
    var Am = m1 * S.H1 + m2 * S.H2;                                   // Eq. (3)
    var Hq = q1 * S.H1 + q2 * S.H2;
    var thM = (m1 * S.H1 * S.th1 + m2 * S.H2 * S.th2) / Am;           // Eq. (3)
    var thQ = (q1 * S.H1 * S.th1 + q2 * S.H2 * S.th2) / Hq;
    var Bm = m1 * S.V1 + m2 * S.V2;
    var varU = Bm / (T * Am * Am);                                    // Prop. 1 (scalar sandwich)
    var placement = 0.5 * Hq * (thM - thQ) * (thM - thQ);             // Eq. (4), first term
    var estimation = 0.5 * Hq * varU;                                 // Eq. (4), second term
    var a1 = S.V1 / Hq, a2 = S.V2 / Hq;                               // a_k = tr(V_k H_q^-1)
    var sumW = q1 * q1 / m1 + q2 * q2 / m2;                           // sum_k q_k^2 / m_k
    var varW = (q1 * q1 * S.V1 / m1 + q2 * q2 * S.V2 / m2) / (T * Hq * Hq); // Eq. (7)
    var riskW = (q1 * q1 * a1 / m1 + q2 * q2 * a2 / m2) / (2 * T);    // Prop. 2
    var r1 = q1 * Math.sqrt(a1), r2 = q2 * Math.sqrt(a2);
    return {
      m1: m1, q1: q1, T: T, Am: Am, Hq: Hq, Bm: Bm, thM: thM, thQ: thQ, a1: a1, a2: a2,
      varU: varU, varW: varW, placement: placement, estimation: estimation,
      riskU: placement + estimation, riskW: riskW,
      mIW: r1 / (r1 + r2),                                            // Eq. (8)
      riskIWstar: (r1 + r2) * (r1 + r2) / (2 * T),
      w1: q1 / m1, w2: q2 / m2, wMax: Math.max(q1 / m1, q2 / m2),
      essFrac: 1 / sumW                                               // Kish ESS / T for exact source weights
    };
  }
  // Best unweighted allocation for any q1 and T (numerical minimum of Eq. (4) over m1).
  function bestUnweighted(q1, T, S) {
    var best = Infinity, arg = 0.5, i, m, v;
    for (i = 1; i < 2000; i++) { m = i / 2000; v = sources(m, q1, T, S).riskU; if (v < best) { best = v; arg = m; } }
    var lo = Math.max(1e-6, arg - 1 / 2000), hi = Math.min(1 - 1e-6, arg + 1 / 2000), g = 0.6180339887498949;
    for (i = 0; i < 80; i++) {
      var c = hi - g * (hi - lo), d = lo + g * (hi - lo);
      if (sources(c, q1, T, S).riskU <= sources(d, q1, T, S).riskU) hi = d; else lo = c;
    }
    m = 0.5 * (lo + hi);
    return { m1: m, risk: sources(m, q1, T, S).riskU };
  }
  // Budget at which the best unweighted and the best exactly weighted allocations tie.
  function crossover(q1, S) {
    function f(T) { return bestUnweighted(q1, T, S).risk - sources(0.5, q1, T, S).riskIWstar; }
    var lo = 1, hi = 1e5;
    if (f(lo) * f(hi) > 0) return NaN;
    for (var i = 0; i < 100; i++) { var mid = Math.sqrt(lo * hi); if (f(lo) * f(mid) <= 0) hi = mid; else lo = mid; }
    return Math.sqrt(lo * hi);
  }
  // Closed forms of App. A.3 for q = (1/2, 1/2).
  function workedRisk(m1, T) {
    var u = 1 + 3 * m1;
    return 4 * (2 * m1 - 1) * (2 * m1 - 1) / (5 * u * u) + 5 * (9 - 8 * m1) / (4 * T * u * u);
  }
  function m1StarClosed(T) { return (16 * T + 155) / (32 * T + 60); }
  function minRiskClosed(T) { return 4 * (4 * T - 5) / (T * (16 * T + 105)); }

  // ------------------------------------------------------------------ helpers from the primer
  // Kish effective sample size (standard formula; the paper reports ESS but does not print it).
  function kish(w) { var s = 0, s2 = 0; for (var i = 0; i < w.length; i++) { s += w[i]; s2 += w[i] * w[i]; } return s * s / s2; }
  // Neyman allocation m_k proportional to q_k sigma_k.
  function neyman(q, sd) { var r = q.map(function (x, i) { return x * sd[i]; }), z = r.reduce(function (a, b) { return a + b; }, 0); return r.map(function (x) { return x / z; }); }
  // Best single prediction for two disagreeing sources (win rates p1, p2), share s from source 1.
  function sharedTarget(s, p1, p2) { return s * p1 + (1 - s) * p2; }

  return {
    sigmoid: sigmoid, btInfo: btInfo, rk: rk, tieRateAtZero: tieRateAtZero, lambda: lambda,
    gamma: gamma, tau: tau, effInfo: effInfo, lamJ: lamJ, Jcrit: Jcrit, tNu: tNu, peak: peak,
    gainRatio: gainRatio, lambdaAtPeak: lambdaAtPeak, Q: Q, dLambdaDt: dLambdaDt, argmaxLamJ: argmaxLamJ,
    INSTANCE: INSTANCE, sources: sources, bestUnweighted: bestUnweighted, crossover: crossover,
    workedRisk: workedRisk, m1StarClosed: m1StarClosed, minRiskClosed: minRiskClosed,
    kish: kish, neyman: neyman, sharedTarget: sharedTarget
  };
});
