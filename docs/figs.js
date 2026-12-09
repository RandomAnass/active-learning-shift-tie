/* Animated figures of the project page. Each figure is an inline SVG that loops through a few
   named steps while it is on screen; the step buttons jump, the round button pauses. Colours come
   from the page's CSS custom properties, so the figures follow the light and dark themes.
   Formulas come from math.js (window.APLMath). With prefers-reduced-motion the final frame is shown. */
(function () {
  'use strict';
  var NS = 'http://www.w3.org/2000/svg', A = window.APLMath, doc = document;
  var reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function mk(parent, tag, at, text) {
    var e = doc.createElementNS(NS, tag);
    for (var k in at) e.setAttribute(k, at[k]);
    if (text !== undefined) e.textContent = text;
    parent.appendChild(e);
    return e;
  }
  function set(e, at) { for (var k in at) e.setAttribute(k, at[k]); return e; }
  function clamp(u) { return Math.max(0, Math.min(1, u)); }
  function ease(u) { u = clamp(u); return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2; }
  function seg(t, a, b) { return ease((t - a) / (b - a)); }       // 0 before a, 1 after b, eased between
  function mix(a, b, u) { return a + (b - a) * u; }
  function fmt(x, d) { return x.toFixed(d).replace('-', '−'); }

  var ICON = {
    Pause: '<svg width="10" height="12" viewBox="0 0 10 12" aria-hidden="true"><rect width="3.5" height="12" rx="1" fill="currentColor"/><rect x="6.5" width="3.5" height="12" rx="1" fill="currentColor"/></svg>',
    Play: '<svg width="10" height="12" viewBox="0 0 10 12" aria-hidden="true"><path d="M1 .8L9.6 6 1 11.2z" fill="currentColor"/></svg>'
  };

  /* o: id, T (loop length, s), START (start of each step), REST (frame shown when motion is off),
        build(svg), draw(t), optional slider {min, max, step, toT(value), fromT(t)} */
  function run(o) {
    var fig = doc.getElementById(o.id);
    if (!fig) return;
    var svg = fig.querySelector('svg'), btn = fig.querySelector('.anim-play');
    var steps = fig.querySelectorAll('.anim-step'), caps = fig.querySelectorAll('.anim-cap p');
    var slider = fig.querySelector('input[type=range]');
    var t = o.REST, want = !reduced, vis = false, started = false, raf = null, last = null;
    o.build(svg);
    function render() {
      o.draw(t);
      var k = 0;
      while (k + 1 < o.START.length && t >= o.START[k + 1]) k++;
      Array.prototype.forEach.call(steps, function (b, j) {
        b.classList.toggle('on', j === k);
        b.setAttribute('aria-pressed', j === k ? 'true' : 'false');
      });
      Array.prototype.forEach.call(caps, function (c, j) { c.hidden = j !== k; });
      if (slider && o.slider && doc.activeElement !== slider) slider.value = o.slider.fromT(t);
    }
    function frame(now) {
      if (last !== null) t += Math.min(0.1, (now - last) / 1000);
      last = now;
      if (t >= o.T) t -= o.T;
      render();
      raf = requestAnimationFrame(frame);
    }
    function sync() {
      var s = want ? 'Pause' : 'Play';
      btn.innerHTML = ICON[s];
      btn.setAttribute('aria-label', s);
      if (want && vis && !raf) { last = null; raf = requestAnimationFrame(frame); }
      if (!(want && vis) && raf) { cancelAnimationFrame(raf); raf = null; }
    }
    btn.onclick = function () { want = !want; sync(); };
    Array.prototype.forEach.call(steps, function (b, k) {
      b.onclick = function () {
        if (want) t = o.START[k];
        else { t = k + 1 < o.START.length ? o.START[k + 1] - 0.05 : o.REST; }
        render();
      };
    });
    if (slider && o.slider) {
      slider.oninput = function () { want = false; sync(); t = o.slider.toT(Number(slider.value)); render(); };
    }
    window.__anims = window.__anims || {};
    window.__anims[o.id] = function (s) { want = false; sync(); t = s; render(); };   // show any frame (tests)
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) {
        vis = es[es.length - 1].isIntersecting;
        if (vis && want && !started) { started = true; t = 0; }
        sync();
      }, { threshold: 0.3 }).observe(fig);
    } else { vis = true; if (want) t = 0; }
    render();
    sync();
  }

  /* ------------------------------------------------------------------ Figure 1: the setting */
  (function () {
    var el = {};
    var GROUPS = [{ name: 'ML researchers', verdict: 'prefer A', s: [0.6, 0.2, 0.2], y: 40 },
                  { name: 'Students', verdict: 'prefer B', s: [0.2, 0.2, 0.6], y: 142 }];
    function build(svg) {
      set(svg, { viewBox: '0 0 680 250' });
      var g = mk(svg, 'g', {});
      el.card = mk(g, 'g', {});
      mk(el.card, 'rect', { x: 14, y: 30, width: 236, height: 190, rx: 10, 'class': 'f-card' });
      mk(el.card, 'text', { x: 30, y: 58, 'class': 'f-b' }, '“How should I normalize my');
      mk(el.card, 'text', { x: 30, y: 76, 'class': 'f-b' }, 'training and test data?”');
      el.a = mk(g, 'g', {});
      mk(el.a, 'rect', { x: 28, y: 92, width: 208, height: 50, rx: 8, 'class': 'f-chip' });
      mk(el.a, 'text', { x: 40, y: 113, 'class': 'f-t' }, 'A  Fit the scaler on the training');
      mk(el.a, 'text', { x: 40, y: 131, 'class': 'f-t' }, 'set, then apply it to both sets.');
      el.b = mk(g, 'g', {});
      mk(el.b, 'rect', { x: 28, y: 152, width: 208, height: 54, rx: 8, 'class': 'f-chip' });
      mk(el.b, 'text', { x: 40, y: 173, 'class': 'f-t' }, 'B  Normalize before splitting to');
      mk(el.b, 'text', { x: 40, y: 191, 'class': 'f-t' }, 'keep scaling consistent.');
      el.groups = GROUPS.map(function (G) {
        var q = mk(g, 'g', {}), W = 196, x0 = 300;
        mk(q, 'rect', { x: x0 - 12, y: G.y - 6, width: W + 24, height: 82, rx: 10, 'class': 'f-card' });
        mk(q, 'text', { x: x0, y: G.y + 16, 'class': 'f-b' }, G.name);
        mk(q, 'text', { x: x0 + W, y: G.y + 16, 'class': 'f-t f-mute', 'text-anchor': 'end' }, G.verdict);
        var bars = ['f-A', 'f-tie', 'f-B'].map(function (c) { return mk(q, 'rect', { y: G.y + 30, height: 22, 'class': c }); });
        var labs = ['A', 'tie', 'B'].map(function (s) { return mk(q, 'text', { y: G.y + 46, 'class': 'f-s f-on', 'text-anchor': 'middle' }, s); });
        var link = mk(g, 'path', { 'class': 'f-link', d: 'M250 125 C 270 125, 268 ' + (G.y + 35) + ', 288 ' + (G.y + 35) });
        return { g: q, bars: bars, labs: labs, link: link, G: G, x0: x0, W: W };
      });
      el.model = mk(g, 'g', {});
      mk(el.model, 'rect', { x: 566, y: 70, width: 100, height: 110, rx: 12, 'class': 'f-model' });
      mk(el.model, 'text', { x: 616, y: 112, 'class': 'f-b', 'text-anchor': 'middle' }, 'one reward');
      mk(el.model, 'text', { x: 616, y: 130, 'class': 'f-b', 'text-anchor': 'middle' }, 'model');
      mk(el.model, 'text', { x: 616, y: 152, 'class': 'f-s f-mute', 'text-anchor': 'middle' }, 'serves both');
      el.flows = GROUPS.map(function (G) {
        return mk(g, 'path', { 'class': 'f-link', d: 'M508 ' + (G.y + 35) + ' C 536 ' + (G.y + 35) + ', 536 125, 562 125' });
      });
      el.dots = GROUPS.map(function () { return mk(g, 'circle', { r: 5, 'class': 'f-dot' }); });
    }
    function draw(t) {
      set(el.card, { opacity: seg(t, 0, 0.6) });
      set(el.a, { opacity: seg(t, 0.5, 1.1) });
      set(el.b, { opacity: seg(t, 0.9, 1.5) });
      el.groups.forEach(function (q, i) {
        var u = seg(t, 3 + 0.5 * i, 3.8 + 0.5 * i), grow = seg(t, 3.6 + 0.5 * i, 5.2 + 0.5 * i), x = q.x0;
        set(q.g, { opacity: u });
        set(q.link, { opacity: u, 'stroke-dasharray': 120, 'stroke-dashoffset': 120 * (1 - u) });
        q.G.s.forEach(function (s, j) {
          var w = q.W * s * grow;
          set(q.bars[j], { x: x, width: Math.max(0, w) });
          set(q.labs[j], { x: x + w / 2, opacity: grow > 0.85 ? 1 : 0 });
          x += w;
        });
      });
      var m = seg(t, 6, 6.8);
      set(el.model, { opacity: m });
      el.flows.forEach(function (f, i) {
        set(f, { opacity: m });
        var u = ((t - 6.8) / 1.6 + i * 0.5) % 1, len = f.getTotalLength(), p = f.getPointAtLength(len * clamp(u));
        set(el.dots[i], { cx: p.x, cy: p.y, opacity: t > 6.8 ? 1 : 0 });
      });
    }
    run({ id: 'fig-setting', T: 10.5, START: [0, 3, 6], REST: 10, build: build, draw: draw });
  })();

  /* ------------------------------------------------------------------ Figure 2: the label mix sets the target */
  (function () {
    var el = {}, P = { x0: 70, x1: 430, y0: 232, y1: 36 };
    function X(m) { return mix(P.x0, P.x1, m); }
    function Y(v) { return mix(P.y0, P.y1, v); }
    function target(m) { return 4 * m / (1 + 3 * m); }                    // Eq. (3) for the instance of App. A.3
    function sdU(m, T) { return Math.sqrt((m + 9 * (1 - m)) / (Math.pow(1 + 3 * m, 2) * T)); }
    function sdW(m, T) { return Math.sqrt((0.25 / m + 9 * 0.25 / (1 - m)) / (2.5 * 2.5 * T)); }
    function build(svg) {
      set(svg, { viewBox: '0 0 680 290' });
      var g = mk(svg, 'g', {}), d = '', i;
      mk(g, 'line', { x1: P.x0, y1: P.y0, x2: P.x1, y2: P.y0, 'class': 'f-axis' });
      mk(g, 'line', { x1: P.x0, y1: P.y0, x2: P.x0, y2: P.y1, 'class': 'f-axis' });
      [[0, '0'], [0.2, '20%'], [0.5, '50%'], [1, '100%']].forEach(function (a) {
        mk(g, 'text', { x: X(a[0]), y: P.y0 + 20, 'class': 'f-s f-mute', 'text-anchor': 'middle' }, a[1]);
      });
      [[0, '0'], [0.5, '0.5'], [0.8, '0.8'], [1, '1']].forEach(function (a) {
        mk(g, 'text', { x: P.x0 - 9, y: Y(a[0]) + 5, 'class': 'f-s f-mute', 'text-anchor': 'end' }, a[1]);
      });
      mk(g, 'text', { x: (P.x0 + P.x1) / 2, y: P.y0 + 44, 'class': 'f-t', 'text-anchor': 'middle' }, 'share of labels from source 1');
      mk(g, 'text', { x: 20, y: (P.y0 + P.y1) / 2, 'class': 'f-t', 'text-anchor': 'middle', transform: 'rotate(-90 20 ' + (P.y0 + P.y1) / 2 + ')' }, 'learned parameter');
      mk(g, 'line', { x1: P.x0, y1: Y(0.8), x2: P.x1, y2: Y(0.8), 'class': 'f-guide' });
      mk(g, 'text', { x: P.x1 - 2, y: Y(0.8) + 17, 'class': 'f-s f-mute', 'text-anchor': 'end' }, 'deployment-optimal 0.8');
      for (i = 0; i <= 100; i++) d += (i ? 'L' : 'M') + X(i / 100).toFixed(1) + ' ' + Y(target(i / 100)).toFixed(1);
      mk(g, 'path', { d: d, 'class': 'f-curve' });
      el.gap = mk(g, 'line', { 'class': 'f-gap' });
      el.gapT = mk(g, 'text', { 'class': 'f-s f-orange', 'text-anchor': 'start' }, 'mismatch');
      el.bandU = mk(g, 'line', { 'class': 'f-band f-bandU' });
      el.dotU = mk(g, 'circle', { r: 7, 'class': 'f-pt' });
      el.bandW = mk(g, 'line', { 'class': 'f-band f-bandW' });
      el.dotW = mk(g, 'circle', { r: 7, 'class': 'f-ptW' });
      // right: label mix, deployment mix, budget
      el.rows = [['labels', 498], ['deployment', 558]].map(function (r, k) {
        mk(g, 'text', { x: r[1] + 22, y: 250, 'class': 'f-s f-mute', 'text-anchor': 'middle' }, r[0]);
        return { s1: mk(g, 'rect', { x: r[1], width: 44, 'class': 'f-A' }), s2: mk(g, 'rect', { x: r[1], width: 44, 'class': 'f-B' }),
                 t1: mk(g, 'text', { x: r[1] + 22, 'class': 'f-s f-on', 'text-anchor': 'middle' }), k: k };
      });
      mk(g, 'text', { x: 550, y: 26, 'class': 'f-s f-mute', 'text-anchor': 'middle' }, 'share of source 1');
      el.T = mk(g, 'text', { x: 640, y: 120, 'class': 'f-b', 'text-anchor': 'middle' });
      mk(g, 'text', { x: 640, y: 138, 'class': 'f-s f-mute', 'text-anchor': 'middle' }, 'labels');
      el.w0 = mk(g, 'text', { x: 640, y: 180, 'class': 'f-s f-blue', 'text-anchor': 'middle' }, 'weights');
      el.w = mk(g, 'text', { x: 640, y: 197, 'class': 'f-s f-blue', 'text-anchor': 'middle' });
    }
    function draw(t) {
      var m = mix(0.5, 0.2, seg(t, 4, 6)), T = mix(40, 400, seg(t, 6.2, 7.8) * (t < 12 ? 1 : 1));
      if (t < 4) T = mix(40, 400, seg(t, 1.2, 3.4));
      if (t >= 8) T = 400;
      var th = target(m), sU = 2 * sdU(m, T), u3 = seg(t, 8.3, 9.6);
      set(el.dotU, { cx: X(m), cy: Y(th) });
      set(el.bandU, { x1: X(m), x2: X(m), y1: Y(Math.min(1.05, th + sU)), y2: Y(Math.max(0, th - sU)) });
      var gap = 0.8 - th;
      set(el.gap, { x1: X(m) + 16, x2: X(m) + 16, y1: Y(0.8), y2: Y(th), opacity: gap > 0.02 ? 1 : 0 });
      set(el.gapT, { x: X(m) + 30, y: Y(0.8 - gap / 2) + 4, opacity: gap > 0.15 ? 1 : 0 });
      var thW = mix(th, 0.8, u3), sW = 2 * sdW(m, T);
      set(el.dotW, { cx: X(m), cy: Y(thW), opacity: u3 > 0 ? 1 : 0 });
      set(el.bandW, { x1: X(m) + 0.01, x2: X(m), y1: Y(Math.min(1.05, thW + sW)), y2: Y(thW - sW), opacity: seg(t, 9.4, 10.2) });
      el.rows.forEach(function (r) {
        var s = r.k ? 0.5 : m, H = 190, yT = 40;
        set(r.s1, { y: yT + H * (1 - s), height: H * s });
        set(r.s2, { y: yT, height: H * (1 - s) });
        set(r.t1, { y: yT + H * (1 - s / 2) + 5 });
        r.t1.textContent = Math.round(100 * s) + '%';
      });
      el.T.textContent = 'T = ' + Math.round(T);
      set(el.w0, { opacity: u3 });
      set(el.w, { opacity: u3 });
      el.w.textContent = '×' + fmt(0.5 / m, 1) + ', ×' + fmt(0.5 / (1 - m), 2);
    }
    run({ id: 'fig-mix', T: 13, START: [0, 4, 8], REST: 12.5, build: build, draw: draw });
  })();

  /* ------------------------------------------------------------------ Figure 3: ties move the information peak */
  (function () {
    var el = {}, P = { x0: 64, x1: 470, y0: 232, y1: 30 }, XM = 4.5, YM = 0.32, N = 160;
    function X(x) { return mix(P.x0, P.x1, (x + XM) / (2 * XM)); }
    function Y(v) { return mix(P.y0, P.y1, v / YM); }
    function nuAt(t) {
      if (t < 4) return mix(1, 2.6, seg(t, 0.6, 3.6));
      if (t < 8) return mix(2.6, 3, seg(t, 4.2, 6));
      return mix(3, 10, seg(t, 8.4, 11.4));
    }
    function path(fn) {
      var d = '', i, x;
      for (i = 0; i <= N; i++) { x = -XM + 2 * XM * i / N; d += (i ? 'L' : 'M') + X(x).toFixed(1) + ' ' + Y(fn(x)).toFixed(1); }
      return d;
    }
    function build(svg) {
      set(svg, { viewBox: '0 0 680 290' });
      var g = mk(svg, 'g', {});
      mk(g, 'line', { x1: P.x0, y1: P.y0, x2: P.x1, y2: P.y0, 'class': 'f-axis' });
      mk(g, 'line', { x1: P.x0, y1: P.y0, x2: P.x0, y2: P.y1, 'class': 'f-axis' });
      [-4, -2, 0, 2, 4].forEach(function (v) { mk(g, 'text', { x: X(v), y: P.y0 + 20, 'class': 'f-s f-mute', 'text-anchor': 'middle' }, String(v).replace('-', '−')); });
      [0, 0.1, 0.2, 0.3].forEach(function (v) { mk(g, 'text', { x: P.x0 - 9, y: Y(v) + 5, 'class': 'f-s f-mute', 'text-anchor': 'end' }, v ? v.toFixed(1) : '0'); });
      mk(g, 'text', { x: (P.x0 + P.x1) / 2, y: P.y0 + 44, 'class': 'f-t', 'text-anchor': 'middle' }, 'predicted reward difference ξ');
      mk(g, 'text', { x: 18, y: (P.y0 + P.y1) / 2, 'class': 'f-t', 'text-anchor': 'middle', transform: 'rotate(-90 18 ' + (P.y0 + P.y1) / 2 + ')' }, 'information');
      mk(g, 'line', { x1: X(0), y1: P.y0, x2: X(0), y2: P.y1, 'class': 'f-guide' });
      mk(g, 'path', { d: path(function (x) { return A.lambda(x, 1); }), 'class': 'f-ghost' });
      el.est = mk(g, 'path', { 'class': 'f-est' });
      el.cur = mk(g, 'path', { 'class': 'f-curve f-green' });
      el.p1 = mk(g, 'circle', { r: 7, 'class': 'f-pk' });
      el.p2 = mk(g, 'circle', { r: 7, 'class': 'f-pk' });
      el.pe = mk(g, 'circle', { r: 7, 'class': 'f-ptW' });
      // right: tie rate for equally scored responses
      mk(g, 'text', { x: 580, y: 26, 'class': 'f-s f-mute', 'text-anchor': 'middle' }, 'equally scored responses');
      el.nu = mk(g, 'text', { x: 580, y: 62, 'class': 'f-big', 'text-anchor': 'middle' });
      el.o = ['f-A', 'f-tie', 'f-B'].map(function (c) { return mk(g, 'rect', { y: 86, height: 26, 'class': c }); });
      el.ot = mk(g, 'text', { x: 580, y: 104, 'class': 'f-s f-on', 'text-anchor': 'middle' });
      el.pk = mk(g, 'text', { x: 580, y: 150, 'class': 'f-t', 'text-anchor': 'middle' });
      el.lg1 = mk(g, 'text', { x: 580, y: 196, 'class': 'f-s f-greenT', 'text-anchor': 'middle' }, '— known tie parameter');
      el.lg2 = mk(g, 'text', { x: 580, y: 216, 'class': 'f-s f-blue', 'text-anchor': 'middle' }, '- - jointly estimated');
    }
    function draw(t) {
      var nu = nuAt(t), pk = A.peak(nu), p0 = A.tieRateAtZero(nu), e = seg(t, 12, 13);
      set(el.cur, { d: path(function (x) { return A.lambda(x, nu); }) });
      set(el.p1, { cx: X(pk), cy: Y(A.lambda(pk, nu)) });
      set(el.p2, { cx: X(-pk), cy: Y(A.lambda(pk, nu)) });
      set(el.est, { d: path(function (x) { return A.effInfo(x, nu); }), opacity: e });
      set(el.pe, { cx: X(0), cy: Y(A.effInfo(0, nu)), opacity: e });
      set(el.lg2, { opacity: e });
      el.nu.textContent = 'ν = ' + fmt(nu, 1);
      var x = 490, W = 180, s = [(1 - p0) / 2, p0, (1 - p0) / 2];
      s.forEach(function (v, j) { set(el.o[j], { x: x, width: W * v }); x += W * v; });
      el.ot.textContent = p0 > 0.16 ? Math.round(100 * p0) + '% ties' : '';
      el.pk.textContent = pk > 0.01 ? 'peaks at ξ = ±' + fmt(pk, 2) : 'peak at ξ = 0';
    }
    run({ id: 'fig-ties', T: 16, START: [0, 4, 8, 12], REST: 15.5, build: build, draw: draw });
  })();

  /* ------------------------------------------------------------------ Result bars (grow once on scroll) */
  function bars(id, o) {
    var svg = doc.getElementById(id);
    if (!svg) return;
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    var W = 680, H = o.H || 250, x0 = 56, x1 = W - 10, y0 = H - 46, y1 = o.notes ? 70 : 44;
    set(svg, { viewBox: '0 0 ' + W + ' ' + H });
    function Y(v) { return mix(y0, y1, (v - o.min) / (o.max - o.min)); }
    o.ticks.forEach(function (v) {
      mk(svg, 'line', { x1: x0, x2: x1, y1: Y(v), y2: Y(v), 'class': v === o.base ? 'f-axis' : 'f-grid' });
      mk(svg, 'text', { x: x0 - 8, y: Y(v) + 5, 'class': 'f-s f-mute', 'text-anchor': 'end' }, String(v).replace('-', '−'));
    });
    if (o.shade) mk(svg, 'rect', { x: mix(x0, x1, o.shade[0]), y: y1 - 14, width: (x1 - x0) * (o.shade[1] - o.shade[0]), height: y0 - y1 + 28, 'class': 'f-shade' });
    var gw = (x1 - x0) / o.groups.length, n = o.series.length, bw = Math.min(46, gw * 0.8 / n), rects = [];
    o.groups.forEach(function (G, i) {
      var cx = x0 + gw * (i + 0.5);
      G.label.forEach(function (s, k) { mk(svg, 'text', { x: cx, y: y0 + 20 + 17 * k, 'class': k ? 'f-s f-mute' : 'f-t', 'text-anchor': 'middle' }, s); });
      G.v.forEach(function (v, j) {
        var x = cx + (j - (n - 1) / 2) * (bw + 4) - bw / 2;
        var r = mk(svg, 'rect', { x: x, width: bw, 'class': o.series[j].cls });
        var lab = mk(svg, 'text', { x: x + bw / 2, 'class': 'f-s' + (G.star && G.star[j] ? ' f-bold' : ''), 'text-anchor': 'middle' }, o.fmt(v) + (G.star && G.star[j] ? '*' : ''));
        rects.push({ r: r, lab: lab, v: v });
      });
    });
    var lx = x0;
    o.series.forEach(function (s) {
      mk(svg, 'rect', { x: lx, y: 8, width: 14, height: 14, 'class': s.cls });
      var tx = mk(svg, 'text', { x: lx + 20, y: 20, 'class': 'f-s' }, s.name);
      lx += 34 + s.name.length * 7.4;
    });
    (o.notes || []).forEach(function (nn) { mk(svg, 'text', { x: mix(x0, x1, nn[0]), y: y1 - 22, 'class': 'f-s ' + (nn[2] || 'f-mute'), 'text-anchor': 'middle' }, nn[1]); });
    function show(u) {
      rects.forEach(function (q) {
        var v = mix(o.base, q.v, u), a = Y(Math.max(v, o.base)), b = Y(Math.min(v, o.base));
        set(q.r, { y: a, height: Math.max(0, b - a) });
        set(q.lab, { y: q.v >= o.base ? a - 6 : b + 16, opacity: u > 0.9 ? 1 : 0 });
      });
    }
    if (reduced || !('IntersectionObserver' in window)) { show(1); return; }
    show(0);
    var done = false;
    function grow() { var s = null; (function step(now) { if (s === null) s = now; var u = ease((now - s) / 700); show(u); if (u < 1) requestAnimationFrame(step); })(performance.now()); }
    if (o.now) { grow(); return; }
    new IntersectionObserver(function (es) {
      if (done || !es[es.length - 1].isIntersecting) return;
      done = true;
      var s = null;
      (function step(now) { if (s === null) s = now; var u = ease((now - s) / 900); show(u); if (u < 1) requestAnimationFrame(step); })(performance.now());
    }, { threshold: 0.4 }).observe(svg);
  }
  // Accuracy (%) of the three allocation methods at T = 4,000, 20 seeds. Qwen: paper Tables 1 and 5 (primary study).
  // Mistral and Llama: the same three methods in the records of the multi-encoder study (results/allocation/broad/T4000,
  // tilt 0.8); these means are computed from the released records and are not printed in the paper.
  var ENC = {
    qwen: [{ label: ['SHP'], v: [64.99, 67.87, 68.34] }, { label: ['UltraFeedback'], v: [67.94, 70.13, 70.16] }, { label: ['HH-RLHF'], v: [57.61, 58.90, 58.94] }],
    mistral: [{ label: ['SHP'], v: [66.25, 67.92, 68.22] }, { label: ['UltraFeedback'], v: [66.20, 69.10, 69.26] }, { label: ['HH-RLHF'], v: [58.74, 60.00, 60.10] }],
    llama: [{ label: ['SHP'], v: [66.25, 68.10, 68.38] }, { label: ['HH-RLHF'], v: [57.32, 58.44, 58.55] }]
  };
  function encBars(key, now) {
    bars('bars-sources', {
      min: 50, max: 73, base: 50, ticks: [50, 55, 60, 65, 70], fmt: function (v) { return v.toFixed(1); }, now: now,
      series: [{ name: 'Pool-IW', cls: 'f-B' }, { name: 'Opt-IW (ours)', cls: 'f-ours' }, { name: 'Count matching', cls: 'f-dark' }],
      groups: ENC[key]
    });
  }
  encBars('qwen', false);
  Array.prototype.forEach.call(doc.querySelectorAll('[data-enc]'), function (b) {
    b.onclick = function () {
      Array.prototype.forEach.call(doc.querySelectorAll('[data-enc]'), function (c) { c.setAttribute('aria-pressed', String(c === b)); });
      encBars(b.getAttribute('data-enc'), true);
      var n = doc.getElementById('enc-note');
      if (n) n.hidden = b.getAttribute('data-enc') === 'qwen';
    };
  });
  // Paper Table 2, written as zero-margin selection minus the alternative (rows 3 and 4 sign-flipped).
  bars('bars-ties', {
    min: -0.6, max: 1.0, base: 0, ticks: [-0.5, 0, 0.5, 1], H: 270, shade: [0.5, 1],
    fmt: function (v) { return (v > 0 ? '+' : '−') + Math.abs(v).toFixed(2); },
    series: [{ name: '2,000 labels', cls: 'f-B' }, { name: '10,000 labels', cls: 'f-dark' }],
    notes: [[0.25, 'few ties (ν̂ < 3)'], [0.75, 'many ties (ν̂ > 3)', 'f-greenT']],
    groups: [{ label: ['Arena votes', 'ν̂ = 2.04'], v: [0.68, 0.31], star: [1, 1] },
             { label: ['UF / Flan', 'ν̂ = 2.23'], v: [0.63, 0.57], star: [1, 1] },
             { label: ['UF truthfulness', 'ν̂ = 3.30'], v: [-0.33, 0.25], star: [1, 0] },
             { label: ['UF / UltraChat', 'ν̂ = 5.33'], v: [0.28, 0.76], star: [0, 1] }]
  });

})();

/* ?frames=fig-mix:9.8,fig-ties:10 shows fixed frames (used for screenshots and tests). */
(function () {
  var m = /[?&]frames=([^&]+)/.exec(window.location.search);
  if (!m || !window.__anims) return;
  decodeURIComponent(m[1]).split(',').forEach(function (p) {
    var kv = p.split(':');
    if (window.__anims[kv[0]]) window.__anims[kv[0]](Number(kv[1]));
  });
})();
