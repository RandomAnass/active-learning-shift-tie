/* Page behaviour: math typesetting, film chapters, topic clips, tables, contents, and the figures.
   All formulas come from math.js (shared with tests/check_math.js). No framework, no build step. */
(function () {
  'use strict';
  var M = window.APLMath;
  var doc = document;
  function $(id) { return doc.getElementById(id); }
  function each(sel, fn) { Array.prototype.forEach.call(doc.querySelectorAll(sel), fn); }
  var MINUS = '−';
  function fmt(x, d) { var s = Math.abs(x).toFixed(d); return (x < 0 && Number(s) !== 0 ? MINUS : '') + s; }
  function pct(x, d) { return fmt(100 * x, d || 0) + '%'; }
  function sig(x, n) { // compact number with n significant digits
    if (!isFinite(x)) return '∞';
    if (x === 0) return '0';
    var a = Math.abs(x);
    if (a >= 1e4 || a < 1e-3) { var e = Math.floor(Math.log10(a)), m = x / Math.pow(10, e); return m.toFixed(n - 1) + '×10' + sup(e); }
    var d = Math.max(0, n - 1 - Math.floor(Math.log10(a)));
    return fmt(x, d);
  }
  function sup(e) { var map = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' }; return String(e).split('').map(function (c) { return map[c]; }).join(''); }
  var reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ------------------------------------------------------------ film: chapter buttons
  (function () {
    var v = $('main-film'), box = $('chapters'); if (!v || !box) return;
    var btns = Array.prototype.slice.call(box.querySelectorAll('button[data-t]'));
    function seek(t) {
      function go() { v.currentTime = t; var p = v.play(); if (p && p.catch) p.catch(function () {}); }
      if (v.readyState >= 1) go();
      else { v.preload = 'metadata'; v.addEventListener('loadedmetadata', go, { once: true }); v.load(); }
    }
    btns.forEach(function (b) { b.addEventListener('click', function () { seek(+b.getAttribute('data-t')); }); });
    v.addEventListener('timeupdate', function () {
      var t = v.currentTime, cur = 0;
      btns.forEach(function (b, i) { if (t + 0.25 >= +b.getAttribute('data-t')) cur = i; });
      btns.forEach(function (b, i) { b.classList.toggle('on', i === cur); });
    });
  })();

  // ------------------------------------------------------------ topic clips: the video element is created on first opening
  each('details.clip[data-video]', function (d) {
    d.addEventListener('toggle', function () {
      if (!d.open || d.querySelector('video, .clip-missing')) return;
      var name = d.getAttribute('data-video'), title = d.querySelector('.ct').textContent;
      var v = doc.createElement('video');
      v.controls = true; v.preload = 'metadata'; v.setAttribute('playsinline', '');
      v.poster = 'media/' + name + '.jpg'; v.setAttribute('aria-label', 'Clip: ' + title);
      var src = doc.createElement('source'); src.src = 'media/' + name + '.mp4'; src.type = 'video/mp4';
      var tr = doc.createElement('track'); tr.kind = 'captions'; tr.srclang = 'en'; tr.label = 'English'; tr.src = 'media/' + name + '.vtt';
      v.appendChild(src); v.appendChild(tr);
      src.addEventListener('error', function () {
        var m = doc.createElement('p'); m.className = 'clip-missing'; m.textContent = 'Clip not available.';
        if (v.parentNode) v.parentNode.replaceChild(m, v);
      });
      d.appendChild(v);
    });
  });

  // ------------------------------------------------------------ result tables: sign, colour and star from data-v
  each('td[data-v]', function (td) {
    var v = td.getAttribute('data-v'), star = v.slice(-1) === '*', num = star ? v.slice(0, -1) : v;
    td.textContent = num;
    if (star) { var s = doc.createElement('span'); s.className = 'star'; s.textContent = '*'; s.setAttribute('aria-hidden', 'true'); td.appendChild(s);
      var sr = doc.createElement('span'); sr.className = 'sr-only'; sr.textContent = ' (significant)'; td.appendChild(sr); td.classList.add('sig'); }
    td.classList.add(num.charAt(0) === '+' ? 'pos' : 'neg');
  });
  // a table wider than the screen fades at its right edge until scrolled to the end
  each('.tablewrap', function (w) {
    function upd() { w.classList.toggle('more', w.scrollLeft + w.clientWidth < w.scrollWidth - 2); }
    w.addEventListener('scroll', upd, { passive: true }); window.addEventListener('resize', upd); window.addEventListener('load', upd); upd();
  });

  // ------------------------------------------------------------ contents highlighting
  (function () {
    var links = doc.querySelectorAll('.toc a'); if (!links.length || !('IntersectionObserver' in window)) return;
    var map = {}; Array.prototype.forEach.call(links, function (a) { map[a.getAttribute('href').slice(1)] = a; });
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting && map[e.target.id]) {
          Array.prototype.forEach.call(links, function (a) { a.classList.remove('active'); a.removeAttribute('aria-current'); });
          map[e.target.id].classList.add('active'); map[e.target.id].setAttribute('aria-current', 'true');
        }
      });
    }, { rootMargin: '-35% 0px -60% 0px' });
    Object.keys(map).forEach(function (id) { var el = $(id); if (el) io.observe(el); });
  })();

  // ------------------------------------------------------------ BibTeX copy
  (function () {
    var b = $('copy-bib'); if (!b) return;
    b.addEventListener('click', function () {
      var text = $('bibtex').textContent, msg = $('copy-msg');
      function done(ok) { msg.textContent = ok ? 'Copied.' : 'Select the text above and copy it.'; }
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(function () { done(true); }, function () { done(false); });
      else {
        var r = doc.createRange(); r.selectNodeContents($('bibtex')); var s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
        try { done(doc.execCommand('copy')); } catch (e) { done(false); }
      }
    });
  })();

  // ------------------------------------------------------------ SVG helpers
  var redraws = [];
  function register(fn) { redraws.push(fn); fn(); }
  var rt = 0, lastW = window.innerWidth;
  window.addEventListener('resize', function () {
    if (window.innerWidth === lastW) return; lastW = window.innerWidth;
    clearTimeout(rt); rt = setTimeout(function () { redraws.forEach(function (f) { f(); }); }, 120);
  });
  var NS = 'http://www.w3.org/2000/svg';
  function el(tag, attrs, parent, text) {
    var e = doc.createElementNS(NS, tag);
    for (var k in attrs) if (attrs[k] !== undefined && attrs[k] !== null) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function clear(svg) { Array.prototype.slice.call(svg.childNodes).forEach(function (c) { if (c.nodeName !== "desc") svg.removeChild(c); }); }
  function linmap(d0, d1, r0, r1) { return function (x) { return r0 + (x - d0) / (d1 - d0) * (r1 - r0); }; }
  // A frame: returns scales and a clipped group for data marks.
  var clipId = 0;
  function frame(svg, o) {
    clear(svg);
    if (!svg._baseH) svg._baseH = svg.viewBox.baseVal.height;
    var cw = Math.round(svg.getBoundingClientRect().width) || 640;
    var W = Math.max(280, cw), H = svg._baseH;
    svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
    var m = o.margin || { l: 50, r: 14, t: 12, b: 36 };
    var X = linmap(o.x[0], o.x[1], m.l, W - m.r), Y = linmap(o.y[0], o.y[1], H - m.b, m.t);
    var g = el('g', {}, svg);
    (o.yt || []).forEach(function (t) { el('line', { x1: m.l, x2: W - m.r, y1: Y(t[0]), y2: Y(t[0]), 'class': 'grid' }, g); el('text', { x: m.l - 6, y: Y(t[0]) + 4, 'text-anchor': 'end' }, g, t[1]); });
    (o.xt || []).forEach(function (t) { el('line', { x1: X(t[0]), x2: X(t[0]), y1: H - m.b, y2: H - m.b + 4, 'class': 'axis' }, g); el('text', { x: X(t[0]), y: H - m.b + 17, 'text-anchor': 'middle' }, g, t[1]); });
    el('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, 'class': 'axis' }, g);
    if (o.xlabel) el('text', { x: (m.l + W - m.r) / 2, y: H - 4, 'text-anchor': 'middle', 'class': 'lab' }, g, o.xlabel);
    if (o.ylabel) el('text', { x: 16, y: (m.t + H - m.b) / 2, 'text-anchor': 'middle', 'class': 'lab', transform: 'rotate(-90 16 ' + (m.t + H - m.b) / 2 + ')' }, g, o.ylabel);
    var id = 'clip' + (++clipId);
    var defs = el('defs', {}, svg), cp = el('clipPath', { id: id }, defs);
    el('rect', { x: m.l, y: m.t - 2, width: W - m.l - m.r, height: H - m.t - m.b + 2 }, cp);
    var data = el('g', { 'clip-path': 'url(#' + id + ')' }, svg);
    var top = el('g', {}, svg);
    return { X: X, Y: Y, W: W, H: H, m: m, data: data, top: top, svg: svg };
  }
  function curve(f, fn, x0, x1, n, cls, parent) {
    var d = '', i, x, y;
    for (i = 0; i <= n; i++) { x = x0 + (x1 - x0) * i / n; y = fn(x); if (!isFinite(y)) continue; d += (d ? 'L' : 'M') + f.X(x).toFixed(2) + ',' + Math.max(-1e4, Math.min(1e4, f.Y(y))).toFixed(2); }
    return el('path', { d: d, 'class': 'ln ' + (cls || '') }, parent || f.data);
  }
  function dot(f, x, y, cls, r, parent) { return el('circle', { cx: f.X(x), cy: f.Y(y), r: r || 5, 'class': cls + ' ring' }, parent || f.top); }
  function ticks(a, b, step, d) { var out = []; for (var v = a; v <= b + 1e-9; v += step) out.push([v, fmt(v, d)]); return out; }

  // ------------------------------------------------------------ Figure 1 (teaser)
  (function () {
    var sa = $('teaser-a'), sb = $('teaser-b'); if (!sa || !sb) return;
    var mg = { l: 46, r: 12, t: 12, b: 38 };
    register(function () {
      // (a) target of the unweighted pooled fit against the labeled share, two-source instance, q = (1/2, 1/2)
      var f = frame(sa, { x: [0, 1], y: [-0.05, 1.12], yt: [[0, '0'], [0.5, '0.5'], [0.8, '0.8'], [1, '1']], xt: ticks(0, 1, 0.25, 2).map(function (t) { return [t[0], Math.round(100 * t[0]) + '%']; }), margin: mg, xlabel: 'share of labels from source 1, m₁', ylabel: 'target θₘ' });
      el('line', { x1: f.X(0), x2: f.X(1), y1: f.Y(0.8), y2: f.Y(0.8), 'class': 'ln thin c-dep dash' }, f.data);
      el('text', { x: f.X(0.02), y: f.Y(0.8) - 7, 'class': 'lab' }, f.top, 'deployment target 0.8');
      curve(f, function (m) { return M.sources(m, 0.5, 100).thM; }, 0, 1, 200, 'c-fit');
      dot(f, 0.5, 0.8, 'f-dep', 5);
      el('text', { x: f.X(0.5) + 9, y: f.Y(0.8) + 17, 'class': 'lab-b' }, f.top, 'm = q');
      // fit at 80% from source 1: centre theta_m and +-2 standard deviations at T = 100
      var r = M.sources(0.8, 0.5, 100), c = r.thM, sd = Math.sqrt(r.varU), x = f.X(0.8);
      el('line', { x1: x, x2: x, y1: f.Y(c - 2 * sd), y2: f.Y(c + 2 * sd), 'class': 'ln c-s1' }, f.top);
      [c - 2 * sd, c + 2 * sd].forEach(function (y) { el('line', { x1: x - 5, x2: x + 5, y1: f.Y(y), y2: f.Y(y), 'class': 'ln thin c-s1' }, f.top); });
      dot(f, 0.8, c, 'f-fit', 4);
      el('text', { x: x - 10, y: f.Y(c + 0.06), 'text-anchor': 'end', 'class': 'lab-b' }, f.top, 'm₁ = 80%: θₘ = ' + c.toFixed(3));

      // (b) Rao-Kupper information for several tie parameters
      var g = frame(sb, { x: [-4, 4], y: [0, 0.3], yt: [[0, '0'], [0.1, '0.1'], [0.2, '0.2'], [0.3, '0.3']], xt: ticks(-4, 4, 2, 0), margin: mg, xlabel: 'reward margin ξ', ylabel: 'information' });
      [[1, 'c-ref thin'], [2, 'c-fit thin'], [3, 'c-dep'], [6, 'c-s1'], [10, 'c-s2']].forEach(function (c) {
        var nu = c[0], pk = M.peak(nu);
        curve(g, function (x) { return M.lambda(x, nu); }, -4, 4, 240, c[1]);
        [pk, -pk].forEach(function (x, k) { if (k && pk === 0) return; dot(g, x, M.lambda(x, nu), c[1].replace('c-', 'f-').replace(' thin', ''), 3.6); });
      });
    });
  })();

  (function () {
    var svg = $('plot-shared'), s = $('sh-s'); if (!svg || !s) return;
    function draw() {
      var share = s.value / 100, ps = M.sharedTarget(share, 0.8, 0.2);
      var f = frame(svg, { x: [0, 1], y: [0.45, 1.3], yt: [[0.5, '0.5'], [0.75, '0.75'], [1, '1.0'], [1.25, '1.25']], xt: ticks(0, 1, 0.2, 1), xlabel: 'predicted probability that the first response is preferred', ylabel: 'expected log loss' });
      function L(pp) { return function (p) { return -(pp * Math.log(p) + (1 - pp) * Math.log(1 - p)); }; }
      curve(f, L(0.32), 0.01, 0.99, 200, 'c-dep dash thin');
      curve(f, L(ps), 0.01, 0.99, 200, 'c-fit');
      el('line', { x1: f.X(ps), x2: f.X(ps), y1: f.Y(0.45), y2: f.Y(L(ps)(ps)), 'class': 'probe' }, f.top);
      dot(f, ps, L(ps)(ps), 'f-fit');
      el('text', { x: f.X(ps), y: f.Y(L(ps)(ps)) - 12, 'text-anchor': 'middle', 'class': 'lab-b' }, f.top, 'fit: ' + ps.toFixed(2));
      el('text', { x: f.X(0.98), y: f.Y(0.45) - 8, 'text-anchor': 'end', 'class': 'lab' }, f.top, 'dashed: 20/80 deployment, best 0.32');
      $('sh-o').textContent = Math.round(100 * share) + '%';
      $('sh-read').textContent = 'Target with ' + Math.round(100 * share) + '% general-task labels: ' + ps.toFixed(2) +
        '. Deployment optimum for a 20/80 population: 0.32' + (Math.abs(ps - 0.32) < 0.005 ? ' (equal).' : '; the offset does not shrink with more labels.');
    }
    s.addEventListener('input', draw); register(draw);
  })();

  // ------------------------------------------------------------ Figure 5: source allocation
  (function () {
    var aim = $('plot-aim'), risk = $('plot-risk'); if (!aim || !risk) return;
    var st = { m: 0.5, q: 0.5, T: 100, w: false }, hoverM = null;
    var sm = $('a-m'), sq = $('a-q'), sT = $('a-T');
    var Tmin = 5, Tmax = 10000, LR = Math.log10(Tmax / Tmin);
    function T2v(T) { return Math.round(1000 * Math.log10(T / Tmin) / LR); }
    function v2T(v) { var T = Tmin * Math.pow(10, v / 1000 * LR); return T < 100 ? Math.round(T) : T < 1000 ? Math.round(T / 10) * 10 : Math.round(T / 100) * 100; }
    // fixed normal quantiles, so the cloud does not flicker
    var Z = [], JIT = [];
    (function () { var n = 41, seed = 11; for (var i = 0; i < n; i++) { var p = (i + 0.5) / n; Z.push(probit(p)); seed = (seed * 16807) % 2147483647; JIT.push(seed / 2147483647); } })();
    function probit(p) { // Acklam's rational approximation
      var a = [-39.6968302866538, 220.946098424521, -275.928510446969, 138.357751867269, -30.6647980661472, 2.50662827745924],
        b = [-54.4760987982241, 161.585836858041, -155.698979859887, 66.8013118877197, -13.2806815528857],
        c = [-0.00778489400243029, -0.322396458041136, -2.40075827716184, -2.54973253934373, 4.37466414146497, 2.93816398269878],
        d = [0.00778469570904146, 0.32246712907004, 2.445134137143, 3.75440866190742], q, r;
      if (p < 0.02425) { q = Math.sqrt(-2 * Math.log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
      if (p > 1 - 0.02425) return -probit(1 - p);
      q = p - 0.5; r = q * q;
      return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
    }

    function draw() {
      var r = M.sources(st.m, st.q, st.T), best = M.bestUnweighted(st.q, st.T), S = M.INSTANCE;
      var center = st.w ? r.thQ : r.thM, sd = Math.sqrt(st.w ? r.varW : r.varU);
      // --- aim panel
      var fa = frame(aim, { x: [-0.3, 1.3], y: [0, 1], xt: ticks(0, 1.2, 0.2, 1), margin: { l: 14, r: 14, t: 26, b: 34 }, xlabel: 'reward parameter θ' });
      var base = fa.Y(0);
      [[S.th1, 'c-s1', 'f-s1', 'source 1'], [S.th2, 'c-s2', 'f-s2', 'source 2']].forEach(function (s) {
        el('line', { x1: fa.X(s[0]), x2: fa.X(s[0]), y1: base, y2: fa.Y(0.92), 'class': 'ln thin ' + s[1] }, fa.data);
        el('text', { x: fa.X(s[0]), y: fa.Y(0.92) - 6, 'text-anchor': 'middle', 'class': 'lab' }, fa.top, s[3]);
      });
      // estimator cloud: bell (peak normalised) and quantile dots
      var bell = '', i, x;
      for (i = 0; i <= 160; i++) { var z = -3.5 + 7 * i / 160; x = center + sd * z; bell += (i ? 'L' : 'M') + fa.X(x).toFixed(2) + ',' + fa.Y(0.62 * Math.exp(-0.5 * z * z)).toFixed(2); }
      el('path', { d: bell + 'L' + fa.X(center + 3.5 * sd) + ',' + base + 'L' + fa.X(center - 3.5 * sd) + ',' + base + 'Z', 'class': 'f-fit band' }, fa.data);
      el('path', { d: bell, 'class': 'ln c-fit' }, fa.data);
      for (i = 0; i < Z.length; i++) el('circle', { cx: fa.X(center + sd * Z[i]), cy: fa.Y(0.06 + 0.22 * JIT[i]), r: 2.6, 'class': 'f-fit' }, fa.data);
      // deployment target
      el('line', { x1: fa.X(r.thQ), x2: fa.X(r.thQ), y1: base, y2: fa.Y(0.82), 'class': 'ln c-dep dash' }, fa.data);
      var dl = r.thQ > 0.5 ? 'end' : 'start';
      el('text', { x: fa.X(r.thQ) + (dl === 'start' ? 6 : -6), y: fa.Y(0.8) + 4, 'text-anchor': dl, 'class': 'lab-b' }, fa.top, (fa.W < 520 ? 'target ' : 'deployment target ') + r.thQ.toFixed(2));
      var flab = 'mean of fits ' + center.toFixed(3), fw = 7 * flab.length, off = Math.min(0.5, 2.2 * sd) * (fa.X(1) - fa.X(0)) + 8;
      var right = center > r.thQ + 1e-9;
      if (right && fa.X(center) + off + fw > fa.W - fa.m.r) right = false;
      if (!right && fa.X(center) - off - fw < fa.m.l) right = true;
      el('text', { x: fa.X(center) + (right ? off : -off), y: fa.Y(0.42), 'text-anchor': right ? 'start' : 'end', 'class': 'lab' }, fa.top, flab);

      // --- risk panel
      var R0 = M.sources(st.q, st.q, st.T).riskU, ymax = 3 * R0;
      var ex = Math.floor(Math.log10(ymax)), unit = ex < -1 ? Math.pow(10, ex) : 1;
      function tk(v) { return v === 0 ? '0' : sig(v / unit, 2); }
      var yt = [[0, '0'], [ymax / 3, tk(ymax / 3)], [2 * ymax / 3, tk(2 * ymax / 3)], [ymax, tk(ymax)]];
      var fr = frame(risk, { x: [0, 1], y: [0, ymax], yt: yt, xt: ticks(0, 1, 0.2, 1).map(function (t) { return [t[0], Math.round(100 * t[0]) + '%']; }), margin: { l: 62, r: 14, t: 14, b: 38 },
        xlabel: 'share of labels from source 1, m₁', ylabel: 'extra deployment loss' + (unit === 1 ? '' : ' (×10' + sup(ex) + ')') });
      function g(k) { return function (m) { return M.sources(m, st.q, st.T)[k]; }; }
      var faint = st.w ? ' thin' : '';
      curve(fr, g('placement'), 0.01, 0.99, 240, 'c-fit dash thin');
      curve(fr, g('estimation'), 0.01, 0.99, 240, 'c-fit dot2 thin');
      curve(fr, g('riskU'), 0.01, 0.99, 240, 'c-fit' + faint);
      curve(fr, g('riskW'), 0.01, 0.99, 240, 'c-dep' + (st.w ? '' : ' thin'));
      el('line', { x1: fr.X(st.q), x2: fr.X(st.q), y1: fr.Y(0), y2: fr.Y(ymax), 'class': 'ln thin c-dep dot2' }, fr.data);
      el('text', { x: fr.X(st.q) + 4, y: fr.Y(ymax) + 12, 'class': 'lab' }, fr.top, 'm = q');
      // current choice
      el('line', { x1: fr.X(st.m), x2: fr.X(st.m), y1: fr.Y(0), y2: fr.Y(ymax), 'class': 'probe' }, fr.data);
      var cur = st.w ? r.riskW : r.riskU;
      if (cur <= ymax) dot(fr, st.m, cur, st.w ? 'f-dep' : 'f-fit', 4);
      // best unweighted (circle) and square-root rule (diamond)
      if (best.risk <= ymax) el('circle', { cx: fr.X(best.m1), cy: fr.Y(best.risk), r: 7, 'class': 'ln c-fit', fill: 'none', 'stroke-width': 2.5 }, fr.top);
      var dx = fr.X(r.mIW), dy = fr.Y(r.riskIWstar);
      el('path', { d: 'M' + dx + ',' + (dy - 8) + 'L' + (dx + 8) + ',' + dy + 'L' + dx + ',' + (dy + 8) + 'L' + (dx - 8) + ',' + dy + 'Z', 'class': 'ln c-dep', fill: 'none', 'stroke-width': 2.5 }, fr.top);
      if (hoverM !== null) {
        var h = M.sources(hoverM, st.q, st.T);
        el('line', { x1: fr.X(hoverM), x2: fr.X(hoverM), y1: fr.Y(0), y2: fr.Y(ymax), 'class': 'grid' }, fr.top);
        var tx = fr.X(hoverM) + (hoverM < 0.6 ? 10 : -10), anc = hoverM < 0.6 ? 'start' : 'end';
        var bg = el('rect', { x: 0, y: 0, width: 0, height: 0, rx: 6, fill: 'var(--bg)', stroke: 'var(--line)' }, fr.top);
        var t = el('text', { x: tx, y: fr.Y(ymax) + 30, 'text-anchor': anc, 'class': 'lab' }, fr.top);
        [['m₁ = ' + Math.round(100 * hoverM) + '%', 'lab-b'], ['unweighted: ' + sig(h.riskU, 3), ''], ['  placement ' + sig(h.placement, 3) + ', estimation ' + sig(h.estimation, 3), ''], ['exact weights: ' + sig(h.riskW, 3), '']].forEach(function (row, k) {
          el('tspan', { x: tx, dy: k ? 16 : 0, 'class': row[1] }, t, row[0]);
        });
        try { var bb = t.getBBox(); bg.setAttribute('x', bb.x - 6); bg.setAttribute('y', bb.y - 4); bg.setAttribute('width', bb.width + 12); bg.setAttribute('height', bb.height + 8); } catch (e) { /* not rendered */ }
      }

      // --- controls and readout
      $('a-m-o').textContent = Math.round(100 * st.m) + '%';
      $('a-q-o').textContent = Math.round(100 * st.q) + '%';
      $('a-T-o').textContent = st.T.toLocaleString('en-US');
      sm.setAttribute('aria-valuetext', Math.round(100 * st.m) + ' percent from source 1');
      sq.setAttribute('aria-valuetext', Math.round(100 * st.q) + ' percent of deployment from source 1');
      sT.setAttribute('aria-valuetext', st.T + ' labels');
      $('a-w0').setAttribute('aria-pressed', String(!st.w)); $('a-w1').setAttribute('aria-pressed', String(st.w));
      var cells = [['Target of the fit', center.toFixed(3)]];
      if (st.w) {
        cells.push(['Placement error', '0'], ['Estimation error', sig(r.riskW, 3)], ['Total excess risk', sig(r.riskW, 3)],
          ['ESS fraction', pct(r.essFrac, 0)], ['Largest weight', r.wMax.toFixed(2) + '×']);
      } else {
        cells.push(['Placement error', sig(r.placement, 3)], ['Estimation error', sig(r.estimation, 3)], ['Total excess risk', sig(r.riskU, 3)],
          ['Placement share', pct(r.placement / r.riskU, 0)]);
      }
      var winner = best.risk < r.riskIWstar ? 'the best unweighted allocation (' + pct(best.m1) + ' from source 1) has lower risk than' : 'the square-root rule with weights (' + pct(r.mIW) + ' from source 1) has lower risk than';
      var note = (st.w ? 'Exact weights: the target equals the deployment target for every allocation; the cost is variance.' :
        (Math.abs(st.m - st.q) < 0.005 ? 'Labeled mixture equals deployment: no placement error.' : 'The target lies ' + Math.abs(r.thM - r.thQ).toFixed(3) + ' from the deployment target; additional labels reduce the variance but not this offset.')) +
        ' At T = ' + st.T.toLocaleString('en-US') + ', ' + winner + ' the alternative (' + sig(Math.min(best.risk, r.riskIWstar), 3) + ' against ' + sig(Math.max(best.risk, r.riskIWstar), 3) + ').';
      var html = cells.map(function (c) { return '<div class="cell"><div class="k">' + c[0] + '</div><div class="v">' + c[1] + '</div></div>'; }).join('');
      $('a-read').innerHTML = html + '<div class="cell note-cell">' + note + '</div>';
    }
    sm.addEventListener('input', function () { st.m = sm.value / 100; draw(); });
    sq.addEventListener('input', function () { st.q = sq.value / 100; draw(); });
    sT.addEventListener('input', function () { st.T = v2T(+sT.value); draw(); });
    function setM(v) { st.m = Math.min(0.98, Math.max(0.02, v)); sm.value = Math.round(100 * st.m); draw(); }
    function setT(T) { st.T = T; sT.value = T2v(T); draw(); }
    $('a-w0').addEventListener('click', function () { st.w = false; draw(); });
    $('a-w1').addEventListener('click', function () { st.w = true; draw(); });
    $('a-match').addEventListener('click', function () { setM(st.q); });
    $('a-best').addEventListener('click', function () { st.w = false; setM(M.bestUnweighted(st.q, st.T).m1); });
    $('a-sqrt').addEventListener('click', function () { st.w = true; setM(M.sources(0.5, st.q, st.T).mIW); });
    $('a-T10').addEventListener('click', function () { setT(10); });
    $('a-T100').addEventListener('click', function () { setT(100); });
    $('a-T10k').addEventListener('click', function () { setT(10000); });
    // direct manipulation on the risk plot: hover shows values, click or drag sets the mix
    function mAt(ev) { var pt = risk.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY; var p = pt.matrixTransform(risk.getScreenCTM().inverse()); var f = linmap(62, risk.viewBox.baseVal.width - 14, 0, 1); return Math.min(0.98, Math.max(0.02, f(p.x))); }
    risk.addEventListener('pointermove', function (ev) { hoverM = mAt(ev); if (ev.buttons & 1) st.m = hoverM, sm.value = Math.round(100 * st.m); draw(); });
    risk.addEventListener('pointerleave', function () { hoverM = null; draw(); });
    risk.addEventListener('pointerdown', function (ev) { if (ev.pointerType === 'mouse') { setM(mAt(ev)); } });
    risk.style.touchAction = 'pan-y';
    st.T = 100; sT.value = T2v(100);
    register(draw);
  })();

  // ------------------------------------------------------------ Figure 6: tie information
  (function () {
    var probs = $('plot-probs'), info = $('plot-info'); if (!probs || !info) return;
    var st = { nu: 2, mode: 0, J: 5, xi: 1, chip: -1 };
    var snu = $('b-nu'), sJ = $('b-J'), sxi = $('b-xi');
    var DATA = [
      { name: 'Arena-55k', nu: 2.04, text: function () { return 'Arena-55k votes, fitted ν = 2.04, below 3: Lemma 1 favors zero margin. Zero margin beat the off-center band by 0.68 (2,000 labels) and 0.31 (10,000) points, both significant.'; } },
      { name: 'UF / Flan-NIV2', nu: 2.23, text: function () { return 'UltraFeedback, Flan-NIV2 source, fitted ν = 2.23: Lemma 1 favors zero margin. It won by 0.63 and 0.57 points, both significant. Re-estimating ν from the selected labels reversed the 2,000-label contrast to −1.81.'; } },
      { name: 'Chess (history)', nu: 3.225, text: function () { return 'Grandmaster chess, draws as ties; history estimate from pre-2008 games ν = 3.225, just above 3 (peak ±' + M.peak(3.225).toFixed(2) + ', gain +' + (100 * (M.gainRatio(3.225) - 1)).toFixed(2) + '%). Peak selection improved over zero margin at some budgets but not over uniform sampling. J_crit ≈ ' + M.Jcrit(3.225).toFixed(1) + ' here; the history information exceeds it only at 2,000 labels, a fragile comparison.'; } },
      { name: 'UF truthfulness, adapted', nu: 3.295, text: function () { return 'UltraFeedback truthfulness on adapted features, fitted ν = 3.295 (95% interval 3.224 to 3.368): peak ±' + M.peak(3.295).toFixed(2) + ', only +' + (100 * (M.gainRatio(3.295) - 1)).toFixed(2) + '% information. Peak selection won by 0.33 points at 2,000 labels (significant) and lost by 0.25 at 10,000; the 2,000-label gain reverses with last-token instead of mean-pooled features (paper Sec. 7.2).'; } },
      { name: 'UF / UltraChat', nu: 5.33, text: function () { return 'UltraFeedback, UltraChat source, fitted ν = 5.33: peak ±' + M.peak(5.33).toFixed(2) + ', +' + (100 * (M.gainRatio(5.33) - 1)).toFixed(1) + '% for known ν. Zero margin was ahead by 0.28 points at 2,000 labels and by 0.76 at 10,000 (significant).'; } }
    ];
    var chipBox = $('b-chips'), chipBtns = [];
    DATA.forEach(function (d, i) {
      var b = doc.createElement('button'); b.type = 'button'; b.textContent = d.name + ' (' + (d.nu === 3.295 ? '3.30' : d.nu === 3.225 ? '3.225' : d.nu.toFixed(2)) + ')';
      b.setAttribute('aria-pressed', 'false');
      b.addEventListener('click', function () { st.chip = i; st.nu = d.nu; snu.value = Math.round(d.nu * 100); draw(); });
      chipBox.appendChild(b); chipBtns.push(b);
    });
    function activeFn() {
      var nu = st.nu;
      if (st.mode === 1 && nu > 1) return function (x) { return M.effInfo(x, nu); };
      if (st.mode === 2 && nu > 1) return function (x) { return M.lamJ(x, nu, st.J); };
      return function (x) { return M.lambda(x, nu); };
    }
    function bestOf(nu) {
      if (st.mode === 1 && nu > 1) return 0;
      if (st.mode === 2 && nu > 1) return M.argmaxLamJ(nu, st.J);
      return M.peak(nu);
    }
    function draw() {
      var nu = st.nu, xi = st.xi;
      // probabilities
      var fp = frame(probs, { x: [-5, 5], y: [0, 1], yt: [[0, '0'], [0.5, '0.5'], [1, '1']], xt: ticks(-4, 4, 2, 0), margin: { l: 44, r: 14, t: 10, b: 34 }, xlabel: 'reward margin ξ (first minus second)', ylabel: 'probability' });
      curve(fp, function (x) { return M.rk(x, nu).pP; }, -5, 5, 200, 'c-fit');
      curve(fp, function (x) { return M.rk(x, nu).pM; }, -5, 5, 200, 'c-s1');
      if (nu > 1) curve(fp, function (x) { return M.rk(x, nu).p0; }, -5, 5, 200, 'c-s2');
      el('line', { x1: fp.X(xi), x2: fp.X(xi), y1: fp.Y(0), y2: fp.Y(1), 'class': 'probe' }, fp.top);
      var r = M.rk(xi, nu);
      dot(fp, xi, r.pP, 'f-fit', 4); dot(fp, xi, r.pM, 'f-s1', 4); if (nu > 1) dot(fp, xi, r.p0, 'f-s2', 4);
      el('text', { x: fp.X(4.9), y: fp.Y(0.9), 'text-anchor': 'end', 'class': 'lab' }, fp.top, 'first preferred');
      el('text', { x: fp.X(-4.9), y: fp.Y(0.9), 'class': 'lab' }, fp.top, 'second preferred');
      if (nu > 1.05) el('text', { x: fp.X(0), y: fp.Y(r && M.rk(0, nu).p0) - 8, 'text-anchor': 'middle', 'class': 'lab' }, fp.top, 'tie');

      // information
      var fi = frame(info, { x: [-5, 5], y: [0, 0.33], yt: [[0, '0'], [0.1, '0.1'], [0.2, '0.2'], [0.3, '0.3']], xt: ticks(-4, 4, 2, 0), margin: { l: 44, r: 14, t: 12, b: 34 }, xlabel: 'reward margin ξ (0 = equally good)', ylabel: 'information' });
      curve(fi, function (x) { return M.lambda(x, 1); }, -5, 5, 200, 'c-ref thin');
      curve(fi, function (x) { return M.lambda(x, nu); }, -5, 5, 300, 'c-fit' + (st.mode ? ' thin' : ''));
      if (st.mode === 1 && nu > 1) curve(fi, function (x) { return M.effInfo(x, nu); }, -5, 5, 300, 'c-s1');
      if (st.mode === 2 && nu > 1) curve(fi, function (x) { return M.lamJ(x, nu, st.J); }, -5, 5, 300, 'c-s2');
      var fn = activeFn(), b = bestOf(nu), cls = st.mode === 1 ? 'f-s1' : st.mode === 2 ? 'f-s2' : 'f-fit';
      el('line', { x1: fi.X(xi), x2: fi.X(xi), y1: fi.Y(0), y2: fi.Y(0.33), 'class': 'probe' }, fi.top);
      [b, -b].forEach(function (p, k) { if (k && b === 0) return; dot(fi, p, fn(p), cls, 5.5); });
      var lbl = b === 0 ? 'best: zero margin' : 'best: ±' + b.toFixed(2);
      el('text', { x: fi.X(b) + 10, y: fi.Y(fn(b)) - 10, 'class': 'lab-b' }, fi.top, lbl);

      // controls
      $('b-nu-o').textContent = nu.toFixed(nu === 3.225 || nu === 3.295 ? 3 : 2);
      $('b-p0').textContent = pct(M.tieRateAtZero(nu), 1);
      $('b-xi-o').textContent = fmt(xi, 2);
      $('b-J-o').textContent = st.J.toFixed(1);
      snu.setAttribute('aria-valuetext', 'nu ' + nu.toFixed(2) + ', tie rate at zero margin ' + pct(M.tieRateAtZero(nu), 0));
      sxi.setAttribute('aria-valuetext', 'margin ' + xi.toFixed(2));
      ['b-m0', 'b-m1', 'b-m2'].forEach(function (id, i) { $(id).setAttribute('aria-pressed', String(st.mode === i)); });
      $('b-J-wrap').hidden = st.mode !== 2;
      chipBtns.forEach(function (bt, i) { bt.setAttribute('aria-pressed', String(i === st.chip)); });

      var gain = fn(b) / fn(0), jc = M.Jcrit(nu);
      var cells = [
        ['Best margin', b === 0 ? '0' : '±' + b.toFixed(2)],
        ['Gain over zero margin', b === 0 ? 'none' : '+' + (100 * (gain - 1)).toFixed(gain < 1.05 ? 2 : 1) + '%'],
        ['Tie probability at the best margin', nu > 1 ? pct(M.rk(b, nu).p0, 1) : '0%'],
        ['J_crit', nu > 3 ? jc.toFixed(2) : 'none: ν ≤ 3'],
        ['At the probe margin: first / tie / second', r.pP.toFixed(2) + ' / ' + r.p0.toFixed(2) + ' / ' + r.pM.toFixed(2), 'span2', 'sm']
      ];
      var note;
      if (st.chip >= 0 && Math.abs(DATA[st.chip].nu - nu) < 1e-9) note = DATA[st.chip].text();
      else if (st.mode === 1) note = nu > 1 ? 'With ν estimated from the same comparisons, the information has a single maximum at zero for every ν > 1.' : 'At ν = 1 there are no ties and no tie parameter to estimate.';
      else if (st.mode === 2) note = nu <= 3 ? 'For ν ≤ 3 the maximum is at zero for every J.' : (st.J > jc ? 'J = ' + st.J.toFixed(1) + ' exceeds J_crit = ' + jc.toFixed(2) + ': the maxima are off zero.' : 'J = ' + st.J.toFixed(1) + ' is below J_crit = ' + jc.toFixed(2) + ': the maximum is at zero.');
      else note = nu <= 3 ? 'Zero-margin tie probability at most 1/2: the information is maximal at zero margin.' : 'Zero-margin tie probability above 1/2: zero margin is a local minimum, and the maxima lie at ±' + b.toFixed(2) + ', where the tie probability is exactly 1/2.';
      $('b-read').innerHTML = cells.map(function (c) { return '<div class="cell ' + (c[2] || '') + '"><div class="k">' + c[0] + '</div><div class="v ' + (c[3] || '') + '">' + c[1] + '</div></div>'; }).join('') + '<div class="cell note-cell">' + note + '</div>';
    }
    snu.addEventListener('input', function () { st.nu = snu.value / 100; st.chip = -1; draw(); });
    sJ.addEventListener('input', function () { st.J = sJ.value / 10; draw(); });
    sxi.addEventListener('input', function () { st.xi = sxi.value / 100; draw(); });
    [0, 1, 2].forEach(function (i) { $('b-m' + i).addEventListener('click', function () { st.mode = i; draw(); }); });
    register(draw);
  })();

  // ------------------------------------------------------------ typeset mathematics (KaTeX, pinned CDN)
  if (typeof window.renderMathInElement !== 'function') { var kn = $('katex-note'); if (kn) kn.hidden = false; }
  else {
    window.renderMathInElement(doc.body, {
      delimiters: [{ left: '\\[', right: '\\]', display: true }, { left: '\\(', right: '\\)', display: false }],
      ignoredClasses: ['plot'], throwOnError: false
    });
  }
})();
