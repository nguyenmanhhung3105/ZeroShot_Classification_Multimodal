(function () {
  'use strict';
  var CASES = window.CASES || [];
  var RESULTS = window.RESULTS || {};
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
  var $ = function (id) { return document.getElementById(id); };
  var fmt = function (x) { return (x * 100).toFixed(1).replace('.', ',') + '%'; };
  var TASK_NAME = { '2way': '2-way', '6way': '6-way' };

  /* ---------- nút vào demo ---------- */
  var dl = $('demo-link');
  if (dl) {
    var u = (window.DEMO_URL || '').trim();
    if (/^(https:\/\/|\/(?!\/))/i.test(u)) { dl.href = u; dl.rel = 'noopener'; }
    else { dl.removeAttribute('href'); dl.setAttribute('aria-disabled', 'true'); dl.textContent = 'VLM Classifier (chưa mở)'; $('demo-note').hidden = false; }
  }

  /* ---------- case viewer ---------- */
  var viewer = $('viewer');
  if (viewer && CASES.length) {
    var imgs = [$('v-img-a'), $('v-img-b')];
    var titles = [$('v-title-a'), $('v-title-b')];
    var front = 0, task = '2way', idx = 0, timers = [];
    var segBtns = viewer.querySelectorAll('[data-task]');
    var thumbs = $('v-thumbs');

    CASES.forEach(function (c) { var p = new Image(); p.src = c.image; });

    function list() { return CASES.filter(function (c) { return c.task === task; }); }

    function clear() { timers.forEach(clearTimeout); timers = []; }
    function later(fn, ms) { timers.push(setTimeout(fn, ms)); }

    function buildBars(c) {
      var ul = $('v-bars');
      ul.textContent = '';
      var top = c.scores.indexOf(Math.max.apply(null, c.scores));
      c.labels.forEach(function (name, i) {
        var li = document.createElement('li');
        if (i === top) li.className = 'best';
        var n = document.createElement('span'); n.className = 'bn'; n.textContent = name;
        var v = document.createElement('span'); v.className = 'bv'; v.textContent = fmt(c.scores[i]);
        var t = document.createElement('span'); t.className = 'track';
        var f = document.createElement('span'); f.className = 'fill'; f.dataset.w = Math.round(c.scores[i] * 1000) / 10;
        t.appendChild(f); li.appendChild(n); li.appendChild(v); li.appendChild(t);
        ul.appendChild(li);
      });
    }
    function growBars() {
      Array.prototype.forEach.call($('v-bars').querySelectorAll('.fill'), function (f) { f.style.width = f.dataset.w + '%'; });
    }

    function setMatch(c) {
      var m = $('v-match');
      m.textContent = '';
      var same = c.predicted === c.reference;
      m.appendChild(document.createTextNode('Nhãn tham chiếu của bộ dữ liệu: '));
      var b = document.createElement('b'); if (!same) b.className = 'diff';
      b.textContent = c.reference + (same ? ' (khớp)' : ' (lệch)');
      m.appendChild(b);
    }

    function swapMedia(c, animate) {
      var next = 1 - front;
      imgs[next].src = c.image;
      imgs[next].alt = 'Ảnh của bài đăng mẫu ' + (idx + 1);
      imgs[next].width = c.w; imgs[next].height = c.h;
      titles[next].textContent = c.title;
      imgs[next].classList.add('on'); titles[next].classList.add('on');
      imgs[front].classList.remove('on'); titles[front].classList.remove('on');
      imgs[front].alt = ''; titles[front].setAttribute('aria-hidden', 'true'); titles[next].removeAttribute('aria-hidden');
      front = next;
    }

    function show(i, animate) {
      var L = list();
      idx = (i + L.length) % L.length;
      var c = L[idx];
      clear();
      $('v-count').textContent = 'Ca ' + (idx + 1) + '/' + L.length + ' · ' + TASK_NAME[task];
      Array.prototype.forEach.call(thumbs.children, function (b, k) { b.setAttribute('aria-pressed', k === idx ? 'true' : 'false'); });

      var animated = animate && !reduce.matches;
      if (!animated) {
        viewer.dataset.phase = '';
        swapMedia(c);
        $('v-label').textContent = c.predicted; setMatch(c); buildBars(c); growBars();
        return;
      }
      /* 1) ảnh + tiêu đề chuyển cùng nhịp, nhãn và điểm rút xuống  */
      viewer.dataset.phase = 'out';
      swapMedia(c);
      later(function () {
        /* 2) nhãn hiện trước */
        $('v-label').textContent = c.predicted; setMatch(c); buildBars(c);
        viewer.dataset.phase = 'label';
      }, 330);
      later(function () {
        /* 3) rồi tới điểm theo lớp */
        viewer.dataset.phase = '';
        requestAnimationFrame(function () { requestAnimationFrame(growBars); });
      }, 330 + 380);
    }

    function buildThumbs() {
      thumbs.textContent = '';
      list().forEach(function (c, k) {
        var b = document.createElement('button');
        b.type = 'button'; b.className = 'thumb'; b.setAttribute('aria-pressed', 'false');
        b.setAttribute('aria-label', 'Ca mẫu ' + (k + 1) + ': ' + c.title);
        var im = document.createElement('img'); im.src = c.image; im.alt = ''; im.width = 96; im.height = 96; im.loading = 'lazy';
        b.appendChild(im);
        b.addEventListener('click', function () { if (k !== idx) show(k, true); });
        thumbs.appendChild(b);
      });
    }

    Array.prototype.forEach.call(segBtns, function (b) {
      b.addEventListener('click', function () {
        if (b.dataset.task === task) return;
        task = b.dataset.task;
        Array.prototype.forEach.call(segBtns, function (x) { x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); });
        buildThumbs(); show(0, true);
      });
    });

    viewer.addEventListener('keydown', function (e) {
      if (e.target.closest('.thumbs') && (e.key === 'ArrowRight' || e.key === 'ArrowLeft')) {
        show(idx + (e.key === 'ArrowRight' ? 1 : -1), true);
        var t = thumbs.children[idx]; if (t) t.focus();
        e.preventDefault();
      }
    });

    buildThumbs();
    show(0, false);
  }

  /* ---------- results ---------- */
  var grid = $('res-grid');
  if (grid && RESULTS.test) {
    var split = 'test';
    var splitBtns = document.querySelectorAll('[data-split]');
    var TITLES = { '2way': '2-way · Real / Fake', '6way': '6-way · sáu lớp' };

    function metric(k, text, val, cls) {
      var d = document.createElement('div');
      var a = document.createElement('span'); a.className = 'k'; a.textContent = k;
      var t = document.createElement('span'); t.className = 'track';
      var f = document.createElement('span'); f.className = 'fill ' + cls; f.style.width = val + '%';
      t.appendChild(f);
      var v = document.createElement('span'); v.className = 'v'; v.textContent = text + '%';
      d.appendChild(a); d.appendChild(t); d.appendChild(v);
      return d;
    }

    function renderResults() {
      grid.textContent = '';
      ['2way', '6way'].forEach(function (tk) {
        var data = RESULTS[split] && RESULTS[split][tk];
        if (!data) return;
        var box = document.createElement('div'); box.className = 'res';
        var h = document.createElement('h3'); h.textContent = TITLES[tk];
        var s = document.createElement('p'); s.className = 'res-sub';
        s.textContent = 'Tập ' + split + ' · ' + data.samples.toLocaleString('vi-VN') + ' mẫu · 5 seed';
        box.appendChild(h); box.appendChild(s);
        data.rows.forEach(function (r) {
          var row = document.createElement('div'); row.className = 'res-row';
          var head = document.createElement('div'); head.className = 'res-row-h';
          var n = document.createElement('span'); n.className = 'res-name'; n.textContent = r.name;
          head.appendChild(n);
          var m = document.createElement('div'); m.className = 'res-m';
          m.appendChild(metric('Accuracy', r.acc, r.accv, 'acc'));
          m.appendChild(metric('Macro-F1', r.f1, r.f1v, 'f1'));
          row.appendChild(head); row.appendChild(m);
          box.appendChild(row);
        });
        grid.appendChild(box);
      });
    }

    Array.prototype.forEach.call(splitBtns, function (b) {
      b.addEventListener('click', function () {
        split = b.dataset.split;
        Array.prototype.forEach.call(splitBtns, function (x) { x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); });
        renderResults();
      });
    });
    renderResults();
  }
})();
