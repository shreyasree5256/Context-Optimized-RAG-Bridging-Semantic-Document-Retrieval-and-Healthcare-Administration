/* Sunrise FX: site-wide motion layer (GSAP + ScrollTrigger + SplitText + Lenis).
   Vanilla ports of React Bits / Framer Motion style effects, applied automatically
   to existing markup so no template needs per-element changes.
   Honors prefers-reduced-motion and fails safe (content is never left hidden). */
(function () {
  "use strict";
  var root = document.documentElement;
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var finePointer = window.matchMedia("(pointer: fine)").matches;

  function show() { root.classList.add("fx-ready"); }
  if (!window.gsap || reduce) { show(); return; }

  var gsap = window.gsap;
  if (window.ScrollTrigger) gsap.registerPlugin(window.ScrollTrigger);
  if (window.SplitText) gsap.registerPlugin(window.SplitText);
  var $$ = function (sel, ctx) { return Array.prototype.slice.call((ctx || document).querySelectorAll(sel)); };

  /* ---------- Aurora background + scroll progress bar ---------- */
  function decor() {
    var aurora = document.createElement("div");
    aurora.className = "fx-aurora";
    aurora.setAttribute("aria-hidden", "true");
    aurora.innerHTML = "<span></span><span></span><span></span>";
    document.body.prepend(aurora);
    $$(".fx-aurora span").forEach(function (b, i) {
      gsap.to(b, {
        xPercent: gsap.utils.random(-40, 40), yPercent: gsap.utils.random(-30, 30),
        scale: gsap.utils.random(0.8, 1.3), duration: gsap.utils.random(9, 15),
        repeat: -1, yoyo: true, ease: "sine.inOut", delay: i * 1.5
      });
    });
    var bar = document.createElement("div");
    bar.className = "fx-progress";
    document.body.appendChild(bar);
    var update = function () {
      var max = root.scrollHeight - window.innerHeight;
      bar.style.transform = "scaleX(" + (max > 0 ? window.scrollY / max : 0) + ")";
    };
    window.addEventListener("scroll", update, { passive: true });
    update();
  }

  /* ---------- Lenis smooth scroll (skips inner scroll panes) ---------- */
  function smoothScroll() {
    if (!window.Lenis || !finePointer) return;
    var lenis = new window.Lenis({
      duration: 0.9, smoothWheel: true,
      prevent: function (node) {
        for (var el = node; el && el !== document.body; el = el.parentElement) {
          if (el.tagName === "TEXTAREA" || el.tagName === "SELECT") return true;
          var oy = getComputedStyle(el).overflowY;
          if ((oy === "auto" || oy === "scroll") && el.scrollHeight > el.clientHeight) return true;
        }
        return false;
      }
    });
    if (window.ScrollTrigger) lenis.on("scroll", window.ScrollTrigger.update);
    gsap.ticker.add(function (t) { lenis.raf(t * 1000); });
    gsap.ticker.lagSmoothing(0);
    window.fxLenis = lenis;
  }

  /* ---------- Entrance: split-text headline + staggered blocks ---------- */
  function entrance() {
    var tl = gsap.timeline({ defaults: { ease: "expo.out" } });
    var h1 = null;
    var blocks = $$(".topbar, .header, .sidebar, .nav-item, .container, .panel, .card, .welcome, .subtitle, form, .stats-container > *, .admin-section, .table-container")
      .filter(function (el) { return el.getBoundingClientRect().top < window.innerHeight; })
      .filter(function (el) { return !el.closest(".fx-done") && !el.parentElement.closest(".card, .panel, form"); });
    blocks.forEach(function (el) { el.classList.add("fx-done"); });
    if (blocks.length) {
      tl.from(blocks, {
        y: 12, opacity: 0, duration: 0.45, stagger: 0.04, ease: "power2.out",
        clearProps: "transform,opacity"
      }, h1 ? "-=0.75" : 0);
    }
    return tl;
  }

  /* ---------- Scroll reveal for everything below the fold ---------- */
  function scrollReveal() {
    if (!window.ScrollTrigger) return;
    var items = $$(".card, .panel, .admin-section, .table-container, .history-card-header, .answer, tbody tr, h2, h3")
      .filter(function (el) { return !el.closest(".fx-done") && el.getBoundingClientRect().top >= window.innerHeight; });
    if (!items.length) return;
    gsap.set(items, { y: 14, opacity: 0 });
    window.ScrollTrigger.batch(items, {
      start: "top 92%", once: true,
      onEnter: function (batch) {
        gsap.to(batch, { y: 0, opacity: 1, duration: 0.45, ease: "power2.out", stagger: 0.04, clearProps: "transform" });
      }
    });
  }

  /* ---------- Count-up numbers on stat cards ---------- */
  function countUp() {
    $$(".stats-container .card p, [data-countup]").forEach(function (el) {
      var raw = el.textContent.trim();
      if (!/^\d{1,7}$/.test(raw)) return;
      var obj = { v: 0 }, target = parseInt(raw, 10);
      gsap.to(obj, {
        v: target, duration: 1.6, ease: "power2.out", delay: 0.4,
        onUpdate: function () { el.textContent = Math.round(obj.v); }
      });
    });
  }

  /* ---------- Magnetic buttons ---------- */
  function magnetic() {
    if (!finePointer) return;
    $$("button, .btn, input[type=submit], .ask-btn, .logout-button").forEach(function (el) {
      // Positioned/transformed buttons (icons, toggles) keep their own layout.
      var cs = getComputedStyle(el);
      if (cs.position === "absolute" || cs.position === "fixed" || cs.transform !== "none") return;
      var xTo = gsap.quickTo(el, "x", { duration: 0.5, ease: "elastic.out(1,0.4)" });
      var yTo = gsap.quickTo(el, "y", { duration: 0.5, ease: "elastic.out(1,0.4)" });
      el.addEventListener("mousemove", function (e) {
        var r = el.getBoundingClientRect();
        var s = r.width > 260 ? 0.08 : 0.25;
        xTo((e.clientX - r.left - r.width / 2) * s);
        yTo((e.clientY - r.top - r.height / 2) * s * 1.4);
      });
      el.addEventListener("mouseleave", function () { xTo(0); yTo(0); });
    });
  }

  /* ---------- Spotlight cards (cursor-follow glow) ---------- */
  function spotlight() {
    if (!finePointer) return;
    $$(".card, .panel, .container, .admin-section, .history-card-header").forEach(function (el) {
      el.classList.add("fx-spot");
      el.addEventListener("pointermove", function (e) {
        var r = el.getBoundingClientRect();
        el.style.setProperty("--mx", (e.clientX - r.left) + "px");
        el.style.setProperty("--my", (e.clientY - r.top) + "px");
      });
    });
  }

  /* ---------- Click spark ---------- */
  function clickSpark() {
    var canvas = document.createElement("canvas");
    canvas.className = "fx-spark";
    document.body.appendChild(canvas);
    var ctx = canvas.getContext("2d"), sparks = [], dpr = Math.min(window.devicePixelRatio || 1, 2);
    function size() { canvas.width = innerWidth * dpr; canvas.height = innerHeight * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); }
    size(); window.addEventListener("resize", size);
    document.addEventListener("pointerdown", function (e) {
      var now = performance.now();
      for (var i = 0; i < 9; i++) sparks.push({ x: e.clientX, y: e.clientY, a: (Math.PI * 2 * i) / 9, t: now });
    });
    gsap.ticker.add(function () {
      if (!sparks.length) return;
      var now = performance.now();
      ctx.clearRect(0, 0, innerWidth, innerHeight);
      sparks = sparks.filter(function (s) {
        var p = (now - s.t) / 450;
        if (p >= 1) return false;
        var ease = 1 - Math.pow(1 - p, 3), d = ease * 26, len = 9 * (1 - ease);
        ctx.strokeStyle = "rgba(56,189,248," + (1 - p) + ")";
        ctx.lineWidth = 2; ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(s.x + d * Math.cos(s.a), s.y + d * Math.sin(s.a));
        ctx.lineTo(s.x + (d + len) * Math.cos(s.a), s.y + (d + len) * Math.sin(s.a));
        ctx.stroke();
        return true;
      });
    });
  }

  /* ---------- Smooth page exit on internal links ---------- */
  function pageTransitions() {
    document.addEventListener("click", function (e) {
      var a = e.target.closest("a[href]");
      if (!a || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey) return;
      var href = a.getAttribute("href");
      if (!href || href.charAt(0) === "#" || a.target === "_blank" || a.hasAttribute("download") ||
          a.origin !== location.origin || /\/(download|slip|export)/i.test(href)) return;
      e.preventDefault();
      gsap.to("body", { opacity: 0, y: -12, filter: "blur(4px)", duration: 0.3, ease: "power2.in",
        onComplete: function () { location.href = a.href; } });
    });
    // Restore when the page is shown from the back/forward cache.
    window.addEventListener("pageshow", function (e) {
      if (e.persisted) gsap.set("body", { clearProps: "opacity,transform,filter" });
    });
  }

  function init() {
    try {
      smoothScroll();
      show();
      if (document.body.dataset.fxEntrance !== "off") entrance();
      scrollReveal();
      countUp();

    } catch (err) {
      show();
      if (window.console) console.warn("FX disabled:", err);
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
