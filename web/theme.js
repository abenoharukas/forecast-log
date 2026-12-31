// CSS owns the palette; canvas does not read CSS variables. This bridge hands
// the resolved light tokens to LightweightCharts and custom canvas charts.
(function () {
  const listeners = new Set();

  function palette() {
    const style = getComputedStyle(document.documentElement);
    const read = (base) => style.getPropertyValue("--" + base + "-l").trim();
    return {
      paper: read("paper"),
      sheet: read("sheet"),
      ink: read("ink"),
      muted: read("muted"),
      rule: read("rule"),
      grid: read("grid"),
      blue: read("blue"),
      red: read("red"),
      green: read("green"),
      ochre: read("ochre"),
      amber: read("amber"),
      grey: read("grey"),
      dark: false,
    };
  }

  function chartOptions(p) {
    return {
      layout: { background: { type: "solid", color: p.sheet }, textColor: p.muted },
      grid: { vertLines: { color: p.grid }, horzLines: { color: p.grid } },
      rightPriceScale: { borderColor: p.rule },
      timeScale: { borderColor: p.rule },
      crosshair: { vertLine: { color: p.rule }, horzLine: { color: p.rule } },
    };
  }

  function subscribe(callback) {
    listeners.add(callback);
    callback(palette());
    return () => listeners.delete(callback);
  }

  // Dedicated two-finger pinch-zoom guard for TradingView Lightweight Charts.
  // Fixes mobile browsers (especially iOS Safari & Chrome Android) zooming the
  // entire page when pinching over the K-line canvas, and bypasses LWC v4's
  // 1-finger-jitter (`Pf`) race that drops pinch recognition mid-gesture.
  function installChartTouchGuard(stageEl, chart, opts = {}) {
    if (!stageEl || !chart) return () => {};
    const chartEl = opts.chartEl || stageEl.querySelector("#chart") || stageEl;
    const minBars = Math.max(4, Number(opts.minBars) || 8);
    const onPinchStart = typeof opts.onPinchStart === "function" ? opts.onPinchStart : null;

    stageEl.style.touchAction = "pan-y";
    if (chartEl !== stageEl) chartEl.style.touchAction = "pan-y";

    let pinch = null;
    let wasPinching = false;

    const getPlotWidth = () => {
      try {
        const w = chart.timeScale().width();
        if (Number.isFinite(w) && w > 40) return w;
      } catch (_) {}
      let psW = 64;
      try {
        const ps = chart.priceScale("right");
        if (ps && typeof ps.width === "function" && ps.width() > 24) psW = ps.width();
      } catch (_) {}
      return Math.max(40, (chartEl.clientWidth || stageEl.clientWidth || 300) - psW);
    };

    const touchMetrics = (t0, t1) => {
      const dx = t1.clientX - t0.clientX;
      const dy = t1.clientY - t0.clientY;
      const dist = Math.max(12, Math.hypot(dx, dy));
      const rect = chartEl.getBoundingClientRect();
      const midX = (t0.clientX + t1.clientX) * 0.5 - rect.left;
      return { dist, midX };
    };

    const beginPinch = (touches) => {
      if (!touches || touches.length < 2) return null;
      let range = null;
      try {
        range = chart.timeScale().getVisibleLogicalRange();
      } catch (_) {}
      if (!range || !Number.isFinite(range.from) || !Number.isFinite(range.to)) return null;
      const plotW = getPlotWidth();
      const { dist, midX } = touchMetrics(touches[0], touches[1]);
      const span0 = Math.max(1, range.to - range.from);
      let anchorLogical = null;
      try {
        anchorLogical = chart.timeScale().coordinateToLogical(midX);
      } catch (_) {}
      if (anchorLogical == null || !Number.isFinite(anchorLogical)) {
        const frac0 = Math.max(0, Math.min(1, midX / plotW));
        anchorLogical = range.from + frac0 * span0;
      }
      const maxBarsOpt = typeof opts.getMaxBars === "function" ? Number(opts.getMaxBars()) : 0;
      const maxBars = maxBarsOpt > minBars ? maxBarsOpt : Math.max(span0 * 8, 5000);
      if (onPinchStart) {
        try { onPinchStart(); } catch (_) {}
      }
      return { dist0: dist, span0, anchorLogical, plotW, maxBars };
    };

    const onGesture = (e) => {
      if (e.cancelable) e.preventDefault();
    };

    const onTouchStart = (e) => {
      if (e.touches && e.touches.length >= 2) {
        if (e.cancelable) e.preventDefault();
        wasPinching = true;
        pinch = beginPinch(e.touches);
      }
    };

    const onTouchMove = (e) => {
      if (!e.touches) return;
      if (e.touches.length >= 2) {
        if (e.cancelable) e.preventDefault();
        e.stopPropagation();
        wasPinching = true;
        if (!pinch) pinch = beginPinch(e.touches);
        if (!pinch) return;
        const { dist, midX } = touchMetrics(e.touches[0], e.touches[1]);
        const scale = Math.max(0.12, Math.min(12, dist / pinch.dist0));
        const newSpan = Math.max(minBars, Math.min(pinch.maxBars, pinch.span0 / scale));
        const frac = Math.max(0, Math.min(1, midX / pinch.plotW));
        const newFrom = pinch.anchorLogical - frac * newSpan;
        const newTo = newFrom + newSpan;
        try {
          chart.timeScale().setVisibleLogicalRange({ from: newFrom, to: newTo });
        } catch (_) {}
      } else if (wasPinching && e.touches.length === 1) {
        // Ignore trailing 1-finger move until both fingers lift so chart does not jerk.
        if (e.cancelable) e.preventDefault();
        e.stopPropagation();
      }
    };

    const onTouchEnd = (e) => {
      const count = e.touches ? e.touches.length : 0;
      if (count < 2) pinch = null;
      if (count === 0) wasPinching = false;
    };

    stageEl.addEventListener("gesturestart", onGesture, { passive: false });
    stageEl.addEventListener("gesturechange", onGesture, { passive: false });
    stageEl.addEventListener("gestureend", onGesture, { passive: false });
    stageEl.addEventListener("touchstart", onTouchStart, { passive: false, capture: true });
    stageEl.addEventListener("touchmove", onTouchMove, { passive: false, capture: true });
    stageEl.addEventListener("touchend", onTouchEnd, { passive: true, capture: true });
    stageEl.addEventListener("touchcancel", onTouchEnd, { passive: true, capture: true });

    return () => {
      stageEl.removeEventListener("gesturestart", onGesture);
      stageEl.removeEventListener("gesturechange", onGesture);
      stageEl.removeEventListener("gestureend", onGesture);
      stageEl.removeEventListener("touchstart", onTouchStart, { capture: true });
      stageEl.removeEventListener("touchmove", onTouchMove, { capture: true });
      stageEl.removeEventListener("touchend", onTouchEnd, { capture: true });
      stageEl.removeEventListener("touchcancel", onTouchEnd, { capture: true });
    };
  }

  window.fcTheme = { palette, chartOptions, subscribe, installChartTouchGuard };
})();
