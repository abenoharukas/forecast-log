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

  window.fcTheme = { palette, chartOptions, subscribe };
})();
