import {
  STOCK_REGISTRY,
  computeStockSignalsFromDbMap,
  requiredSymbolsForStock,
} from "./stock_signals.mjs";

export const STOCK_CONFIGS = Object.fromEntries(
  ["xiangnong", "haiguang", "changxin", "jushi"].map((slug) => {
    const cfg = STOCK_REGISTRY[slug];
    const req = requiredSymbolsForStock(slug);
    return [
      slug,
      {
        ...cfg,
        cn_symbols: cfg.local_symbols,
        macro_symbols: req.filter((s) => !cfg.local_symbols.includes(s)),
      },
    ];
  }),
);

const SLUG_ALIASES = {
  xiangnong: "xiangnong",
  shannon: "xiangnong",
  "300475": "xiangnong",
  "300475.sz": "xiangnong",
  haiguang: "haiguang",
  hygon: "haiguang",
  "688041": "haiguang",
  "688041.ss": "haiguang",
  "688041.sh": "haiguang",
  changxin: "changxin",
  cxmt: "changxin",
  "688825": "changxin",
  "688825.ss": "changxin",
  "688825.sh": "changxin",
  jushi: "jushi",
  "600176": "jushi",
  "600176.ss": "jushi",
  "600176.sh": "jushi",
};

export function resolveStockSlug(raw) {
  if (!raw) return null;
  return SLUG_ALIASES[String(raw).trim().toLowerCase()] || null;
}

export function computeAshareStockFromRows(slug, bySym, opts = {}) {
  return computeStockSignalsFromDbMap(slug, bySym, opts);
}
