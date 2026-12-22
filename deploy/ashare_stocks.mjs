import {
  ALL_STOCK_ALIASES,
  SECTOR_AND_PEER_SPECS,
  STOCK_REGISTRY,
  computeStockSignalsFromDbMap,
  requiredSymbolsForStock,
} from "./stock_signals.mjs";

const ASHARE_SLUGS = Object.keys(STOCK_REGISTRY).filter(
  (slug) => slug !== "minimax" && slug !== "changjiang",
);

export const STOCK_CONFIGS = Object.fromEntries(
  ASHARE_SLUGS.map((slug) => {
    const cfg = STOCK_REGISTRY[slug];
    const extraPeers = (SECTOR_AND_PEER_SPECS[slug]?.peers || []).map((p) => p.symbol);
    const cnSyms = [...new Set([...cfg.local_symbols, ...extraPeers])];
    const req = requiredSymbolsForStock(slug);
    return [
      slug,
      {
        ...cfg,
        cn_symbols: cnSyms,
        macro_symbols: req.filter((s) => !cnSyms.includes(s)),
      },
    ];
  }),
);

export function resolveStockSlug(raw) {
  if (!raw) return null;
  const slug = ALL_STOCK_ALIASES[String(raw).trim().toLowerCase()] || null;
  return slug && slug !== "minimax" && slug !== "changjiang" ? slug : null;
}

export function computeAshareStockFromRows(slug, bySym, opts = {}) {
  return computeStockSignalsFromDbMap(slug, bySym, opts);
}
