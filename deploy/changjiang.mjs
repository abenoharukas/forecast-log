import { computeStockSignalsFromDbMap, requiredSymbolsForStock } from "./stock_signals.mjs";

export const CHANGJIANG_CN_SYMBOLS = [
  "600900.SS",
  "600025.SS",
  "600886.SS",
  "510880.SS",
  "510300.SS",
  "159915.SZ",
  "000001.SS",
];
export const OPTIONAL_MACRO_SYMBOLS = requiredSymbolsForStock("changjiang").filter(
  (s) => !CHANGJIANG_CN_SYMBOLS.includes(s),
);

export function computeChangjiangFromRows(bySym, opts = {}) {
  return computeStockSignalsFromDbMap("changjiang", bySym, opts);
}
