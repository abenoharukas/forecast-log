import { computeStockSignalsFromDbMap, requiredSymbolsForStock } from "./stock_signals.mjs";

export const MINIMAX_HK_SYMBOLS = ["0100.HK", "2513.HK", "3033.HK", "^HSI", "3086.HK"];
export const OPTIONAL_US_SYMBOLS = requiredSymbolsForStock("minimax").filter(
  (s) => !MINIMAX_HK_SYMBOLS.includes(s),
);

export function computeMinimaxFromRows(bySym, opts = {}) {
  return computeStockSignalsFromDbMap("minimax", bySym, opts);
}
