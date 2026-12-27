function redFive(closes, i, end, entry, fee, atClose, ashare, blocked) {
  const first = i + (atClose || ashare ? 1 : 0);
  const deadline = i + (atClose ? 5 : 4);
  const trade = firstProfit(closes, first, end, entry, fee, blocked, deadline);
  return { ...trade, days: trade.index - i + (atClose ? 0 : 1), deadline };
}
