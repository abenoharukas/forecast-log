function firstProfit(closes, start, end, entry, fee, blocked, deadline = Infinity) {
  let pending = false;
  for (let j = start; j <= end; j++) {
    const px = Number(closes[j]);
    if (!(px > 0)) continue;
    const net = (px / entry - 1) * 100 - fee;
    if (!pending && net <= 0 && j < deadline) continue;
    if (blocked(j)) {
      pending = true;
      continue;
    }
    return { index: j, net, open: false };
  }
  return { index: end, net: (Number(closes[end]) / entry - 1) * 100 - fee, open: true };
}
