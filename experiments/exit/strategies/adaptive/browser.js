function aiStopParams(reg, entryAtr, effAtr) {
  if (reg === "dividend") {
    return {
      initD: Math.min(0.14, Math.max(0.065, 3.0 * entryAtr)),
      beTrig: Math.min(0.12, 2.5 * entryAtr),
      trTrig: Math.min(0.16, 3.5 * entryAtr),
      trD: Math.min(0.17, Math.max(0.09, 3.4 * effAtr)),
      stagDays: 0,
    };
  }
  if (reg === "bear") {
    return {
      initD: Math.min(0.11, Math.max(0.055, 2.4 * entryAtr)),
      beTrig: Math.min(0.07, Math.max(0.035, 1.5 * entryAtr)),
      trTrig: Math.min(0.115, Math.max(0.065, 2.2 * entryAtr)),
      trD: Math.min(0.12, Math.max(0.06, 2.2 * effAtr)),
      stagDays: 10,
    };
  }
  return {
    initD: Math.min(0.14, Math.max(0.06, 2.8 * entryAtr)),
    beTrig: Math.min(0.11, 2.2 * entryAtr),
    trTrig: Math.min(0.155, 3.2 * entryAtr),
    trD: Math.min(0.17, Math.max(0.085, 3.2 * effAtr)),
    stagDays: 15,
  };
}

function aiStopLine(entry, peak, p) {
  let px = entry * (1 - p.initD);
  let kind = "stop";
  const peakGain = entry > 0 ? (peak / entry - 1) : 0;
  if (peakGain >= p.beTrig) {
    const bePx = entry * 1.008;
    if (bePx > px) { px = bePx; kind = "trail"; }
  }
  if (peakGain >= p.trTrig) {
    const trPx = peak * (1 - p.trD);
    if (trPx > px) { px = trPx; kind = "trail"; }
  }
  return { px, kind };
}
