function quickCut(price, entry, cut) {
  return cut === 0 ? price < entry : price <= entry * (1 + cut / 100);
}
