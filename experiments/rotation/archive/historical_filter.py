"""Frozen post-filter used for the Dec 27 sensitivity check only."""
import math


def veto(doc):
    highs,closes,volumes=doc['high'],doc['close'],doc['volume']
    n=len(highs)
    low_vol_bo_bar = [0] * n
    last_sh = float("nan")
    for k in range(10, n):
        p = k - 5
        hp = highs[p] if (highs[p] is not None and math.isfinite(highs[p]) and highs[p] > 0.0) else float("nan")
        if math.isfinite(hp):
            is_uniq_max = True
            for j in range(p - 5, p + 6):
                if j == p:
                    continue
                hj = highs[j] if (highs[j] is not None and math.isfinite(highs[j]) and highs[j] > 0.0) else float("nan")
                if not math.isfinite(hj) or hj >= hp:
                    is_uniq_max = False
                    break
            if is_uniq_max:
                last_sh = hp
        if (
            math.isfinite(last_sh)
            and closes[k] > last_sh
            and closes[k - 1] <= last_sh
            and k >= 19
            and volumes[k] is not None
            and volumes[k] > 0
        ):
            pv = [float(volumes[j]) for j in range(k - 19, k + 1) if volumes[j] is not None and volumes[j] > 0]
            if len(pv) >= 10:
                vol_avg = sum(pv) / len(pv)
                if vol_avg > 0.0 and (float(volumes[k]) / vol_avg) < 1.0:
                    low_vol_bo_bar[k] = 1
    return low_vol_bo_bar


def apply_filter(d):
    cnt=0
    for doc in d.values():
        if doc['symbol'].endswith('.HK'): continue
        f=veto(doc)
        buys=doc['champion']['tail_buy_flag']
        for i,day in enumerate(doc['time']):
            if i and buys[i] and (f[i] or f[i-1]) and '2020-01-01'<=day<='2026-12-24':
                cnt+=1
                buys[i]=0
    return cnt
