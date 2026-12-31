"""Pure-NumPy runtime loader & live inference engine for the A100 V4 Ultra-Low-Frequency Sniper Ensemble.

Zero PyTorch / LightGBM / XGBoost / Pandas dependencies at runtime:
  - Evaluates all 4 bagged `SniperPrecisionNet` (FiLM + Causal Transformer + Asymmetric FP-Penalized Heads),
    4 `LightGBM` buy boosters, 4 `XGBoost` buy boosters, 4 `LightGBM` sell boosters, and structural domain priors.
  - Serves strictly out-of-sample Purged Walk-Forward probabilities on 2015-2026 historical sessions,
    and runs live pure-NumPy inference on recent & newly refreshed bars (`is_closed = 1` + `next_open`).
"""
from __future__ import annotations

from bisect import bisect_left
from datetime import date
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from forecast_log.champion import (
    MARKET_IDS,
    MARKET_SYMBOLS,
    _eval_trees,
    _expanding_z,
    _gelu,
    _lexicon_day_sentiment,
    _ln,
    _norm_ssec_vol,
    _roll_z,
    _unpack_slot,
    load_weights as load_v3_weights,
)
from forecast_log.db import connect, db_path

SNIPER_REL_PATH = Path(__file__).resolve().parent / "models" / "sniper_v4.npz"

_SNIPER_CACHE: dict[str, Any] | None = None
_SNIPER_LIVE_CACHE: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = {}


def _calc_rsi(close: np.ndarray, period: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan)
    diff = np.diff(close, prepend=np.nan)
    up = np.where(diff > 0, diff, 0.0)
    dn = np.where(diff < 0, -diff, 0.0)
    avg_u, avg_d = 0.0, 0.0
    valid_cnt = 0
    for i in range(1, n):
        if not np.isfinite(diff[i]):
            continue
        valid_cnt += 1
        if valid_cnt <= period:
            avg_u += up[i] / period
            avg_d += dn[i] / period
            if valid_cnt == period:
                rs = avg_u / max(avg_d, 1e-12)
                out[i] = 100.0 - 100.0 / (1.0 + rs)
        else:
            avg_u = (avg_u * (period - 1) + up[i]) / period
            avg_d = (avg_d * (period - 1) + dn[i]) / period
            rs = avg_u / max(avg_d, 1e-12)
            out[i] = 100.0 - 100.0 / (1.0 + rs)
    return out


def load_sniper_weights() -> dict[str, Any] | None:
    global _SNIPER_CACHE
    if _SNIPER_CACHE is not None:
        return _SNIPER_CACHE
    if not SNIPER_REL_PATH.is_file():
        return None
    with np.load(SNIPER_REL_PATH, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}

    nets = [{k.split(".", 1)[1]: raw[k] for k in raw if k.startswith(f"net{fi}.")} for fi in range(4)]
    lgbs_b = [{k.split(".", 1)[1]: raw[k] for k in raw if k.startswith(f"lgb_b{fi}.")} for fi in range(4)]
    xgbs_b = [{k.split(".", 1)[1]: raw[k] for k in raw if k.startswith(f"xgb_b{fi}.")} for fi in range(4)]
    lgbs_s = [{k.split(".", 1)[1]: raw[k] for k in raw if k.startswith(f"lgb_s{fi}.")} for fi in range(4)]

    oos_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    mkts = raw["oos_market"].tolist()
    dts = raw["oos_date"].tolist()
    pb = raw["oos_p_buy"]
    ps = raw["oos_p_sell"]
    ptp = raw["oos_p_tp"]
    bq965 = raw["oos_buy_q965"]
    bq975 = raw["oos_buy_q975"]
    bq985 = raw["oos_buy_q985"]
    sq985 = raw["oos_sell_q985"]
    sq99 = raw["oos_sell_q99"]
    for i in range(len(mkts)):
        oos_lookup[(str(mkts[i]), str(dts[i]))] = {
            "p_sniper_buy": float(pb[i]),
            "p_sniper_sell": float(ps[i]),
            "p_tp_5d": float(ptp[i]),
            "buy_q965": float(bq965[i]),
            "buy_q975": float(bq975[i]),
            "buy_q985": float(bq985[i]),
            "sell_q985": float(sq985[i]),
            "sell_q99": float(sq99[i]),
            "source": "oos_walk_forward",
        }

    mkt_meta = {}
    for m_id in range(4):
        tk = [str(x) for x in raw[f"mkt{m_id}.thr_k"].tolist()]
        tv = [float(x) for x in raw[f"mkt{m_id}.thr_v"].tolist()]
        mkt_meta[m_id] = {
            "wb": raw[f"mkt{m_id}.wb"],
            "ws": raw[f"mkt{m_id}.ws"],
            "cal_b": raw[f"mkt{m_id}.cal_b"],
            "cal_s": raw[f"mkt{m_id}.cal_s"],
            "thr": dict(zip(tk, tv)),
        }

    _SNIPER_CACHE = {
        "med": raw["med"],
        "center": raw["scaler_center"],
        "scale": raw["scaler_scale"],
        "tab_cols": [str(x) for x in raw["tab_cols"].tolist()],
        "seq_cols": [str(x) for x in raw["seq_cols"].tolist()],
        "nets": nets,
        "lgbs_b": lgbs_b,
        "xgbs_b": xgbs_b,
        "lgbs_s": lgbs_s,
        "mkt_meta": mkt_meta,
        "oos_lookup": oos_lookup,
    }
    return _SNIPER_CACHE


def _eval_sniper_net(
    seq: np.ndarray,
    tab: np.ndarray,
    mkt_id: np.ndarray,
    st: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b, t_len, _ = seq.shape
    m_e = st["mkt_emb.weight"][mkt_id]
    h = _gelu(_ln(seq @ st["seq_in.0.weight"].T + st["seq_in.0.bias"], st["seq_in.1.weight"], st["seq_in.1.bias"]))
    h = h + st["pos_emb"][:, :t_len, :] + 0.5 * m_e[:, None, :]
    causal_mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)
    d_model = h.shape[-1]
    n_heads = 4
    hd = d_model // n_heads

    for l_idx in range(2):
        pfx = f"tr.layers.{l_idx}"
        zn = _ln(h, st[f"{pfx}.norm1.weight"], st[f"{pfx}.norm1.bias"])
        qkv = zn @ st[f"{pfx}.self_attn.in_proj_weight"].T + st[f"{pfx}.self_attn.in_proj_bias"]
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(b, t_len, n_heads, hd).transpose(0, 2, 1, 3)
        k = k.reshape(b, t_len, n_heads, hd).transpose(0, 2, 1, 3)
        v = v.reshape(b, t_len, n_heads, hd).transpose(0, 2, 1, 3)
        att = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(hd) + causal_mask[None, None, :, :]
        att = np.exp(att - att.max(axis=-1, keepdims=True))
        att = att / att.sum(axis=-1, keepdims=True)
        ctx = (att @ v).transpose(0, 2, 1, 3).reshape(b, t_len, d_model)
        h = h + (ctx @ st[f"{pfx}.self_attn.out_proj.weight"].T + st[f"{pfx}.self_attn.out_proj.bias"])
        zn2 = _ln(h, st[f"{pfx}.norm2.weight"], st[f"{pfx}.norm2.bias"])
        ff = _gelu(zn2 @ st[f"{pfx}.linear1.weight"].T + st[f"{pfx}.linear1.bias"])
        h = h + (ff @ st[f"{pfx}.linear2.weight"].T + st[f"{pfx}.linear2.bias"])

    z = _ln(h, st["tr.norm.weight"], st["tr.norm.bias"]) if "tr.norm.weight" in st else h
    pw = z @ st["pool.weight"].T + st["pool.bias"]
    pw = np.exp(pw - pw.max(axis=1, keepdims=True))
    pw = pw / pw.sum(axis=1, keepdims=True)
    s_rep = 0.5 * (z * pw).sum(axis=1) + 0.5 * z[:, -1, :]

    mod_tab = tab * st["film_gamma.weight"][mkt_id] + st["film_beta.weight"][mkt_id]
    t1 = _gelu(_ln(mod_tab @ st["tab_mlp.0.weight"].T + st["tab_mlp.0.bias"], st["tab_mlp.1.weight"], st["tab_mlp.1.bias"]))
    t_rep = _gelu(_ln(t1 @ st["tab_mlp.4.weight"].T + st["tab_mlp.4.bias"], st["tab_mlp.5.weight"], st["tab_mlp.5.bias"]))

    f_in = np.concatenate([s_rep, t_rep, m_e], axis=-1)
    f = _gelu(_ln(f_in @ st["fuse.0.weight"].T + st["fuse.0.bias"], st["fuse.1.weight"], st["fuse.1.bias"]))
    out = f @ st["shared_head.weight"].T + st["shared_head.bias"]
    for m in range(4):
        sel = mkt_id == m
        if np.any(sel):
            out[sel] += 0.6 * (f[sel] @ st[f"mkt_heads.{m}.weight"].T + st[f"mkt_heads.{m}.bias"])

    return (
        1.0 / (1.0 + np.exp(-out[:, 0])),
        1.0 / (1.0 + np.exp(-out[:, 1])),
        1.0 / (1.0 + np.exp(-out[:, 2])),
    )


def _sniper_domain_prior(X_m: np.ndarray, m_arr: np.ndarray, idx_map: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    s5 = np.nan_to_num(X_m[:, idx_map["s5"]], nan=0.0)
    rsi5 = np.nan_to_num(X_m[:, idx_map["rsi5"]], nan=0.0)
    bb = np.nan_to_num(X_m[:, idx_map["bb_z20"]], nan=0.0)
    d200 = np.nan_to_num(X_m[:, idx_map["dist200_z"]], nan=0.0)
    comp = np.nan_to_num(X_m[:, idx_map["comp5"]], nan=0.0)
    vix_z = np.nan_to_num(X_m[:, idx_map["vix_z20"]], nan=0.0)
    vix_rev = np.nan_to_num(X_m[:, idx_map["vix_revert1"]], nan=0.0)
    sh_z = np.nan_to_num(X_m[:, idx_map["short_z20_us"]], nan=0.0)
    hj_z = np.nan_to_num(X_m[:, idx_map["huijin_mean_z20"]], nan=0.0)
    vz = np.nan_to_num(X_m[:, idx_map["vol_z20"]], nan=0.0)
    gap = np.nan_to_num(X_m[:, idx_map["gap_z"]], nan=0.0)
    rb = np.nan_to_num(X_m[:, idx_map["rule_buy_full"]], nan=0.0)
    rs = np.nan_to_num(X_m[:, idx_map["rule_sell_full"]], nan=0.0)
    skew_h = np.nan_to_num(X_m[:, idx_map["skew_high"]], nan=0.0)
    tnx5 = np.nan_to_num(X_m[:, idx_map["tnx_d5"]], nan=0.0)

    us_oversold = np.clip(-s5, -0.5, 3.0) + np.clip(-rsi5 * 2.0, -0.5, 2.0) + 0.5 * np.clip(-bb, 0.0, 2.5)
    us_macro = 0.9 * comp + 0.5 * np.clip(vix_z, 0.0, 3.0) + 0.35 * np.clip(sh_z, 0.0, 3.0) + 2.0 * np.clip(vix_rev, -0.1, 0.2)
    us_guard = -1.2 * skew_h - 1.5 * (tnx5 >= 0.15).astype(np.float64) - 0.8 * np.clip(gap - 1.2, 0.0, 4.0) + 0.35 * np.clip(d200 + 1.0, -1.5, 1.5)
    us_buy_p = 1.0 / (1.0 + np.exp(-(0.45 * us_oversold + 0.55 * us_macro + 0.85 * rb + us_guard - 1.2)))

    cn_rescue = 0.95 * np.clip(hj_z, 0.0, 3.5) + 0.75 * np.clip(-s5 - 0.8, 0.0, 3.0) + 0.45 * np.clip(vz, -0.5, 2.5)
    cn_macro = 0.65 * comp + 0.95 * rb - 1.2 * np.clip(gap - 0.9, 0.0, 4.0)
    cn_buy_p = 1.0 / (1.0 + np.exp(-(cn_rescue + cn_macro - 1.4)))

    buy_prior = np.where(m_arr == 0, cn_buy_p, us_buy_p)
    sell_prior = 1.0 / (1.0 + np.exp(-(1.3 * rs + 0.5 * np.clip(sh_z, 0.0, 3.0) - 0.6 * comp + 0.35 * np.clip(s5 - 1.0, 0.0, 2.5) - 1.5)))
    return buy_prior, sell_prior


def _compute_sniper_live_tail(root: Path, sw: dict[str, Any], tail_k: int = 25) -> dict[str, dict[str, dict[str, Any]]]:
    v3w = load_v3_weights()
    path = db_path(root)
    if v3w is None or not path.is_file():
        return {}
    from forecast_log.champion import CORE_INDEX_BAR_SYMBOLS, CORE_INDEX_MARKETS

    conn = connect(path)
    try:
        sym_ph = ", ".join("?" for _ in CORE_INDEX_BAR_SYMBOLS)
        mkt_ph = ", ".join("?" for _ in CORE_INDEX_MARKETS)
        b_rows = conn.execute(
            f"SELECT symbol, date, open, high, low, close, volume FROM bars "
            f"WHERE is_closed = 1 AND close > 0 AND symbol IN ({sym_ph}) ORDER BY symbol, date",
            CORE_INDEX_BAR_SYMBOLS,
        ).fetchall()
        s_rows = conn.execute(
            f"SELECT market, date, flag, sell_flag, factors_packed FROM signals "
            f"WHERE market IN ({mkt_ph}) ORDER BY market, date",
            CORE_INDEX_MARKETS,
        ).fetchall()
    finally:
        conn.close()

    bars: dict[str, dict[str, Any]] = {}
    for r in b_rows:
        sym = str(r["symbol"])
        d_s = str(r["date"])
        b = bars.setdefault(sym, {"dates": [], "o": [], "h": [], "l": [], "c": [], "v": []})
        vol_v = _norm_ssec_vol(r["volume"]) if sym == "000001.SS" else (float(r["volume"]) if r["volume"] and float(r["volume"]) > 0 else math.nan)
        if b["dates"] and b["dates"][-1] == d_s:
            b["o"][-1] = float(r["open"]) if r["open"] is not None else math.nan
            b["h"][-1] = float(r["high"]) if r["high"] is not None else math.nan
            b["l"][-1] = float(r["low"]) if r["low"] is not None else math.nan
            b["c"][-1] = float(r["close"])
            b["v"][-1] = vol_v
        else:
            b["dates"].append(d_s)
            b["o"].append(float(r["open"]) if r["open"] is not None else math.nan)
            b["h"].append(float(r["high"]) if r["high"] is not None else math.nan)
            b["l"].append(float(r["low"]) if r["low"] is not None else math.nan)
            b["c"].append(float(r["close"]))
            b["v"].append(vol_v)

    if "SPY" not in bars or "000001.SS" not in bars:
        return {}

    sig_by_mkt: dict[str, dict[str, tuple[int, int, int]]] = {}
    for r in s_rows:
        sig_by_mkt.setdefault(str(r["market"]), {})[str(r["date"])] = (
            int(r["flag"] or 0),
            int(r["sell_flag"] or 0),
            int(r["factors_packed"] or 0),
        )

    # 彻底切断实时推理与 `news` 表的耦合：新日期填中性 0.0 Z-Score，消除尺度断层
    sent_map = dict(v3w["news_sent_map"])
    neg_map = dict(v3w["news_neg_map"])
    max_cached_news = max(sent_map.keys()) if sent_map else "1900-01-01"

    all_dates = sorted(set(bars["SPY"]["dates"]).union(set(bars["000001.SS"]["dates"])))
    all_ords = [date.fromisoformat(d).toordinal() for d in all_dates]
    n_all = len(all_dates)
    d_idx_map = {d: i for i, d in enumerate(all_dates)}

    def ffill_arr(sym: str, dv: bool = False) -> np.ndarray:
        out = np.full(n_all, np.nan)
        b = bars.get(sym)
        if not b:
            return out
        for d_s, c_v, v_v in zip(b["dates"], b["c"], b["v"]):
            pos = d_idx_map.get(d_s)
            if pos is not None:
                out[pos] = (c_v * v_v) if dv else c_v
        last = math.nan
        last_ord = -10**9
        for i in range(n_all):
            if math.isfinite(out[i]):
                last = out[i]
                last_ord = all_ords[i]
            elif math.isfinite(last) and (all_ords[i] - last_ord) <= 14:
                out[i] = last
            else:
                out[i] = math.nan
        return out

    tnx, fvx, dxy = ffill_arr("^TNX"), ffill_arr("^FVX"), ffill_arr("DX-Y.NYB")
    hyg, tlt = ffill_arr("HYG"), ffill_arr("TLT")
    vix, vix3m, vix9d, vvix, vxn, skew = (
        ffill_arr("^VIX"), ffill_arr("^VIX3M"), ffill_arr("^VIX9D"),
        ffill_arr("^VVIX"), ffill_arr("^VXN"), ffill_arr("^SKEW"),
    )
    uso, gold = ffill_arr("USO"), ffill_arr("GC=F")
    rsp, spy, qqq = ffill_arr("RSP"), ffill_arr("SPY"), ffill_arr("QQQ")
    fxi, ashr, cny = ffill_arr("FXI"), ffill_arr("ASHR"), ffill_arr("CNY=X")

    def sdiff(a: np.ndarray, k: int) -> np.ndarray:
        o = np.full(n_all, np.nan)
        o[k:] = a[k:] - a[:-k]
        return o

    def slret(a: np.ndarray, k: int) -> np.ndarray:
        o = np.full(n_all, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            l = np.where(a > 0, np.log(a), np.nan)
        o[k:] = l[k:] - l[:-k]
        return o

    vix_off = np.full(n_all, np.nan)
    for i in range(252, n_all):
        w = vix[i - 251 : i + 1]
        if np.all(np.isfinite(w)) and np.median(w) > 0:
            vix_off[i] = math.log(vix[i] / float(np.median(w)))

    f1 = -_expanding_z(sdiff(tnx, 20), 90)
    f2 = -_expanding_z(sdiff(tnx, 5), 90)
    f3 = -_expanding_z(slret(dxy, 20), 90)
    f4 = _expanding_z(slret(hyg / np.where(tlt > 0, tlt, np.nan), 20), 90)
    f5 = _expanding_z(vix_off, 90)
    st = np.column_stack([f1, f2, f3, f4, f5])
    comp5 = np.full(n_all, np.nan)
    fin_c5 = np.isfinite(st)
    cnt_c5 = fin_c5.sum(axis=1)
    warm_c5 = np.flatnonzero(cnt_c5 == 5)
    if len(warm_c5):
        ok_c5 = (np.arange(n_all) >= int(warm_c5[0])) & (cnt_c5 >= 4)
        comp5[ok_c5] = np.where(fin_c5, st, 0.0).sum(axis=1)[ok_c5] / cnt_c5[ok_c5]
    comp5_pct = np.full(n_all, np.nan)
    from bisect import bisect_right, insort
    hc: list[float] = []
    for i, v in enumerate(comp5):
        if np.isfinite(v):
            fv = float(v)
            insort(hc, fv)
            if len(hc) >= 120:
                comp5_pct[i] = bisect_right(hc, fv) / len(hc)

    dv_sh, dv_sds, dv_psq, dv_qid = ffill_arr("SH", True), ffill_arr("SDS", True), ffill_arr("PSQ", True), ffill_arr("QID", True)
    dv_spy, dv_qqq = ffill_arr("SPY", True), ffill_arr("QQQ", True)
    sr_us = (dv_sh + 2.0 * dv_sds + dv_psq + 2.0 * dv_qid) / np.where((dv_spy + dv_qqq) > 0, dv_spy + dv_qqq, np.nan)
    short_z20_us = _roll_z(np.where(sr_us > 0, np.log(sr_us), np.nan), 20, 20)

    ssec_b = bars["000001.SS"]
    ssec_dv_map = {d: c_v * v_v for d, c_v, v_v in zip(ssec_b["dates"], ssec_b["c"], ssec_b["v"]) if math.isfinite(c_v) and math.isfinite(v_v) and v_v > 0}
    hz_mat = np.full((n_all, 4), np.nan)
    for j, sym in enumerate(("510300.SS", "510050.SS", "510500.SS", "159919.SZ")):
        eb = bars.get(sym)
        if not eb:
            continue
        m_dates, m_ratios = [], []
        for d_s, c_v, v_v in zip(eb["dates"], eb["c"], eb["v"]):
            den = ssec_dv_map.get(d_s)
            if den and den > 0 and math.isfinite(c_v) and math.isfinite(v_v) and v_v > 0:
                m_dates.append(d_s)
                m_ratios.append(math.log((c_v * v_v) / den))
        z_arr = _roll_z(np.array(m_ratios, dtype=np.float64), 20, 20)
        for d_s, z_v in zip(m_dates, z_arr):
            pos = d_idx_map.get(d_s)
            if pos is not None:
                hz_mat[pos, j] = z_v
        last = math.nan
        last_ord = -10**9
        for i in range(n_all):
            if math.isfinite(hz_mat[i, j]):
                last = hz_mat[i, j]
                last_ord = all_ords[i]
            elif math.isfinite(last) and (all_ords[i] - last_ord) <= 14:
                hz_mat[i, j] = last
            else:
                hz_mat[i, j] = math.nan

    h_act = np.sum(np.isfinite(hz_mat), axis=1)
    h_mean = np.zeros(n_all, dtype=np.float64)
    if np.any(h_act > 0):
        h_mean[h_act > 0] = np.nanmean(hz_mat[h_act > 0], axis=1)

    ev_file = root / "data" / "events.json"
    cal = json.loads(ev_file.read_text(encoding="utf-8"))["calendar"] if ev_file.is_file() else {"cpi": [], "nfp": [], "fomc": []}

    def days_to(ev_list: list[str]) -> np.ndarray:
        ords = sorted(date.fromisoformat(d).toordinal() for d in ev_list)
        out = np.full(n_all, 30.0)
        for i, d_s in enumerate(all_dates):
            cur = date.fromisoformat(d_s).toordinal()
            p = bisect_left(ords, cur)
            if p < len(ords):
                out[i] = min(30.0, float(ords[p] - cur))
        return out

    to_cpi, to_nfp, to_fomc = days_to(cal["cpi"]), days_to(cal["nfp"]), days_to(cal["fomc"])

    fs = np.full(n_all, np.nan)
    fn = np.full(n_all, np.nan)
    for i, d_s in enumerate(all_dates):
        if d_s in sent_map:
            fs[i] = sent_map[d_s]
            fn[i] = neg_map[d_s]
    for arr in (fs, fn):
        last, gap = 0.0, 99
        for i in range(n_all):
            if math.isfinite(arr[i]):
                last, gap = arr[i], 0
            elif gap < 3:
                arr[i] = last
                gap += 1
            else:
                arr[i] = 0.0

    z_fs = _roll_z(fs, 60, 20)
    z_fn = _roll_z(fn, 60, 20)
    for i, d_s in enumerate(all_dates):
        if d_s > max_cached_news:
            z_fs[i] = 0.0
            z_fn[i] = 0.0

    vix_z20 = _roll_z(np.where(vix > 0, np.log(vix), np.nan), 20, 20)
    vix_term = np.log(np.where((vix > 0) & (vix3m > 0), vix / vix3m, np.nan))
    vix_revert1 = -slret(vix, 1)

    cross_mat = np.column_stack([
        comp5, comp5_pct, f1, f2, f3, f4, f5,
        sdiff(tnx, 5), _roll_z(tnx - fvx, 252, 40),
        vix_z20, vix_term, vix_revert1,
        np.log(np.where((vix9d > 0) & (vix > 0), vix9d / vix, np.nan)),
        np.log(np.where((vxn > 0) & (vix > 0), vxn / vix, np.nan)),
        _roll_z(np.where(vvix > 0, np.log(vvix), np.nan), 20, 20),
        _roll_z(skew, 252, 40), (skew >= 145.0).astype(np.float64),
        slret(uso, 20), slret(gold, 20),
        slret(rsp / np.where(spy > 0, spy, np.nan), 20),
        slret(qqq / np.where(spy > 0, spy, np.nan), 20),
        slret(fxi, 1), slret(fxi, 5), slret(ashr, 1), slret(cny, 20),
        short_z20_us, h_mean, ((h_act >= 3) & (h_mean >= 1.5)).astype(np.float64),
        ((to_cpi <= 3.0) & (comp5_pct >= 0.5)).astype(np.float64),
        ((to_nfp >= 3.0) & (to_nfp <= 7.0) & (comp5_pct >= 0.5)).astype(np.float64),
        (to_fomc <= 1.0).astype(np.float64),
        z_fs, z_fn,
    ]).astype(np.float32)

    tab_cols = sw["tab_cols"]
    seq_cols = sw["seq_cols"]
    seq_idx = [tab_cols.index(c) for c in seq_cols]
    idx_map = {c: i for i, c in enumerate(tab_cols)}
    med, center, scale = sw["med"], sw["center"], sw["scale"]

    out_by_mkt: dict[str, dict[str, dict[str, Any]]] = {}
    for mkt, sym in MARKET_SYMBOLS.items():
        if sym not in bars:
            continue
        m_id = MARKET_IDS[mkt]
        b = bars[sym]
        msig = sig_by_mkt.get(mkt, {})
        extra_sig_dates = sorted(d for d in msig if d > b["dates"][-1])
        dates = list(b["dates"]) + extra_sig_dates + ["next_open"]
        n_m = len(dates)
        n_b = len(b["dates"])

        c = np.full(n_m, np.nan)
        o = np.full(n_m, np.nan)
        h = np.full(n_m, np.nan)
        l = np.full(n_m, np.nan)
        v = np.full(n_m, np.nan)
        c[:n_b], o[:n_b], h[:n_b], l[:n_b], v[:n_b] = b["c"], b["o"], b["h"], b["l"], b["v"]

        log_c = np.where(c > 0, np.log(c), np.nan)
        ret1 = np.full(n_m, np.nan)
        ret1[1:] = log_c[1:] - log_c[:-1]
        sig20 = np.full(n_m, np.nan)
        sma20 = np.full(n_m, np.nan)
        sd20_c = np.full(n_m, np.nan)
        sma200 = np.full(n_m, np.nan)
        for i in range(19, n_m):
            w = ret1[i - 19 : i + 1]
            if np.all(np.isfinite(w)):
                sig20[i] = float(np.std(w))
            wc = log_c[i - 19 : i + 1]
            if np.all(np.isfinite(wc)):
                sma20[i] = float(np.mean(wc))
                sd20_c[i] = float(np.std(wc))
        for i in range(199, n_m):
            wc200 = log_c[i - 199 : i + 1]
            if np.all(np.isfinite(wc200)):
                sma200[i] = float(np.mean(wc200))

        def rk(k: int) -> np.ndarray:
            r = np.full(n_m, np.nan)
            r[k:] = log_c[k:] - log_c[:-k]
            return r

        r3, r5, r10, r20, r60 = rk(3), rk(5), rk(10), rk(20), rk(60)
        s3 = np.where(sig20 > 1e-8, r3 / (math.sqrt(3.0) * sig20), np.nan)
        s5 = np.where(sig20 > 1e-8, r5 / (math.sqrt(5.0) * sig20), np.nan)
        s10 = np.where(sig20 > 1e-8, r10 / (math.sqrt(10.0) * sig20), np.nan)
        s20 = np.where(sig20 > 1e-8, r20 / (math.sqrt(20.0) * sig20), np.nan)
        vol_z20 = _roll_z(np.where(v > 0, np.log(v), np.nan), 20, 20)

        rsi3 = (_calc_rsi(c, 3) - 50.0) / 50.0
        rsi5 = (_calc_rsi(c, 5) - 50.0) / 50.0
        rsi14 = (_calc_rsi(c, 14) - 50.0) / 50.0
        bb_z20 = np.where(sd20_c > 1e-8, (log_c - sma20) / sd20_c, np.nan)
        dist200_z = np.where(sig20 > 1e-8, (log_c - sma200) / (math.sqrt(60.0) * sig20), np.nan)

        down_streak = np.zeros(n_m, dtype=np.float64)
        for i in range(1, n_m):
            if np.isfinite(ret1[i]):
                down_streak[i] = min(8.0, down_streak[i - 1] + 1.0) if ret1[i] < 0 else 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            clv = np.where((h > l) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c), (c - l) / np.where(h > l, h - l, 1.0) * 2.0 - 1.0, 0.0)
            intraday_rng = np.where((h > 0) & (l > 0), np.log(h / l), np.nan)
        rng_z20 = _roll_z(intraday_rng, 20, 20)

        dd20 = np.full(n_m, np.nan)
        dd60 = np.full(n_m, np.nan)
        for i in range(59, n_m):
            if np.isfinite(sig20[i]) and sig20[i] > 1e-8:
                if np.all(np.isfinite(log_c[i - 19 : i + 1])):
                    dd20[i] = (log_c[i] - float(np.max(log_c[i - 19 : i + 1]))) / (math.sqrt(10.0) * sig20[i])
                if np.all(np.isfinite(log_c[i - 59 : i + 1])):
                    dd60[i] = (log_c[i] - float(np.max(log_c[i - 59 : i + 1]))) / (math.sqrt(20.0) * sig20[i])

        panic_vol = np.maximum(0.0, -np.nan_to_num(s5, nan=0.0)) * np.maximum(0.0, np.nan_to_num(vol_z20, nan=0.0))
        euphoria_weak_vol = np.maximum(0.0, np.nan_to_num(s5, nan=0.0)) * np.maximum(0.0, 0.8 - np.nan_to_num(vol_z20, nan=0.0))

        tgt_raw = np.column_stack([
            np.where(sig20 > 1e-8, ret1 / sig20, np.nan),
            s3, s5, s10, s20, r60, vol_z20,
            rsi3, rsi5, rsi14, bb_z20, dist200_z,
            down_streak / 4.0, clv, rng_z20,
            dd20, dd60, panic_vol, euphoria_weak_vol,
            _roll_z(np.where(sig20 > 0, np.log(sig20), np.nan), 252, 40),
        ]).astype(np.float32)
        tgt_t1 = np.full_like(tgt_raw, np.nan)
        tgt_t1[1:] = tgt_raw[:-1]
        for i in range(n_b + 1, n_m):
            tgt_t1[i] = tgt_raw[n_b - 1]

        gap_ret = np.zeros(n_m, dtype=np.float32)
        gap_z = np.zeros(n_m, dtype=np.float32)
        for i in range(1, n_b):
            if np.isfinite(o[i]) and o[i] > 0 and np.isfinite(c[i - 1]) and c[i - 1] > 0:
                gr = math.log(o[i] / c[i - 1])
                gap_ret[i] = gr
                if np.isfinite(sig20[i - 1]) and sig20[i - 1] > 1e-8:
                    gap_z[i] = float(np.clip(gr / sig20[i - 1], -6.0, 6.0))

        al_cross = np.full((n_m, cross_mat.shape[1]), np.nan, dtype=np.float32)
        for i, d_s in enumerate(dates):
            q_d = "9999-12-31" if d_s == "next_open" else d_s
            idx = bisect_left(all_dates, q_d) - 1
            if idx >= 0:
                al_cross[i] = cross_mat[idx]

        rb_full = np.zeros(n_m, dtype=np.float32)
        rs_full = np.zeros(n_m, dtype=np.float32)
        for i, d_s in enumerate(dates):
            if d_s in msig:
                fl, sfl, fp = msig[d_s]
                if mkt in ("spy", "qqq"):
                    sl = [_unpack_slot(fp, s) for s in range(9)]
                    rb_full[i] = float(((sl[0] > 0) or (sl[1] > 0) or (sl[2] > 0)) and sl[3] == 0 and sl[4] == 0 and sl[5] == 0 and sl[7] == 0 and sl[8] == 0)
                else:
                    rb_full[i] = float(fl)
                rs_full[i] = float(sfl)

        X_tab = np.column_stack([tgt_t1, al_cross, gap_ret, gap_z, rb_full, rs_full]).astype(np.float32)
        s_raw = np.clip(np.nan_to_num(X_tab[:, seq_idx], nan=0.0), -6.0, 6.0)

        eval_start = max(29, n_m - tail_k)
        eval_indices = list(range(eval_start, n_m))
        seqs = np.stack([s_raw[i - 29 : i + 1] for i in eval_indices], axis=0).astype(np.float32)
        X_sub = X_tab[eval_indices]
        X_imp = X_sub.copy()
        bad = ~np.isfinite(X_imp)
        if np.any(bad):
            X_imp[bad] = np.take(med, np.where(bad)[1])
        X_nn = np.clip((X_imp - center) / scale, -5.0, 5.0).astype(np.float32)
        mkt_arr = np.full(len(eval_indices), m_id, dtype=np.int64)
        X_gb = np.column_stack([X_sub, mkt_arr]).astype(np.float32)

        net_outs = [_eval_sniper_net(seqs, X_nn, mkt_arr, st) for st in sw["nets"]]
        net_b = np.mean([o_[0] for o_ in net_outs], axis=0)
        net_s = np.mean([o_[1] for o_ in net_outs], axis=0)
        net_tp = np.mean([o_[2] for o_ in net_outs], axis=0)
        lgb_b = np.mean([_eval_trees(X_gb, t, is_xgb=False) for t in sw["lgbs_b"]], axis=0)
        xgb_b = np.mean([_eval_trees(X_gb, t, is_xgb=True) for t in sw["xgbs_b"]], axis=0)
        lgb_s = np.mean([_eval_trees(X_gb, t, is_xgb=False) for t in sw["lgbs_s"]], axis=0)
        prior_b, prior_s = _sniper_domain_prior(X_sub, mkt_arr, idx_map)

        meta = sw["mkt_meta"][m_id]
        raw_b = np.column_stack([net_b, lgb_b, xgb_b, prior_b]) @ meta["wb"]
        raw_s = np.column_stack([net_s, lgb_s, prior_s]) @ meta["ws"]
        cb_c, cb_i = float(meta["cal_b"][0]), float(meta["cal_b"][1])
        cs_c, cs_i = float(meta["cal_s"][0]), float(meta["cal_s"][1])
        cal_pb = 1.0 / (1.0 + np.exp(-(raw_b * cb_c + cb_i))) if cb_c > 0 else raw_b
        cal_ps = 1.0 / (1.0 + np.exp(-(raw_s * cs_c + cs_i))) if cs_c > 0 else raw_s

        thr = meta["thr"]
        last_b_dt = date.fromisoformat(b["dates"][-1])
        req_cols = ("s5", "rsi5", "vol_z20", "dist200_z", "comp5", "tnx_d5") + (("skew_high",) if mkt in ("spy", "qqq") else ())
        mkt_map: dict[str, dict[str, Any]] = {}
        for k_i, idx in enumerate(eval_indices):
            d_s = dates[idx]
            dt_obj = last_b_dt if d_s == "next_open" else date.fromisoformat(d_s)
            q_d = "9999-12-31" if d_s == "next_open" else d_s
            c_idx = bisect_left(all_dates, q_d) - 1
            is_blind = bool(
                c_idx < 0
                or (dt_obj - date.fromisoformat(all_dates[c_idx])).days > 14
                or any(not math.isfinite(float(X_sub[k_i, idx_map[col_k]])) for col_k in req_cols if col_k in idx_map)
            )
            mkt_map[d_s] = {
                "p_sniper_buy": float(cal_pb[k_i]),
                "p_sniper_sell": float(cal_ps[k_i]),
                "p_tp_5d": float(net_tp[k_i]),
                "buy_q965": thr["buy_q965"],
                "buy_q975": thr["buy_q975"],
                "buy_q985": thr["buy_q985"],
                "sell_q985": thr["sell_q985"],
                "sell_q99": thr["sell_q99"],
                "blind": is_blind,
                "source": "live_numpy_sniper",
            }
        out_by_mkt[mkt] = mkt_map
    return out_by_mkt


def get_sniper_live_map(root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    sw = load_sniper_weights()
    if sw is None:
        return {}
    path = db_path(root)
    if not path.is_file():
        return {}
    from forecast_log.champion import CORE_INDEX_BAR_SYMBOLS, CORE_INDEX_MARKETS

    conn = connect(path)
    try:
        sym_ph = ", ".join("?" for _ in CORE_INDEX_BAR_SYMBOLS)
        mkt_ph = ", ".join("?" for _ in CORE_INDEX_MARKETS)
        fp_row = conn.execute(
            f"SELECT MAX(date), COUNT(*), MAX(fetched_at) FROM bars WHERE symbol IN ({sym_ph})",
            CORE_INDEX_BAR_SYMBOLS,
        ).fetchone()
        sig_row = conn.execute(
            f"SELECT MAX(date), COUNT(*) FROM signals WHERE market IN ({mkt_ph})",
            CORE_INDEX_MARKETS,
        ).fetchone()
    finally:
        conn.close()
    key = (str(root.resolve()), f"sniper:{tuple(fp_row) if fp_row else None}:{tuple(sig_row) if sig_row else None}")
    cached = _SNIPER_LIVE_CACHE.get(key)
    if cached is not None:
        return cached
    res = _compute_sniper_live_tail(root, sw, tail_k=25)
    if len(_SNIPER_LIVE_CACHE) >= 4:
        _SNIPER_LIVE_CACHE.pop(next(iter(_SNIPER_LIVE_CACHE)))
    _SNIPER_LIVE_CACHE[key] = res
    return res


def get_sniper_day(root: Path, market: str, date_str: str) -> dict[str, Any] | None:
    sw = load_sniper_weights()
    if sw is None:
        return None
    eff_mkt = "qqq" if market == "ndx" else market
    oos = sw["oos_lookup"].get((eff_mkt, date_str))
    if oos is not None:
        return oos
    return get_sniper_live_map(root).get(eff_mkt, {}).get(date_str)
