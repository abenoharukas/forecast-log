"""双模型群聊研判（DeepSeek × Qwen）：基于当前、近 5 天、近 30 天、近 3 个月行情上下文轮流对话。

核心流程：
1. `build_market_context(root, market)`：从本地 `bars` 与 `signals` 提取当前（最新交易日）、最近 5 天、
   最近 30 天、最近 3 个月的客观行情摘要，不引入外部慢请求。
2. `run_group_chat_stream(...)`：
   - 新会话首条写入 `context` 消息落库；若有用户输入则追加 `user` 消息落库。
   - 默认 3 轮/人（共 6 条 AI 消息）：DeepSeek 与 Qwen 交替发言，围绕「今天偏买入、卖出还是观望」辩论收敛。
   - 每生成一条消息立即写入 `data/forecast.db` 的 `chat_messages` 表，并通过生成器实时推送给前端。
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from forecast_log import providers
from forecast_log.agent.env import merged_env
from forecast_log.agent.llm import LLM
from forecast_log.artifacts_db import DEFAULT_INSTRUMENTS, load_cross_market
from forecast_log.db import append_chat_message, get_chat_thread, get_series

MARKET_LABELS = {
    "ndx": "Nasdaq-100 (^NDX)",
    "spy": "S&P 500 (SPY)",
    "qqq": "QQQ (纳指100 ETF)",
    "ssec": "A股 · 上证综指 (000001.SS)",
}

STANCE_RE = re.compile(r"【\s*(买入|卖出|观望|BUY|SELL|HOLD)\s*】", re.IGNORECASE)


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val * 100:.2f}%"


def _window_stats(bars: list, count: int) -> dict | None:
    if not bars:
        return None
    sub = bars[-count:] if len(bars) >= count else list(bars)
    if not sub:
        return None
    first_bar = sub[0]
    last_bar = sub[-1]
    # 区间基准价优先取窗口前一日收盘价，若已在序列最前端则取首日开盘/收盘价
    start_idx = len(bars) - len(sub)
    base_close = (
        bars[start_idx - 1].close
        if start_idx > 0
        else (first_bar.open if first_bar.open is not None else first_bar.close)
    )
    ret = (last_bar.close / base_close - 1.0) if base_close else 0.0
    highs = [b.high if b.high is not None else b.close for b in sub]
    lows = [b.low if b.low is not None else b.close for b in sub]
    hi = max(highs)
    lo = min(lows)
    pos = ((last_bar.close - lo) / (hi - lo)) if hi > lo else 0.5
    up_days = 0
    for i, b in enumerate(sub):
        prev = bars[start_idx + i - 1].close if (start_idx + i) > 0 else (b.open or b.close)
        if b.close >= prev:
            up_days += 1
    avg_close = sum(b.close for b in sub) / len(sub)
    return {
        "sessions": len(sub),
        "from_date": first_bar.date.isoformat(),
        "to_date": last_bar.date.isoformat(),
        "return": ret,
        "high": hi,
        "low": lo,
        "range_pos": pos,
        "up_days": up_days,
        "avg_close": avg_close,
    }


def build_market_context(root: Path, market: str) -> dict:
    """构造精简四档上下文：当前（最新交易日）、最近 5 天、最近 30 天（约 22 交易日）、最近 3 个月（约 63 交易日）。"""
    from forecast_log.stock_signals import STOCK_REGISTRY, compute_stock_forecast, resolve_any_stock_slug

    stock_slug = resolve_any_stock_slug(market)
    if stock_slug is not None:
        mkt = stock_slug
        symbol = STOCK_REGISTRY[stock_slug]["symbol"]
        label = STOCK_REGISTRY[stock_slug]["full_name"]
    else:
        mkt = market if market in DEFAULT_INSTRUMENTS else "spy"
        symbol = DEFAULT_INSTRUMENTS[mkt]
        label = MARKET_LABELS.get(mkt, symbol)

    series = get_series(root, symbol)
    if series is None or not series.bars:
        return {
            "market": mkt,
            "symbol": symbol,
            "as_of": "",
            "text": f"标的：{label}\n暂无本地行情数据，请先点击顶部「刷新行情」。",
        }

    bars = list(series.bars)
    latest = bars[-1]
    prev_close = bars[-2].close if len(bars) >= 2 else (latest.open or latest.close)
    day_ret = (latest.close / prev_close - 1.0) if prev_close else 0.0
    o = latest.open if latest.open is not None else latest.close
    h = latest.high if latest.high is not None else latest.close
    l = latest.low if latest.low is not None else latest.close
    status_str = "已收盘" if latest.is_closed else "盘中未收盘"

    # 读取最新高低频模型与规则信号（辅助参考）
    sig_line = ""
    cross = compute_stock_forecast(root, stock_slug, auto_fetch=False) if stock_slug is not None else load_cross_market(root, mkt, _include_cross_ref=True)
    if cross and cross.get("latest"):
        lat_sig = cross["latest"]
        if lat_sig.get("flag"):
            flag_str = "触发买入信号 (BUY)"
        elif lat_sig.get("sell_flag"):
            flag_str = "触发卖出信号 (SELL)"
        else:
            flag_str = "观望 / 无信号 (NO SIGNAL)"
        score = lat_sig.get("score")
        thresh = lat_sig.get("threshold")
        sell_thresh = lat_sig.get("sell_threshold")
        if score is not None and thresh is not None:
            sell_part = f" / 卖出阈值 {sell_thresh:.3f}" if sell_thresh is not None else ""
            sig_line = f"量化因子参考：{flag_str}（合成得分 {score:.3f} / 买入阈值 {thresh:.3f}{sell_part}）"
        else:
            sig_line = f"量化因子参考：{flag_str}"
        ch_lat = (cross.get("champion") or {}).get("latest")
        if ch_lat:
            hf_sig = ch_lat.get("high_freq_signal") or ch_lat.get("signal") or "HOLD"
            lf_sig = ch_lat.get("low_freq_signal") or ("BUY" if ch_lat.get("sniper_signal") == "SNIPER_BUY" else "SELL" if ch_lat.get("sniper_signal") == "SNIPER_SELL" else "HOLD")
            p5_val = ch_lat.get("p_up_5d")
            p5_txt = f"，5d看涨概率 {p5_val * 100:.1f}%" if p5_val is not None else ""
            rw = ch_lat.get("risk_wall") or {}
            rw_txt = f" | {rw['summary_cn']}" if rw.get("summary_cn") else ""
            sig_line += f"；AI 模型：高频模式={hf_sig} / 低频模式={lf_sig}{p5_txt}{rw_txt}"

    w5 = _window_stats(bars, 5)
    w30 = _window_stats(bars, 22)   # 最近约 30 个自然日 ≈ 22 个交易日
    w90 = _window_stats(bars, 63)   # 最近约 3 个月 ≈ 63 个交易日

    # 最近 5 个交易日逐日表现
    recent5_parts = []
    start5 = max(0, len(bars) - 5)
    for idx in range(start5, len(bars)):
        b = bars[idx]
        pc = bars[idx - 1].close if idx > 0 else (b.open or b.close)
        r = (b.close / pc - 1.0) if pc else 0.0
        recent5_parts.append(f"{b.date.isoformat()[5:]} {b.close:.2f}({_fmt_pct(r)})")

    ext_line = None
    if mkt in ("spy", "qqq"):
        try:
            from forecast_log.yahoo import fetch_extended_hours

            ext_data = fetch_extended_hours(symbol, timeout=5.0)
            ext_price = ext_data.get("extended_price")
            ext_pct = ext_data.get("extended_change_pct")
            reg_close = ext_data.get("regular_close")
            ext_sess = ext_data.get("extended_session")
            if ext_price is not None and ext_pct is not None and reg_close is not None and ext_sess in ("pre", "post"):
                sess_cn = "盘后" if ext_sess == "post" else "盘前"
                t_et = ext_data.get("extended_time_et") or ""
                ext_line = (
                    f"   美股{sess_cn}实时情绪（{t_et}）：最新 {ext_price:.2f}"
                    f"（较正股收盘 {reg_close:.2f} {_fmt_pct(ext_pct)}），仅作情绪与预期跳空参考"
                )
        except Exception:
            pass

    lines = [
        f"【标的】{label} · 基准日 {latest.date.isoformat()}（{status_str}）",
        (
            f"1. 当前盘面：{latest.date.isoformat()} 收/现价 {latest.close:.2f}（当日 {_fmt_pct(day_ret)}），"
            f"开 {o:.2f} / 高 {h:.2f} / 低 {l:.2f}"
            + (f"；{sig_line}" if sig_line else "")
        ),
    ]
    if ext_line:
        lines.append(ext_line)
    if w5:
        lines.append(
            f"2. 最近 5 天（{w5['from_date']} → {w5['to_date']}，{w5['sessions']} 个交易日）："
            f"累计 {_fmt_pct(w5['return'])}，高 {w5['high']:.2f} / 低 {w5['low']:.2f}，"
            f"收涨 {w5['up_days']}/{w5['sessions']} 天；逐日：{' · '.join(recent5_parts)}"
        )
    if w30:
        vs_ma20 = (latest.close / w30["avg_close"] - 1.0) if w30["avg_close"] else 0.0
        lines.append(
            f"3. 最近 30 天（{w30['from_date']} → {w30['to_date']}，{w30['sessions']} 个交易日）："
            f"累计 {_fmt_pct(w30['return'])}，区间高 {w30['high']:.2f} / 低 {w30['low']:.2f}，"
            f"均价 {w30['avg_close']:.2f}（现价偏离 {_fmt_pct(vs_ma20)}），处于区间 {w30['range_pos'] * 100:.0f}% 分位"
        )
    if w90:
        lines.append(
            f"4. 最近 3 个月（{w90['from_date']} → {w90['to_date']}，{w90['sessions']} 个交易日）："
            f"累计 {_fmt_pct(w90['return'])}，区间高 {w90['high']:.2f} / 低 {w90['low']:.2f}，"
            f"处于 3 个月区间 {w90['range_pos'] * 100:.0f}% 分位"
        )

    # 5. 宏观日历与跨资产参考（用于 5 日涨跌辅助研判）
    try:
        from forecast_log.news_feed import load_news_bundle

        bundle = load_news_bundle(root, market=mkt, limit=8, cached=True)
        cal_events = (bundle.get("macro_calendar") or {}).get("events") or []
        cal_parts = [
            f"{ev['key'].upper()} {ev['next_date']}({ev['days_away']}天后·{ev['window_status']})"
            for ev in cal_events
            if ev.get("next_date") is not None
        ]
        short_names = {
            "^TNX": "10Y美债 ^TNX",
            "TLT": "20Y+美债 TLT",
            "DX-Y.NYB": "美元 DXY",
            "HYG/TLT": "信用 HYG/TLT",
            "^VIX": "恐慌 VIX",
        }
        asset_parts = []
        for a in (bundle.get("cross_assets") or [])[:5]:
            sym = a["symbol"]
            name = short_names.get(sym, sym)
            c5 = a.get("chg_5d")
            c20 = a.get("chg_20d")
            if a.get("unit") == "diff":
                # ^TNX 单位为百分点，乘以 100 才是真实基点 bp（如 -0.22 -> -22bp）
                c5_str = f"{c5 * 100:+.0f}bp" if c5 is not None else "—"
                c20_str = f" / 20d {c20 * 100:+.0f}bp" if c20 is not None else ""
                asset_parts.append(f"{name} {a['close']:.2f}%(5d {c5_str}{c20_str})")
            else:
                c5_str = f"{'+' if c5 >= 0 else ''}{c5:.2f}%" if c5 is not None else "—"
                asset_parts.append(f"{name} {a['close']}(5d {c5_str})")
        pos_ref = bundle.get("short_positioning") or {}
        pos_bits = []
        if pos_ref.get("us"):
            u = pos_ref["us"]
            z_str = f" (Z20 {u['z20']:+.2f})" if u.get("z20") is not None else ""
            pos_bits.append(f"昨日全美反向ETF做空比 {u['ratio_pct']:.2f}%{z_str}")
        if pos_ref.get("skew"):
            sk = pos_ref["skew"]
            pos_bits.append(
                f"昨日^SKEW {sk['close']:.1f}" + (" [≥145尾部警戒]" if sk.get("veto_active") else "")
            )
        if cal_parts or asset_parts or pos_bits:
            ref_bits = []
            if cal_parts:
                ref_bits.append("宏观日历：" + "；".join(cal_parts))
            if asset_parts:
                ref_bits.append("开盘前跨资产(5因子已收盘前值)：" + " · ".join(asset_parts))
            if pos_bits:
                ref_bits.append("做空与尾部期权：" + " · ".join(pos_bits))
            lines.append("5. 宏观与跨资产参考：" + " | ".join(ref_bits))

        news_items = (bundle.get("news") or {}).get("items") or []
        llm_ind = bundle.get("llm_indicators") or {}
        llm_bits = []
        ds_ind = llm_ind.get("deepseek")
        if ds_ind:
            llm_bits.append(
                f"DeepSeek({ds_ind['as_of']}): {ds_ind.get('primary_family_cn', '常规噪音')}"
                + (f" [被迫方: {ds_ind['forced_actor']} · 验证: {ds_ind['verify_metric']}]" if ds_ind.get("actionable") else "")
            )
        qw_ind = llm_ind.get("qwen")
        if qw_ind:
            llm_bits.append(
                f"Qwen({qw_ind['as_of']}): {qw_ind.get('primary_family_cn', '常规噪音')} (冲击度 {float(qw_ind.get('shock_score') or 0.0):.2f})"
            )
        if news_items or llm_bits:
            from forecast_log.inefficiency import filter_actionable_titles

            kw = bundle.get("keywords") or {}
            kept_titles, dropped_titles = filter_actionable_titles([it["title"] for it in news_items[:15]])
            mech_fams = "、".join(kw.get("active_families_cn") or []) or "无被迫交易机制（纯媒体噪音）"
            kw_note = f"四大家族机制：{mech_fams}（已过滤 {len(dropped_titles)} 条常规股评/杂讯）"
            llm_prefix = ("AI被迫交易归因：" + "；".join(llm_bits) + " | ") if llm_bits else ""
            kept_set = set(kept_titles)
            clean_items = [it for it in news_items[:12] if " ".join(str(it.get("title") or "").split()).strip() in kept_set]
            headlines_str = (
                "；".join(
                    f"[{str(it.get('published_at') or '')[:10]}] {it['title'][:90]}"
                    for it in clean_items[:4]
                )
                or "近期无具明确被迫交易对手方的结构性事件"
            )
            lines.append(f"6. 最新新闻参考（{llm_prefix}{kw_note}）：{headlines_str}")

        poly = bundle.get("polymarket") or {}
        poly_items = poly.get("items") or []
        if poly_items:
            poly_parts = []
            for p in poly_items[:6]:
                prob_pct = f"{float(p.get('lead_prob') or 0.0) * 100:.1f}%"
                d24 = p.get("delta_24h")
                d24_str = f" Δ24h {d24 * 100:+.1f}%" if isinstance(d24, (int, float)) and abs(d24) >= 0.005 else ""
                vol = float(p.get("volume_24h") or 0.0)
                vol_str = f"${vol / 1e6:.2f}M" if vol >= 1e6 else f"${vol / 1e3:.0f}K" if vol >= 1e3 else f"${vol:.0f}"
                poly_parts.append(f"[{p.get('category_label', '')}] {p['title']} → {p.get('lead_label', 'Yes')} {prob_pct}{d24_str} (24h量 {vol_str})")
            lines.append("7. 预测市场赔率参考 (Polymarket)：" + "；".join(poly_parts))
    except Exception:
        pass

    return {
        "market": mkt,
        "symbol": symbol,
        "label": label,
        "as_of": latest.date.isoformat(),
        "text": "\n".join(lines),
    }


def extract_stance(text: str) -> str:
    m = STANCE_RE.search(text or "")
    if m:
        raw = m.group(1).upper()
        if raw in ("买入", "BUY"):
            return "BUY"
        if raw in ("卖出", "SELL"):
            return "SELL"
        if raw in ("观望", "HOLD"):
            return "HOLD"
    # 兜底检测首行倾向
    head = (text or "")[:60]
    if "偏向买入" in head or "建议买入" in head:
        return "BUY"
    if "偏向卖出" in head or "建议卖出" in head or "减仓" in head:
        return "SELL"
    if "观望" in head:
        return "HOLD"
    return ""


def _resolve_models(root: Path) -> tuple[str, str]:
    env = merged_env(root)
    deepseek_model = env.get("DEEPSEEK_MODEL") or "deepseek-chat"
    qwen_model = env.get("QWEN_MODEL") or "qwen3.8-flash"
    return deepseek_model, qwen_model


def _build_llm_messages(
    role: str,
    round_idx: int,
    total_rounds: int,
    history: list[dict],
) -> list[dict]:
    my_name = "DeepSeek" if role == "deepseek" else "Qwen"
    peer_name = "Qwen" if role == "deepseek" else "DeepSeek"
    persona = (
        "你注重中期趋势结构、30天/3个月分位与盈亏比纪律，敢于指出追高或抄底陷阱。"
        if role == "deepseek"
        else "你注重短线动量（当前与近5天节奏）、均值回归与仓位时机，善于捕捉转折信号与反驳盲点。"
    )
    is_final = round_idx == total_rounds

    system_prompt = (
        f"你是量化交易研讨群中的 {my_name}，正在与另一位 AI 分析师 {peer_name} 及人类交易员共同群聊研判。\n"
        f"角色定位：{persona}\n"
        "讨论目标：结合【当前、最近5天、最近30天、最近3个月】行情上下文以及群内消息，真正评判今天操作上**买入**好还是**卖出**好（若风险收益极不对称也可判**观望**，但请优先给出明确倾向）。\n"
        "发言要求：\n"
        "1. 开头必须用 `【买入】`、`【卖出】` 或 `【观望】` 标明你本轮的明确立场。\n"
        "2. 严禁泛泛引用媒体标题猜涨跌！若提及新闻，必须指出属于哪类定价偏差（被迫平仓/逼空、硬数据预期差、流动性失衡、波动率风控调仓）以及谁在被迫交易；说不出被迫对手方的标题一律视为噪音忽略。\n"
        "3. 仓位与止损必须严格服从上下文中确定性【风控墙】给出的 1/4 凯利/波动率上限与 2×ATR20 止损线，绝不允许主观喊超限仓位。\n"
        f"4. 这是第 {round_idx}/{total_rounds} 轮发言：直接回应 {peer_name} 或用户的最新观点，控制在 100～180 字以内，干脆利落像真实量化交易台。"
        + ("\n5. 本轮是最后一轮，请给出你最终拍板的操作结论、风控墙仓位上限与止损/止盈锚点。" if is_final else "")
    )

    transcript_lines = []
    for item in history:
        r = item["role"]
        if r == "context":
            transcript_lines.append(f"[盘面上下文]\n{item['content']}")
        elif r == "user":
            transcript_lines.append(f"[用户补充]：{item['content']}")
        elif r == "deepseek":
            transcript_lines.append(f"[DeepSeek]：{item['content']}")
        elif r == "qwen":
            transcript_lines.append(f"[Qwen]：{item['content']}")

    user_prompt = (
        "\n\n".join(transcript_lines)
        + f"\n\n请以 {my_name} 身份发表第 {round_idx}/{total_rounds} 轮群聊观点（开头带【买入】/【卖出】/【观望】）："
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def run_group_chat_stream(
    root: Path,
    market: str,
    thread_id: str | None = None,
    user_message: str = "",
    rounds: int = 3,
    llms: dict[str, LLM] | None = None,
) -> Iterator[dict]:
    """执行多模型轮流群聊并实时写入 SQLite，按事件流逐步产出字典。"""
    from forecast_log.stock_signals import resolve_any_stock_slug

    stock_slug = resolve_any_stock_slug(market)
    mkt = stock_slug if stock_slug is not None else (market if market in DEFAULT_INSTRUMENTS else "spy")
    rounds = max(1, min(int(rounds or 3), 5))
    user_text = (user_message or "").strip()

    ctx = build_market_context(root, mkt)
    as_of = ctx["as_of"]

    is_new = not thread_id
    tid = thread_id or f"{mkt}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
    existing = [] if is_new else get_chat_thread(root, tid)
    if not existing:
        is_new = True

    yield {
        "type": "thread",
        "thread_id": tid,
        "market": mkt,
        "as_of": as_of,
        "is_new": is_new,
    }

    if is_new:
        ctx_msg = append_chat_message(
            root,
            thread_id=tid,
            market=mkt,
            as_of=as_of,
            role="context",
            content=ctx["text"],
            model="system",
        )
        existing.append(ctx_msg)
        yield {"type": "message", "message": ctx_msg}

    if user_text:
        u_msg = append_chat_message(
            root,
            thread_id=tid,
            market=mkt,
            as_of=as_of,
            role="user",
            content=user_text,
            model="user",
        )
        existing.append(u_msg)
        yield {"type": "message", "message": u_msg}

    deepseek_model, qwen_model = _resolve_models(root)
    if llms is not None:
        ds_client = llms["deepseek"]
        qw_client = llms["qwen"]
    else:
        ds_client = providers.build(deepseek_model, root)
        qw_client = providers.build(qwen_model, root)

    speakers = (
        ("deepseek", deepseek_model, ds_client),
        ("qwen", qwen_model, qw_client),
    )
    total_steps = rounds * len(speakers)
    step = 0

    for r_idx in range(1, rounds + 1):
        for role, model_name, client in speakers:
            step += 1
            yield {
                "type": "thinking",
                "role": role,
                "model": model_name,
                "round": r_idx,
                "rounds": rounds,
                "step": step,
                "total_steps": total_steps,
            }
            prompt_msgs = _build_llm_messages(role, r_idx, rounds, existing)
            reply = client.chat(prompt_msgs, temperature=0.6, max_tokens=600)
            content = (reply.content or "").strip() or "【观望】（模型未返回有效文本）"
            stance = extract_stance(content)
            saved = append_chat_message(
                root,
                thread_id=tid,
                market=mkt,
                as_of=as_of,
                role=role,
                content=content,
                model=model_name,
                stance=stance,
            )
            existing.append(saved)
            yield {"type": "message", "message": saved}

    yield {"type": "done", "thread_id": tid, "total_messages": len(existing)}
