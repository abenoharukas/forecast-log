"""新闻里的「意外」，而不是「出现」。

之前测「今天有没有 `inflation` 这个词」，那等于把预期内和超预期混在一起——市场定价的是
后者。这个模块只问一件事：**这一天的标题里，有没有一条新发生的、超出此前预期的事情，
会改变美股未来 5 个交易日的方向。**

输出只有两类东西：
- `surprise`：none / mild / strong（是否超出预期）
- `direction`：bullish / bearish / ambiguous（对美股偏多还是偏空）

它仍然不是概率，也不预测点位。标签能不能用，由「信号日上的精确率」检验决定。
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timezone
from pathlib import Path

from forecast_log.agent.env import merged_env
from forecast_log.agent.llm import LLM, OpenAICompatLLM

PROMPT_VERSION = "surprise-v1"
BATCH_DAYS = 12
MAX_TITLES = 22

SYSTEM = """You extract market-moving surprises from a day's news headlines. You never forecast prices.

For each day decide:
- "surprise": "none" | "mild" | "strong"
  = is there a NEW development that was not already expected? Routine reporting, scheduled
    data releases matching expectations, and follow-ups on old stories are "none".
- "direction": "bullish" | "bearish" | "ambiguous"
  = direction for US equities over the next week if this surprise is the dominant driver.
- "evidence": one headline phrase, copied verbatim, that carries the surprise.
- "category": "monetary" | "inflation" | "growth" | "credit" | "geopolitics" | "trade" | "other"

Rules:
- Judge surprise from the text only. Phrases like "as expected", "unchanged", "in line with
  forecasts", "had been widely anticipated" mean "none".
- Words like "unexpectedly", "surprise", "shock", "first time since", "emergency",
  "worse than expected", "beat estimates" indicate surprise — record the direction carefully.
- A day with only geopolitical violence is usually "ambiguous" unless it moves oil or credit.
- Do not output probabilities. Do not mention price levels.

Return JSON: {"days": [{"as_of": "YYYY-MM-DD", "surprise": ..., "direction": ..., "category": ..., "evidence": "..."}]}"""


def label_dir(root: Path) -> Path:
    return root / "artifacts" / "surprise"


def day_path(root: Path, day: str) -> Path:
    return label_dir(root) / f"{day}.json"


def _titles(root: Path, day: str) -> list[str]:
    from forecast_log.db import get_news_fetch

    try:
        cached = get_news_fetch(root, date.fromisoformat(day))
    except ValueError:
        cached = None
    if cached and cached.get("documents"):
        titles = [str(d.get("title", "")).strip() for d in cached["documents"] if d.get("title")]
        if titles:
            return titles[:MAX_TITLES]

    path = root / "data" / "news" / f"{day}.json"
    if not path.is_file():
        return []
    try:
        record = json.loads(path.read_text())
    except json.JSONDecodeError:
        return []
    return [d.get("title", "") for d in record.get("documents", []) if d.get("title")][:MAX_TITLES]


def _prompt(batch: dict[str, list[str]]) -> str:
    lines = ["Extract the surprise for each day. Same order, one object per day.", ""]
    for day, titles in batch.items():
        lines.append(f"### {day}")
        lines.extend(f"- {title[:200]}" for title in titles)
        lines.append("")
    lines.append("Return the JSON object now.")
    return "\n".join(lines)


def _parse(content: str, expected: list[str]) -> list[dict]:
    text = content or ""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object")
    body = json.loads(text[start : end + 1])
    out = []
    for entry in body.get("days") or []:
        day = str(entry.get("as_of", "")).strip()
        if day not in expected:
            continue
        surprise = str(entry.get("surprise", "none")).lower()
        direction = str(entry.get("direction", "ambiguous")).lower()
        out.append(
            {
                "as_of": day,
                "surprise": surprise if surprise in ("none", "mild", "strong") else "none",
                "direction": direction if direction in ("bullish", "bearish", "ambiguous") else "ambiguous",
                "category": str(entry.get("category", "other"))[:20],
                "evidence": str(entry.get("evidence", ""))[:200],
            }
        )
    return out


def run(
    root: Path,
    days: list[date],
    llm: LLM | None = None,
    workers: int = 5,
    limit: int | None = None,
    overwrite_days: set[str] | None = None,
) -> dict:
    from forecast_log.db import existing_news_label_dates, save_news_labels

    overwrite = overwrite_days or set()
    done = existing_news_label_dates(root, prompt_version=PROMPT_VERSION)
    todo = [day for day in days if day.isoformat() in overwrite or day.isoformat() not in done]
    if limit:
        todo = todo[:limit]
    stats = {"todo": len(todo), "days": 0, "failed": 0, "cost_usd": 0.0, "errors": []}
    if not todo:
        return stats
    if llm is None:
        env = merged_env(root)
        if env.get("DEEPSEEK_API_KEY"):
            from forecast_log import providers

            llm = providers.build(env.get("DEEPSEEK_MODEL") or "deepseek-chat", root, env=env)
        else:
            llm = OpenAICompatLLM.from_env(env)
    batch: dict[str, list[str]] = {}
    for day in todo:
        titles = _titles(root, day.isoformat())
        if titles:
            batch[day.isoformat()] = titles
    keys = list(batch)
    chunks = [{k: batch[k] for k in keys[i : i + BATCH_DAYS]} for i in range(0, len(keys), BATCH_DAYS)]

    def one(chunk: dict[str, list[str]]):
        try:
            reply = llm.chat(
                [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": _prompt(chunk)},
                ],
                temperature=0.0,
                max_tokens=6000,
            )
            return chunk, reply
        except Exception as error:
            return chunk, error

    from concurrent.futures import ThreadPoolExecutor

    model_name = getattr(llm, "name", "deepseek-chat")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for chunk, result in pool.map(one, chunks):
            if isinstance(result, Exception):
                stats["failed"] += len(chunk)
                stats["errors"].append(f"{min(chunk)}: {type(result).__name__}: {result}")
                continue
            try:
                labeled = _parse(result.content or "", list(chunk))
            except Exception as error:
                stats["failed"] += len(chunk)
                stats["errors"].append(f"{min(chunk)}: parse {error}")
                continue
            stats["cost_usd"] += result.usage.cost_usd
            now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
            usage_json = result.usage.to_json()
            records = [
                {
                    "as_of": entry["as_of"],
                    "model": model_name,
                    "prompt_version": PROMPT_VERSION,
                    "label": {k: v for k, v in entry.items() if k != "as_of"},
                    "meta": {
                        "headlines_used": len(chunk.get(entry["as_of"], [])),
                        "usage": usage_json,
                    },
                    "generated_at": now_iso,
                }
                for entry in labeled
            ]
            stats["days"] += save_news_labels(root, records)
    return stats


def export_jsonl(root: Path, path: Path | None = None) -> Path:
    """从 `news_labels` 表导出单文件 JSONL 快照（仅按需备份使用）。"""
    target = path or (root / "artifacts" / "surprise.jsonl")
    rows = load(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w") as handle:
        for day in sorted(rows):
            label = rows[day]
            handle.write(json.dumps({"as_of": day, **label}, ensure_ascii=False) + "\n")
    return target


def load_compact(root: Path) -> dict[str, dict]:
    return load(root)


def load(root: Path) -> dict[str, dict]:
    from forecast_log.db import load_news_labels

    db_rows = load_news_labels(root, prompt_version=PROMPT_VERSION)
    if db_rows:
        return {
            r["as_of"]: {
                **r["label"],
                "model": r["model"],
                "prompt_version": r["prompt_version"],
            }
            for r in db_rows
        }
    path = root / "artifacts" / "surprise.jsonl"
    if path.is_file():
        out: dict[str, dict] = {}
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            day = row.pop("as_of", None)
            if day:
                out[day] = row
        if out:
            return out
    out = {}
    for p in label_dir(root).glob("????-??-??.json"):
        try:
            record = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        out[record["as_of"]] = record["label"]
    return out
