from __future__ import annotations

import argparse
import json
import random
import time
import urllib.parse
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any


CREATORS = {
    "tico": {"uid": "478406692", "name": "Tico舔一口v"},
    "mengxiaoxi": {"uid": "625662374", "name": "萌小希的喵和汪"},
    "xiaoxiaoke": {"uid": "3537113089837303", "name": "小小可的快乐生活"},
    "xiguaba": {"uid": "358751284", "name": "西瓜爸很忙"},
    "yitong": {"uid": "481631251", "name": "一筒的饲养员"},
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def existing_sources(sources_root: Path, creator: str) -> set[str]:
    directory = sources_root / creator
    return {path.stem.split(".", 1)[0] for path in directory.glob("*.mp4")} if directory.is_dir() else set()


def seed_ids(sources_root: Path, creator: str) -> list[str]:
    return sorted(existing_sources(sources_root, creator))


def related(bvid: str, timeout: int) -> list[dict[str, Any]]:
    query = urllib.parse.urlencode({"bvid": bvid})
    url = f"https://api.bilibili.com/x/web-interface/archive/related?{query}"
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/138 Safari/537.36",
            "Referer": f"https://www.bilibili.com/video/{bvid}",
            "Accept": "application/json,text/plain,*/*",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if int(payload.get("code") or 0) != 0:
        raise RuntimeError(f"Bilibili response code={payload.get('code')} message={payload.get('message')}")
    return list(payload.get("data") or [])


def normalize(item: dict[str, Any], creator: str, discovered_from: str) -> dict[str, Any]:
    owner = item.get("owner") or {}
    return {
        "creator_id": creator,
        "creator_uid": str(owner.get("mid") or ""),
        "creator_name": str(owner.get("name") or CREATORS[creator]["name"]),
        "bvid": str(item.get("bvid") or ""),
        "title": str(item.get("title") or ""),
        "duration_sec": float(item.get("duration") or 0.0),
        "pubdate": int(item.get("pubdate") or 0),
        "description": str(item.get("desc") or ""),
        "url": f"https://www.bilibili.com/video/{item.get('bvid')}",
        "discovered_from": discovered_from,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover same-creator Bilibili videos through low-rate related-video traversal")
    parser.add_argument("--creator", choices=sorted(CREATORS), required=True)
    parser.add_argument("--sources-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--max-requests", type=int, default=25)
    parser.add_argument("--max-videos", type=int, default=120)
    parser.add_argument("--min-duration", type=float, default=8.0)
    parser.add_argument("--max-duration", type=float, default=360.0)
    parser.add_argument("--delay", type=float, default=1.5)
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()

    creator = args.creator
    target_uid = CREATORS[creator]["uid"]
    existing = existing_sources(args.sources_root, creator)
    discovered = {str(row["bvid"]): row for row in read_jsonl(args.output)}
    state = json.loads(args.state.read_text(encoding="utf-8")) if args.state.is_file() else {}
    visited = set(str(value) for value in state.get("visited", []))
    queued = deque(str(value) for value in state.get("queue", []) if str(value) not in visited)
    if not queued:
        queued.extend(seed for seed in seed_ids(args.sources_root, creator) if seed not in visited)

    requests_done = 0
    errors: list[dict[str, Any]] = list(state.get("errors", []))
    while queued and requests_done < args.max_requests and len(discovered) < args.max_videos:
        current = queued.popleft()
        if current in visited:
            continue
        try:
            items = related(current, args.timeout)
            requests_done += 1
            accepted = 0
            for item in items:
                owner = item.get("owner") or {}
                bvid = str(item.get("bvid") or "")
                duration = float(item.get("duration") or 0.0)
                if str(owner.get("mid") or "") != target_uid or not bvid:
                    continue
                if not args.min_duration <= duration <= args.max_duration:
                    continue
                row = normalize(item, creator, current)
                discovered.setdefault(bvid, row)
                if bvid not in visited and bvid not in queued:
                    queued.append(bvid)
                accepted += 1
            visited.add(current)
            print(
                f"[{requests_done}/{args.max_requests}] seed={current} related={len(items)} "
                f"same_creator={accepted} discovered={len(discovered)} queue={len(queued)}",
                flush=True,
            )
        except Exception as exc:
            errors.append({"bvid": current, "error": str(exc), "timestamp": time.time()})
            visited.add(current)
            print(f"request_error seed={current} error={exc}", flush=True)
        write_jsonl(args.output, sorted(discovered.values(), key=lambda row: (row["pubdate"], row["bvid"]), reverse=True))
        args.state.parent.mkdir(parents=True, exist_ok=True)
        args.state.write_text(
            json.dumps(
                {
                    "creator": creator,
                    "visited": sorted(visited),
                    "queue": list(queued),
                    "errors": errors[-50:],
                    "requests_total": int(state.get("requests_total") or 0) + requests_done,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        if queued and requests_done < args.max_requests:
            time.sleep(max(0.0, args.delay) + random.uniform(0.0, 0.4))

    new_rows = [row for row in discovered.values() if str(row["bvid"]) not in existing]
    print(
        f"Discovery complete creator={creator} total={len(discovered)} existing={len(existing)} "
        f"new_candidates={len(new_rows)} requests={requests_done} errors={len(errors)}"
    )


if __name__ == "__main__":
    main()
