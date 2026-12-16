#!/usr/bin/env python3
"""Flatten ML-1M records -> per-user samples aligned with llm4rerank schema."""
import json
import argparse
from collections import defaultdict
from pathlib import Path


def load(path):
    with open(path, encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            f.seek(0)
            return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--history-max", type=int, default=20,
                    help="每个用户最多保留多少条历史（取最近 N 条）")
    ap.add_argument("--candidates-per-user", type=int, default=10,
                    help="每个用户取最近多少条作为候选池")
    ap.add_argument("--user-fields", default="user_id,age,occupation",
                    help="放进 user_info 的用户字段")
    ap.add_argument("--item-fields", default="item_id,title,genre,year,score",
                    help="history_items / candidate_items 里每条保留的字段")
    args = ap.parse_args()

    user_fields = [x.strip() for x in args.user_fields.split(",") if x.strip()]
    item_fields = [x.strip() for x in args.item_fields.split(",") if x.strip()]

    records = load(args.input)
    by_user = defaultdict(list)
    for r in records:
        by_user[r["user_id"]].append(r)

    samples = []
    for uid, recs in by_user.items():
        recs.sort(key=lambda x: x.get("timestamp", 0))
        cand_recs = recs[-args.candidates_per_user:]
        hist_recs = recs[:-args.candidates_per_user]
        if args.history_max and len(hist_recs) > args.history_max:
            hist_recs = hist_recs[-args.history_max:]

        sample = {
            "user_info": {k: recs[0].get(k) for k in user_fields},
            "history_items": [
                {k: r.get(k) for k in item_fields} for r in hist_recs
            ],
            "candidate_items": [
                {k: r.get(k) for k in item_fields} for r in cand_recs
            ],
        }
        samples.append(sample)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(samples)} user samples -> {args.output}")
    print("example sample:")
    print(json.dumps(samples[0], ensure_ascii=False, indent=2)[:800])


if __name__ == "__main__":
    main()