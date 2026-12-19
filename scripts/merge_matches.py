#!/usr/bin/env python3
"""Merge chunked match JSON files from badapple-mc sweep-video into one sorted JSON."""

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path


def merge_chunks(chunk_paths: list[Path], allow_partial: bool = False) -> list[dict]:
    merged: list[dict] = []
    for p in chunk_paths:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"{p}: expected JSON list, got {type(data).__name__}")
        merged.extend(data)

    merged.sort(key=lambda item: int(item["frame"]))
    frames = [int(item["frame"]) for item in merged]

    counts = Counter(frames)
    dups = sorted(fr for fr, cnt in counts.items() if cnt > 1)

    gaps: list[int] = []
    if not allow_partial:
        if not frames:
            raise ValueError("no matches found across input chunks")
        expected_n = max(frames) + 1
        present = set(frames)
        gaps = [fr for fr in range(expected_n) if fr not in present]

    errors: list[str] = []
    if dups:
        sample = dups[:20]
        suffix = f" ... (+{len(dups) - 20} more)" if len(dups) > 20 else ""
        errors.append(f"duplicate frames ({len(dups)}): {sample}{suffix}")
    if gaps:
        sample = gaps[:20]
        suffix = f" ... (+{len(gaps) - 20} more)" if len(gaps) > 20 else ""
        errors.append(f"missing frames / gaps in 0..{max(frames)} ({len(gaps)}): {sample}{suffix}")

    if errors:
        raise ValueError("; ".join(errors))

    return merged


def run_selftest() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        c1 = root / "c1.json"
        c2 = root / "c2.json"
        c_dup = root / "c_dup.json"
        c_gap = root / "c_gap.json"

        c1.write_text(json.dumps([{"frame": 2}, {"frame": 0}]), encoding="utf-8")
        c2.write_text(json.dumps([{"frame": 1}, {"frame": 3}]), encoding="utf-8")
        c_dup.write_text(json.dumps([{"frame": 1}, {"frame": 4}]), encoding="utf-8")
        c_gap.write_text(json.dumps([{"frame": 0}, {"frame": 2}]), encoding="utf-8")

        # 1. Valid contiguous merge (out-of-order inputs)
        res = merge_chunks([c2, c1], allow_partial=False)
        assert [r["frame"] for r in res] == [0, 1, 2, 3], f"unexpected order: {res}"

        # 2. Duplicate rejection (both strict and allow_partial)
        for partial in (False, True):
            try:
                merge_chunks([c1, c2, c_dup], allow_partial=partial)
                raise AssertionError(f"expected duplicate failure (allow_partial={partial})")
            except ValueError as exc:
                assert "duplicate" in str(exc)

        # 3. Gap rejection when strict
        try:
            merge_chunks([c_gap], allow_partial=False)
            raise AssertionError("expected gap failure")
        except ValueError as exc:
            assert "missing" in str(exc) or "gaps" in str(exc)

        # 4. Gap allowed when allow_partial=True
        res_p = merge_chunks([c_gap], allow_partial=True)
        assert [r["frame"] for r in res_p] == [0, 2]

    print("merge_matches.py selftest: PASS (4/4 cases)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Merge chunked sweep-video JSON files into one sorted JSON."
    )
    ap.add_argument("--selftest", action="store_true", help="Run built-in unit self-test")
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="Skip 0..N-1 contiguity check (still rejects duplicates)",
    )
    ap.add_argument("out_json", nargs="?", help="Output JSON path")
    ap.add_argument("chunks", nargs="*", help="Input chunk JSON files")
    args = ap.parse_args(argv)

    if args.selftest:
        run_selftest()
        return 0

    if not args.out_json or not args.chunks:
        ap.error("usage: merge_matches.py [--allow-partial] out.json chunk1.json [chunk2.json ...]")

    try:
        merged = merge_chunks([Path(c) for c in args.chunks], allow_partial=args.allow_partial)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    tmp_path.replace(out_path)
    print(f"Merged {len(merged)} frames from {len(args.chunks)} chunk(s) -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
