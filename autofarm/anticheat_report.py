"""Aggregate labeled anti-cheat decisions from an existing local evidence file."""

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path


def summarize(lines: Iterable[str]) -> dict[str, int | float | None]:
    counts: Counter[tuple[bool, bool]] = Counter()
    seen: set[str] = set()
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"linha {number}: JSON inválido") from exc
        if not isinstance(row, dict) or row.keys() != {
            "case_id",
            "expected_alert",
            "observed_alert",
        }:
            raise ValueError(f"linha {number}: campos esperados: case_id e rótulos")
        case_id = row["case_id"]
        expected, observed = row["expected_alert"], row["observed_alert"]
        if not isinstance(case_id, str) or not case_id or case_id != case_id.strip():
            raise ValueError(f"linha {number}: case_id inválido")
        if case_id in seen:
            raise ValueError(f"linha {number}: case_id duplicado")
        if not isinstance(expected, bool) or not isinstance(observed, bool):
            raise ValueError(f"linha {number}: rótulos devem ser booleanos")
        seen.add(case_id)
        counts[expected, observed] += 1

    if not seen:
        raise ValueError("nenhum caso no arquivo")
    tp, tn = counts[True, True], counts[False, False]
    fp, fn = counts[False, True], counts[True, False]
    return {
        "cases": len(seen),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "false_negative_rate": fn / (fn + tp) if fn + tp else None,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Resume decisões do anti-cheat")
    parser.add_argument("path", type=Path, help="arquivo JSONL local em UTF-8")
    args = parser.parse_args(argv)
    try:
        with args.path.open(encoding="utf-8-sig") as lines:
            report = summarize(lines)
    except UnicodeDecodeError:
        parser.error("arquivo precisa estar em UTF-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, separators=(",", ":")))


if __name__ == "__main__":
    main()
