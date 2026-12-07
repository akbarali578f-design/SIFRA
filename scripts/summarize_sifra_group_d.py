"""Aggregate SIFRA user-scale, false-acceptance, and multi-user experiments."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

from summarize_sifra_group_a import load_json, read_last_tsv, split_metric, summarize


SCALES = (("D1", 100), ("D2", 1000), ("D3", 10000))
MODES = ("nodefense", "sifra")
SEEDS = (7, 42, 123)
SOURCES = ("transfer", "substitute")
D5_PATTERN = re.compile(
    r"D5-(user-\d{4})-B50000-E30-S42-(\d+)(?:_\d+)?$"
)


def load_scale_records(root: Path) -> list[dict[str, Any]]:
    records = []
    for group, candidate_count in SCALES:
        for mode in MODES:
            for seed in SEEDS:
                for source in SOURCES:
                    path = root / f"{group}-{mode}-S{seed}-{source}.json"
                    if not path.is_file():
                        raise RuntimeError(f"missing scale result: {path}")
                    record = load_json(path)
                    if record.get("candidate_count") != candidate_count:
                        raise RuntimeError(f"candidate count mismatch in {path}")
                    records.append(
                        {
                            "group": group,
                            "candidate_count": candidate_count,
                            "mode": mode,
                            "seed": seed,
                            "source": source,
                            "accepted": record.get("accepted"),
                            "attributed_user": record.get("attributed_user"),
                            "expected_user_rank": record.get("expected_user_rank"),
                            "score_gap": record.get("score_gap"),
                            "agreement": (record.get("expected_user_evidence") or {}).get(
                                "agreement"
                            ),
                            "p_value": (record.get("expected_user_evidence") or {}).get(
                                "p_value"
                            ),
                            "attribution_seconds": record.get("attribution_seconds"),
                            "total_seconds": record.get("total_seconds"),
                            "path": str(path),
                        }
                    )
    if len(records) != 36:
        raise RuntimeError(f"expected 36 scale records, found {len(records)}")
    return records


def load_null_records(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = []
    summary = {}
    for seed in SEEDS:
        path = root / f"D4-null-stress-S{seed}.json"
        if not path.is_file():
            raise RuntimeError(f"missing null-stress result: {path}")
        report = load_json(path)
        for source in SOURCES:
            result = report["sources"][source]
            records.append(
                {
                    "seed": seed,
                    "source": source,
                    "trials": result["trials"],
                    "false_accepts": result["false_accepts"],
                    "false_accept_rate": result["false_accept_rate"],
                    "seconds": result["seconds"],
                    "path": str(path),
                }
            )
    for source in SOURCES:
        chosen = [record for record in records if record["source"] == source]
        trials = sum(record["trials"] for record in chosen)
        false_accepts = sum(record["false_accepts"] for record in chosen)
        summary[source] = {
            "trials": trials,
            "false_accepts": false_accepts,
            "false_accept_rate": false_accepts / trials,
            "rule_of_three_upper_if_zero": 3.0 / trials if false_accepts == 0 else None,
        }
    return records, summary


def completed_d5_runs(root: Path) -> dict[str, Path]:
    selected: dict[str, tuple[int, Path]] = {}
    for run_dir in root.iterdir():
        if not run_dir.is_dir():
            continue
        match = D5_PATTERN.fullmatch(run_dir.name)
        if match is None:
            continue
        if not (run_dir / "sifra_v2_transfer_verification.json").is_file():
            print(f"skip incomplete: {run_dir.name}")
            continue
        if not (run_dir / "sifra_v2_substitute_verification.json").is_file():
            print(f"skip incomplete: {run_dir.name}")
            continue
        job_id = int(match.group(2))
        user_id = match.group(1)
        previous = selected.get(user_id)
        if previous is None or job_id > previous[0]:
            selected[user_id] = job_id, run_dir
    return {user: value[1] for user, value in selected.items()}


def multiuser_record(user_id: str, run_dir: Path) -> dict[str, Any]:
    transfer = load_json(run_dir / "sifra_v2_transfer_verification.json")
    substitute = load_json(run_dir / "sifra_v2_substitute_verification.json")
    train_files = list(run_dir.glob("train.*.log.tsv"))
    best_accuracy = None
    best_fidelity = None
    if train_files:
        row = read_last_tsv(train_files[0])
        key = next((name for name in row if "best_accuracy/fidelity" in name), None)
        best_accuracy, best_fidelity = split_metric(row.get(key) if key else None)
    return {
        "user_id": user_id,
        "run_dir": str(run_dir),
        "transfer_accepted": transfer.get("accepted"),
        "transfer_attributed_user": transfer.get("attributed_user"),
        "transfer_expected_user_rank": transfer.get("expected_user_rank"),
        "substitute_accepted": substitute.get("accepted"),
        "substitute_attributed_user": substitute.get("attributed_user"),
        "substitute_expected_user_rank": substitute.get("expected_user_rank"),
        "substitute_score_gap": substitute.get("score_gap"),
        "substitute_agreement": (substitute.get("expected_user_evidence") or {}).get(
            "agreement"
        ),
        "best_extracted_accuracy": best_accuracy,
        "best_fidelity": best_fidelity,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-a-root", type=Path, required=True)
    parser.add_argument("--group-d-root", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    args = parser.parse_args()

    scale_records = load_scale_records(args.result_root)
    null_records, null_summary = load_null_records(args.result_root)

    d5_runs = completed_d5_runs(args.group_d_root)
    expected_new_users = {"user-0236", "user-0350", "user-0478", "user-0737", "user-0947"}
    if set(d5_runs) != expected_new_users:
        raise RuntimeError(
            f"D5 matrix incomplete; missing={sorted(expected_new_users-set(d5_runs))}, "
            f"extra={sorted(set(d5_runs)-expected_new_users)}"
        )
    multiuser = [multiuser_record(user, d5_runs[user]) for user in sorted(d5_runs)]
    a3_user17 = args.group_a_root / "A3-sifra-s0.20-B50000-E30-S42-208063_1"
    if not a3_user17.is_dir():
        raise RuntimeError(f"missing reused user-0017 run: {a3_user17}")
    multiuser.append(multiuser_record("user-0017", a3_user17))
    multiuser.sort(key=lambda record: record["user_id"])

    scale_summary: dict[str, Any] = {}
    for group, candidate_count in SCALES:
        scale_summary[str(candidate_count)] = {}
        for source in SOURCES:
            scale_summary[str(candidate_count)][source] = {}
            for mode in MODES:
                chosen = [
                    record for record in scale_records
                    if record["group"] == group
                    and record["source"] == source
                    and record["mode"] == mode
                ]
                scale_summary[str(candidate_count)][source][mode] = {
                    "runs": len(chosen),
                    "accepted_count": sum(item["accepted"] is True for item in chosen),
                    "correct_rank1_count": sum(
                        item["expected_user_rank"] == 1 for item in chosen
                    ),
                    "score_gap": summarize(
                        [item["score_gap"] for item in chosen if item["score_gap"] is not None]
                    ),
                    "agreement": summarize(
                        [item["agreement"] for item in chosen if item["agreement"] is not None]
                    ),
                    "attribution_seconds": summarize(
                        [item["attribution_seconds"] for item in chosen]
                    ),
                }

    multi_summary = {
        "users": len(multiuser),
        "transfer_correct_rank1": sum(
            record["transfer_expected_user_rank"] == 1 for record in multiuser
        ),
        "substitute_correct_rank1": sum(
            record["substitute_expected_user_rank"] == 1 for record in multiuser
        ),
        "substitute_correct_accept": sum(
            record["substitute_accepted"] is True
            and record["substitute_attributed_user"] == record["user_id"]
            for record in multiuser
        ),
        "score_gap": summarize(
            [record["substitute_score_gap"] for record in multiuser]
        ),
        "agreement": summarize(
            [record["substitute_agreement"] for record in multiuser]
        ),
        "best_extracted_accuracy": summarize(
            [record["best_extracted_accuracy"] for record in multiuser]
        ),
    }

    args.result_root.mkdir(parents=True, exist_ok=True)
    with (args.result_root / "group_D_scale_runs.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scale_records[0]))
        writer.writeheader()
        writer.writerows(scale_records)
    with (args.result_root / "group_D_multiuser_runs.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(multiuser[0]))
        writer.writeheader()
        writer.writerows(multiuser)

    output = args.result_root / "group_D_summary.json"
    output.write_text(
        json.dumps(
            {
                "candidate_scale": scale_summary,
                "false_accept_stress": null_summary,
                "multiuser": multi_summary,
                "scale_runs": scale_records,
                "null_runs": null_records,
                "multiuser_runs": multiuser,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"scale records: {len(scale_records)}")
    print(f"null stress records: {len(null_records)}")
    print(f"multi-user records: {len(multiuser)}")
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
