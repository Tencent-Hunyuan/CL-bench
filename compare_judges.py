"""Compare two CL-bench graded JSONL files for the same model outputs."""

import argparse
import json
from statistics import mean

from eval import get_task_id, load_jsonl


def index_tasks(rows):
    tasks = {}
    for row in rows:
        key = get_task_id(row)
        if type(key) not in (int, str) or key in ("", -1) or key in tasks:
            raise ValueError(f"Missing or duplicate task ID: {key!r}")
        if type(row.get("score")) is not int or row["score"] not in (0, 1):
            raise ValueError(f"Expected a binary score for task {key!r}")
        if not isinstance(row.get("model_output"), str) or not isinstance(row.get("rubrics"), list):
            raise ValueError(f"Missing model output or rubrics for task {key!r}")
        tasks[key] = row
    return tasks


def rubric_fraction(row):
    # eval.py leaves blank criteria out of the judge prompt.
    criteria = (r.get("rubric_criteria", "") if isinstance(r, dict) else str(r)
                for r in row["rubrics"])
    count = sum(bool(c.strip()) for c in criteria)
    statuses = row.get("requirement_status")
    if not count or not isinstance(statuses, list) or len(statuses) != count:
        return None
    answers = [str(status).strip().lower() for status in statuses]
    if any(answer not in ("yes", "no") for answer in answers):
        return None
    return answers.count("yes") / count


def compare(first, second):
    left, right = index_tasks(first), index_tasks(second)
    if not left or left.keys() != right.keys():
        raise ValueError("Both files must cover the same nonempty set of task IDs")

    flips = {"pass_to_fail": [], "fail_to_pass": []}
    excluded = []
    conflicts = [[], []]
    pairs = []
    for key, a in left.items():
        b = right[key]
        for field in ("model_output", "rubrics", "messages"):
            if a.get(field) != b.get(field):
                raise ValueError(f"Different {field} for task {key!r}")
        if a["score"] != b["score"]:
            flips["pass_to_fail" if a["score"] else "fail_to_pass"].append(key)

        fractions = [rubric_fraction(a), rubric_fraction(b)]
        for row, fraction, ids in zip((a, b), fractions, conflicts):
            if fraction is not None and row["score"] != int(fraction == 1):
                ids.append(key)
        if None in fractions:
            excluded.append(key)
        else:
            pairs.append(fractions)

    return {
        "tasks": len(left),
        "solving_rate": [mean(row["score"] for row in tasks.values()) for tasks in (left, right)],
        "flips": flips,
        "rubric_pairs": len(pairs),
        "macro_rubric_pass_rate": [mean(column) for column in zip(*pairs)] if pairs else [None, None],
        "excluded_from_rubric_comparison": excluded,
        "score_status_conflicts": conflicts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", help="First judge's graded JSONL file")
    parser.add_argument("second", help="Second judge's graded JSONL file")
    args = parser.parse_args()
    try:
        report = compare(load_jsonl(args.first), load_jsonl(args.second))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
