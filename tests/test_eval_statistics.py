import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import eval as cl_eval  # noqa: E402


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def make_run(tmp_path, solved=40, unsolved=40, failed=20):
    """100 tasks; the judge call failed for `failed` of them, so they are missing from the graded file."""
    tasks = [{"metadata": {"task_id": i, "context_category": "A"}} for i in range(solved + unsolved + failed)]
    graded = [{**t, "score": 1 if i < solved else 0} for i, t in enumerate(tasks[: solved + unsolved])]
    out = tmp_path / "graded.jsonl"
    write_jsonl(out, graded)
    return str(out), tasks


def test_solving_rate_counts_failed_judge_calls_as_zero(tmp_path, capsys):
    out, tasks = make_run(tmp_path)
    cl_eval.calculate_statistics(out, tasks)
    text = capsys.readouterr().out
    assert "Solving Rate: 0.4000 (40/100)" in text
    assert "Ungraded (judge call failed, counted as score 0): 20" in text


def test_category_totals_include_ungraded_tasks(tmp_path, capsys):
    out, tasks = make_run(tmp_path)
    cl_eval.calculate_statistics(out, tasks)
    assert "A: total=100, score_1=40, score_0=60, rate=0.4000" in capsys.readouterr().out


def test_fully_graded_run_is_unchanged(tmp_path, capsys):
    out, tasks = make_run(tmp_path, failed=0)
    cl_eval.calculate_statistics(out, tasks)
    text = capsys.readouterr().out
    assert "Solving Rate: 0.5000 (40/80)" in text
    assert "Ungraded" not in text
