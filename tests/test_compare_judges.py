import unittest

from compare_judges import compare


def grade(task_id, score, statuses, n=1):
    return dict(metadata={"task_id": task_id}, model_output="answer", rubrics=["criterion"] * n,
                score=score, requirement_status=statuses)


class CompareJudgesTest(unittest.TestCase):
    def test_macro_weights_tasks_equally_and_pairs_by_id(self):
        first = [grade("a", 1, ["yes"]), grade("b", 0, ["yes", "no", "no"], 3)]
        second = [grade("b", 1, ["yes"] * 3, 3), grade("a", 0, ["NO"])]
        report = compare(first, second)
        self.assertEqual(report["solving_rate"], [0.5, 0.5])
        self.assertEqual(report["flips"], {"pass_to_fail": ["a"], "fail_to_pass": ["b"]})
        self.assertEqual(report["macro_rubric_pass_rate"], [2/3, 0.5])

    def test_incomplete_pair_does_not_drop_binary_scores(self):
        first = [grade(1, 0, []), grade(2, 0, ["maybe"]), grade(3, 1, ["yes"], 2)]
        second = [grade(1, 1, ["yes"]), grade(2, 0, ["no"]), grade(3, 1, ["yes", "yes"], 2)]
        report = compare(first, second)
        self.assertEqual(report["solving_rate"], [1/3, 2/3])
        self.assertEqual(report["rubric_pairs"], 0)
        self.assertEqual(report["macro_rubric_pass_rate"], [None, None])
        self.assertEqual(report["excluded_from_rubric_comparison"], [1, 2, 3])

    def test_conflicts_keep_recorded_score_and_ignore_blank_criteria(self):
        row = grade("a", 0, [" YES "])
        row["rubrics"] = [{"rubric_criteria": "check"}, " "]
        report = compare([row], [dict(row, score=1)])
        self.assertEqual(report["score_status_conflicts"], [["a"], []])
        self.assertEqual(report["solving_rate"], [0, 1])
        self.assertEqual(report["macro_rubric_pass_rate"], [1, 1])

    def test_refuses_unpaired_or_changed_inputs(self):
        row = grade("a", 1, ["yes"])
        for other in ([], [row, row], [grade("b", 1, ["yes"])],
                      [dict(row, model_output="changed")], [dict(row, rubrics=["new"])],
                      [dict(row, messages=["changed"])], [dict(row, score=2)]):
            with self.subTest(other=other), self.assertRaises(ValueError):
                compare([row], other)
