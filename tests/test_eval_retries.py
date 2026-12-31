"""Exercise the judge's per-item attempt budget through the OpenAI SDK."""

import json
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI

from eval import process_single_item


GRADE = '{"Overall Score": 1, "Grading Rationale": "ok"}'


class JudgeRetriesTest(unittest.TestCase):
    def grade(self, replies, budget=3, output="answer", headers=None):
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            reply = replies[min(len(requests), len(replies)) - 1]
            if reply == "timeout":
                raise httpx.ReadTimeout("timed out", request=request)
            if isinstance(reply, int):
                return httpx.Response(reply, headers=headers, json={"error": {"message": "test"}})
            return httpx.Response(200, json={
                "id": "grade", "model": "judge", "created": 0, "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": reply}}],
            })

        item = {"idx": 7, "model_output": output, "rubrics": ["accuracy"]}
        with OpenAI(
            api_key="offline", base_url="https://example.invalid/v1",
            http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        ) as client, patch("time.sleep") as sleep, patch("eval.log"):
            idx, row, error = process_single_item((item, client, "judge", budget, "low"))
        self.assertEqual(idx, 7)
        if headers and "retry-after-ms" in headers:
            sleep.assert_called_once_with(1.25)
        for request in requests:
            self.assertEqual(request["reasoning_effort"], "low")
        return len(requests), sleep.call_count, row["score"], error

    def test_persistent_errors_respect_the_budget(self):
        for status in [429, 503, "timeout"]:
            with self.subTest(status=status):
                self.assertEqual(self.grade([status]), (3, 2, 0, "API call failed"))

    def test_permanent_errors_stop_immediately(self):
        for status in [400, 401, 403, 404]:
            with self.subTest(status=status):
                self.assertEqual(self.grade([status]), (1, 0, 0, "API call failed"))

    def test_retry_hints(self):
        self.assertEqual(
            self.grade([429, GRADE], headers={"retry-after-ms": "1250"}),
            (2, 1, 1, None),
        )
        self.assertEqual(
            self.grade([503, GRADE], headers={"x-should-retry": "false"}),
            (1, 0, 0, "API call failed"),
        )

    def test_transport_and_parse_failures_share_one_budget(self):
        replies = [503, "not JSON", GRADE]
        attempts, sleeps, score, error = self.grade(replies, budget=2)
        self.assertEqual((attempts, sleeps, score), (2, 1, 0))
        self.assertIn("JSON parse failed", error)
        self.assertEqual(self.grade(replies), (3, 2, 1, None))
        self.assertEqual(self.grade([503, GRADE]), (2, 1, 1, None))

    def test_invalid_json_shape_and_fenced_grade(self):
        for bad in [None, "null", "[]", "{}"]:
            with self.subTest(bad=bad):
                fenced = "```json\n" + GRADE + "\n```"
                self.assertEqual(self.grade([bad, fenced]), (2, 1, 1, None))

    def test_no_output_requires_no_request(self):
        self.assertEqual(self.grade([], output=" "), (0, 0, 0, None))
