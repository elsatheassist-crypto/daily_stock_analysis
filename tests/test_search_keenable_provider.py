# -*- coding: utf-8 -*-
"""
Keenable Search provider tests (mocked, no network).

Covers: normal parsing, published-date sorting (newest first, undated last),
401/429 error handling, and empty results.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

if "newspaper" not in sys.modules:
    mock_np = MagicMock()
    mock_np.Article = MagicMock()
    mock_np.Config = MagicMock()
    sys.modules["newspaper"] = mock_np

from src.search_service import KeenableSearchProvider, SearchService


class _FakeResponse:
    def __init__(self, status_code=200, json_data=None, text="", headers=None):
        self.status_code = status_code
        self._json_data = json_data or {}
        self.text = text
        self.headers = headers or {"content-type": "application/json"}

    def json(self):
        return self._json_data


def _result(title, url, published_at=None, snippet="snippet"):
    item = {"title": title, "url": url, "snippet": snippet}
    if published_at:
        item["published_at"] = published_at
    return item


class TestKeenableProvider(unittest.TestCase):
    def setUp(self):
        self.provider = KeenableSearchProvider(["test-key"])

    def test_parses_results_and_sorts_by_date_desc(self):
        payload = {
            "results": [
                _result("old", "https://example.com/old", "2026-10-15T06:28:25Z"),
                _result("new", "https://news.example.com/new", "2026-12-24T12:00:00Z"),
                _result("undated", "https://example.com/undated"),
            ]
        }
        with patch(
            "src.search_service._post_with_retry",
            return_value=_FakeResponse(200, payload),
        ) as mock_post:
            response = self.provider.search("台積電 2330", max_results=5)

        self.assertTrue(response.success)
        self.assertEqual(response.provider, "Keenable")
        self.assertEqual(
            [r.title for r in response.results], ["new", "old", "undated"]
        )
        self.assertEqual(response.results[0].source, "news.example.com")
        self.assertEqual(
            response.results[0].published_date, "2026-12-24T12:00:00Z"
        )
        # Request shape: endpoint, header, payload
        args, kwargs = mock_post.call_args
        self.assertEqual(args[0], "https://api.keenable.ai/v1/search")
        self.assertEqual(kwargs["headers"]["X-API-Key"], "test-key")
        self.assertEqual(kwargs["json"]["query"], "台積電 2330")
        self.assertGreaterEqual(kwargs["timeout"], 15)

    def test_snippet_truncated(self):
        payload = {"results": [_result("t", "https://example.com/a", snippet="x" * 900)]}
        with patch(
            "src.search_service._post_with_retry",
            return_value=_FakeResponse(200, payload),
        ):
            response = self.provider.search("q")
        self.assertTrue(response.success)
        self.assertEqual(len(response.results[0].snippet), 500)

    def test_401_returns_failure(self):
        with patch(
            "src.search_service._post_with_retry",
            return_value=_FakeResponse(401, {"message": "invalid key"}),
        ):
            response = self.provider.search("q")
        self.assertFalse(response.success)
        self.assertEqual(response.results, [])
        self.assertIn("API KEY", response.error_message)

    def test_429_returns_failure(self):
        with patch(
            "src.search_service._post_with_retry",
            return_value=_FakeResponse(429, {"message": "rate limited"}),
        ):
            response = self.provider.search("q")
        self.assertFalse(response.success)
        self.assertIn("限制", response.error_message)

    def test_empty_results(self):
        with patch(
            "src.search_service._post_with_retry",
            return_value=_FakeResponse(200, {"results": []}),
        ):
            response = self.provider.search("q")
        self.assertTrue(response.success)
        self.assertEqual(response.results, [])

    def test_registered_between_brave_and_serpapi(self):
        service = SearchService(
            brave_keys=["b"], keenable_keys=["k"], serpapi_keys=["s"]
        )
        names = [p.name for p in service._providers]
        self.assertEqual(names, ["Brave", "Keenable", "SerpAPI"])


    def test_runtime_constructors_pass_keenable_keys(self):
        # Regression: pipeline and market-review runtime build SearchService
        # directly (not via get_search_service) and previously omitted
        # keenable_keys, so Keenable was configured but never registered.
        for rel in ("src/core/pipeline.py", "src/core/market_review_runtime.py"):
            with open(os.path.join(project_root, rel), encoding="utf-8") as fh:
                source = fh.read()
            self.assertIn("keenable_keys=", source, rel)

if __name__ == "__main__":
    unittest.main()
