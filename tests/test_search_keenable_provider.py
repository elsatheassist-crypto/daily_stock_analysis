# -*- coding: utf-8 -*-
"""
Keenable Search provider tests (mocked, no network).

Covers: normal parsing, published-date sorting (newest first, undated last),
401/429 error handling, and empty results.
"""

import ast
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

from src.search_service import KeenableSearchProvider, SearchService, build_search_service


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


    def test_build_search_service_registers_keenable_from_config(self):
        # Regression: pipeline and market-review runtime built SearchService
        # directly with duplicated kwarg lists that omitted keenable_keys,
        # so Keenable was configured but never registered. All construction
        # now goes through build_search_service; verify the value wiring.
        from types import SimpleNamespace

        cfg = SimpleNamespace(
            bocha_api_keys=[],
            tavily_api_keys=[],
            anspire_api_keys=[],
            brave_api_keys=["b"],
            keenable_api_keys=["k"],
            serpapi_keys=["s"],
            minimax_api_keys=[],
            searxng_base_urls=[],
            searxng_public_instances_enabled=False,
            searxng_timeout_seconds=5,
            news_max_age_days=3,
            news_strategy_profile="short",
        )
        service = build_search_service(cfg)
        self.assertEqual(
            [p.name for p in service._providers],
            ["Brave", "Keenable", "SerpAPI"],
        )

    def test_no_direct_SearchService_construction_outside_builder(self):
        # Guard the bug class: src/ must not construct SearchService
        # directly anywhere except inside build_search_service (and the
        # **constructor_kwargs passthrough in search_service.py itself).
        offenders = []
        src_root = os.path.join(project_root, "src")
        for root, _, files in os.walk(src_root):
            for name in files:
                if not name.endswith(".py"):
                    continue
                path = os.path.join(root, name)
                with open(path, encoding="utf-8") as fh:
                    tree = ast.parse(fh.read(), filename=path)
                for node in ast.walk(tree):
                    if not isinstance(node, ast.Call):
                        continue
                    func = node.func
                    is_ctor = (
                        (isinstance(func, ast.Name) and func.id == "SearchService")
                        or (
                            isinstance(func, ast.Attribute)
                            and func.attr == "SearchService"
                        )
                    )
                    if not is_ctor:
                        continue
                    rel = os.path.relpath(path, project_root)
                    if rel == os.path.join("src", "search_service.py"):
                        continue
                    offenders.append(f"{rel}:{node.lineno}")
        self.assertEqual(offenders, [])

if __name__ == "__main__":
    unittest.main()
