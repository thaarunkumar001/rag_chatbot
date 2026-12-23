import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from django.test import TestCase
from rest_framework.test import APIClient

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
INGESTION_DIR = REPO_ROOT / "rag_chatbot"
if str(INGESTION_DIR) not in sys.path:
    sys.path.insert(0, str(INGESTION_DIR))

from chunker import chunk  # noqa: E402


class ChatAPITests(TestCase):
    def setUp(self):
        self.client = APIClient()

    def test_empty_message_returns_400(self):
        response = self.client.post("/api/chat/", {"message": "   "}, format="json")
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.data)

    def test_non_string_message_returns_400(self):
        response = self.client.post("/api/chat/", {"message": 123}, format="json")
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.data)

    def test_too_long_message_returns_400(self):
        response = self.client.post("/api/chat/", {"message": "a" * 2001}, format="json")
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.data)

    @patch("chat.views.generate_rag_response")
    def test_valid_message_returns_response_and_sources(self, mock_generate):
        mock_sources = [
            {
                "text": "Deep learning uses layered neural networks.",
                "distance": 0.1234,
                "metadata": {"source": "deep_learning.pdf", "chunk_index": 0},
            }
        ]
        mock_generate.return_value = ("Deep learning relies on neural networks.", mock_sources)

        response = self.client.post(
            "/api/chat/",
            {"message": "What is deep learning?"},
            format="json",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["response"], "Deep learning relies on neural networks.")
        self.assertEqual(response.data["sources"], mock_sources)
        mock_generate.assert_called_once_with("What is deep learning?")


class ChunkerTests(unittest.TestCase):
    def test_empty_pages_returns_empty_list(self):
        self.assertEqual(chunk([]), [])
        self.assertEqual(chunk(["", "   "]), [])

    def test_chunks_join_pages_with_newline_and_respect_overlap(self):
        pages = [
            "Deep learning is a subset of machine learning.",
            "It uses artificial neural networks with many layers.",
        ]
        result = chunk(pages, chunk_size=60, chunk_overlap=10)
        self.assertGreaterEqual(len(result), 2)
        self.assertNotIn("learning.It", " ".join(result))

    def test_invalid_chunk_overlap_raises_value_error(self):
        with self.assertRaises(ValueError):
            chunk(["Some text"], chunk_size=100, chunk_overlap=100)
        with self.assertRaises(ValueError):
            chunk(["Some text"], chunk_size=100, chunk_overlap=120)
        with self.assertRaises(ValueError):
            chunk(["Some text"], chunk_size=100, chunk_overlap=-1)
        with self.assertRaises(ValueError):
            chunk(["Some text"], chunk_size=0, chunk_overlap=0)
