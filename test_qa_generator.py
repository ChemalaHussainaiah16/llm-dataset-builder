"""
Test suite for qa_generator module.
"""

import unittest
from unittest.mock import MagicMock, patch

from qa_generator import _clean_json_text, generate_qa_pairs


class TestQAGenerator(unittest.TestCase):
    def test_clean_json_text_extracts_json_array(self):
        raw = "Some text before [ { 'question': 'What is AI?', 'answer': 'Artificial Intelligence.' } ] and text after."
        cleaned = _clean_json_text(raw)
        self.assertTrue(cleaned.startswith("["))
        self.assertTrue(cleaned.endswith("]"))
        self.assertIn("question", cleaned)
        self.assertIn("answer", cleaned)

    @patch("qa_generator._configure_openai")
    def test_generate_qa_pairs_uses_passed_model(self, mock_configure_openai):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content='[{"question":"What is artificial intelligence?","answer":"Artificial intelligence is the simulation of human intelligence in machines."}]'))]
        mock_client.chat.completions.create.return_value = mock_response
        mock_configure_openai.return_value = (mock_client, "gpt-4o-mini")

        results = generate_qa_pairs("Example text.", max_pairs=1, model="gpt-4o-mini", max_retries=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["question"], "What is artificial intelligence?")
        self.assertEqual(results[0]["answer"], "Artificial intelligence is the simulation of human intelligence in machines.")
        mock_client.chat.completions.create.assert_called_once()
        called_model = mock_client.chat.completions.create.call_args.kwargs["model"]
        self.assertEqual(called_model, "gpt-4o-mini")


if __name__ == "__main__":
    unittest.main()
