import unittest
from unittest.mock import patch, Mock

from google.genai import errors

from src.agent.answer import Draft
from src.llm.client import GeminiClient, ModelError


class ModelErrorTests(unittest.TestCase):
    def test_rate_limit_is_not_retried_before_provider_deadline(self):
        transport=Mock()
        transport.models.generate_content.side_effect=errors.ClientError(429, {'error':{'details':[{'@type':'type.googleapis.com/google.rpc.RetryInfo','retryDelay':'57s'}]}})
        with patch('src.llm.client.genai.Client',return_value=transport):
            client=GeminiClient('offline-model',api_key='offline-test-key')
            with self.assertRaises(ModelError) as first:
                client.generate('question',Draft)
            self.assertEqual(first.exception.retry_after,57)
            with self.assertRaises(ModelError):
                client.generate('question',Draft)
            self.assertEqual(transport.models.generate_content.call_count,1)
            client.close()
