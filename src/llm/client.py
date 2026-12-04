"""Generate and validate structured responses from Gemini."""

import os
from pathlib import Path
from typing import Protocol, TypeVar
import time
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone

from dotenv import dotenv_values
from google import genai
from google.genai import errors, types
from httpx import RequestError as HttpxRequestError
from httpx2 import RequestError as Httpx2RequestError
from pydantic import BaseModel, ValidationError


DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
T = TypeVar("T", bound=BaseModel)


class StructuredModel(Protocol):
    def generate(self, prompt: str, schema: type[T]) -> T:
        """Return a response validated against the supplied schema."""
        ...


class ModelError(ValueError):
    """A model could not complete a structured request."""

    def __init__(self, message: str, *, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class GeminiConfigurationError(ModelError):
    """The Gemini client could not be configured."""


class GeminiResponseError(ModelError):
    """Gemini returned a response that did not match the requested schema."""


_REQUEST_HINTS = {
    400: "Check the API key and model configuration.",
    401: "Check the API key.",
    403: "Check the API key and project access.",
    404: "Check GEMINI_MODEL and your project's model access.",
    429: "The project may have hit a quota or rate limit.",
    503: "Gemini is temporarily unavailable. Retry later.",
}


def _retry_after(error) -> float | None:
    value = getattr(getattr(error, "response", None), "headers", {}).get("Retry-After")
    if value:
        try:
            return max(0, float(value))
        except ValueError:
            try:
                return max(0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
            except (ValueError, TypeError):
                pass
    details = getattr(error, "details", {})
    if isinstance(details, dict):
        for item in details.get("error", details).get("details", []):
            if isinstance(item, dict) and str(item.get("@type", "")).endswith("RetryInfo"):
                try:
                    return max(0, float(str(item.get("retryDelay", "")).removesuffix("s")))
                except ValueError:
                    pass
    return None


def _configured_value(*names: str) -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    try:
        settings = dotenv_values(_ENV_FILE, encoding="utf-8-sig", interpolate=False)
    except (OSError, UnicodeError) as exc:
        raise GeminiConfigurationError("Could not read the project .env file as UTF-8.") from exc
    for name in names:
        value = (settings.get(name) or "").strip()
        if value:
            return value
    return ""


def configured_api_key() -> str:
    """Read the Gemini API key from the environment or the project .env."""
    return _configured_value("GEMINI_API_KEY", "GOOGLE_API_KEY")


def configured_model() -> str:
    """Read the configured Gemini model, falling back to Ari's default."""
    return _configured_value("GEMINI_MODEL", "ARI_GEMINI_MODEL") or DEFAULT_GEMINI_MODEL


class GeminiClient:
    def __init__(self, model: str | None = None, *, api_key: str | None = None) -> None:
        api_key = (api_key or "").strip() or configured_api_key()
        if not api_key:
            raise GeminiConfigurationError("Set GEMINI_API_KEY in the project .env or environment to use Gemini.")

        self.model = model.strip() if model is not None else configured_model()
        if not self.model:
            raise GeminiConfigurationError("Gemini model name must contain text.")

        self._client = genai.Client(
            api_key=api_key,
            enterprise=False,
            http_options=types.HttpOptions(
                timeout=30_000,
                retry_options=types.HttpRetryOptions(attempts=2, initial_delay=0.5, max_delay=2,
                                                     http_status_codes=[408, 500, 502, 503, 504]),
            ),
        )
        self.metrics = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_seconds": 0.0}
        self._retry_until = 0.0

    def close(self) -> None:
        self._client.close()

    def generate(self, prompt: str, schema: type[T]) -> T:
        if self._retry_until > time.monotonic():
            seconds = self._retry_until - time.monotonic()
            raise ModelError(f"Gemini requested a retry after {seconds:.0f} seconds.", retry_after=seconds)
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
            max_output_tokens=8192,
        )
        started = time.perf_counter()
        self.metrics["calls"] += 1
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=prompt, config=config
            )
        except errors.APIError as exc:
            hint = _REQUEST_HINTS.get(exc.code, "Try again after checking the Gemini API status.")
            delay = _retry_after(exc)
            if delay is not None:
                self._retry_until = time.monotonic() + delay
                hint += f" Retry after {delay:.0f} seconds."
            raise ModelError(f"Gemini request failed for {self.model} (HTTP {exc.code}). {hint}", retry_after=delay) from exc
        except (HttpxRequestError, Httpx2RequestError, TimeoutError) as exc:
            raise ModelError("Gemini connection failed or timed out. Check your network and retry.") from exc
        except errors.UnknownApiResponseError as exc:
            raise GeminiResponseError("Gemini returned an unexpected API response.") from exc
        finally:
            self.metrics["latency_seconds"] += time.perf_counter() - started

        usage = response.usage_metadata
        if usage:
            self.metrics["input_tokens"] += usage.prompt_token_count or 0
            self.metrics["output_tokens"] += (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)

        content = response.text
        if not content:
            raise GeminiResponseError(f"Gemini returned no JSON for {schema.__name__}.")
        try:
            return schema.model_validate_json(content, strict=True)
        except ValidationError as exc:
            raise GeminiResponseError(f"Gemini response did not match {schema.__name__}.") from exc
