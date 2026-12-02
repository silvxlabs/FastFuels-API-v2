"""
GET requests to outside data services, retried with jittered back-off.

Outside services (USGS, LANDFIRE, GitHub) fail now and then for a few seconds.
A GET is safe to repeat, so these calls try again after a short wait before
they give up. The wait is partly random, so many callers do not retry in step.
"""

import logging
import random
import time

import requests

logger = logging.getLogger(__name__)

# Statuses that usually clear on their own.
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


def retry_delay(retry: int, base: float = 1.0) -> float:
    """Seconds to wait before retry number ``retry`` (1 for the first retry).

    The wait doubles with each retry and is scaled by a random factor from 0.5
    to 1.5.
    """
    return base * 2 ** (retry - 1) * random.uniform(0.5, 1.5)


def get_with_retries(
    url: str, *, timeout: float, attempts: int = 2, **kwargs
) -> requests.Response:
    """GET ``url``, retrying timeouts, connection errors and ``RETRY_STATUSES``.

    Args:
        url: URL to read.
        timeout: Seconds allowed for each attempt.
        attempts: Total tries, the first one included.
        **kwargs: Passed to ``requests.get``.

    Returns:
        The response of the last attempt. Its status is not checked, so a
        status in ``RETRY_STATUSES`` comes back once the attempts run out.

    Raises:
        requests.Timeout, requests.ConnectionError: The last attempt failed.
    """
    for attempt in range(attempts):
        if attempt:
            time.sleep(retry_delay(attempt))
        try:
            response = requests.get(url, timeout=timeout, **kwargs)
        except (requests.Timeout, requests.ConnectionError) as e:
            if attempt == attempts - 1:
                raise
            logger.warning(f"GET {url} attempt {attempt + 1} failed: {e}")
            continue
        if response.status_code in RETRY_STATUSES and attempt < attempts - 1:
            logger.warning(
                f"GET {url} attempt {attempt + 1} failed: HTTP {response.status_code}"
            )
            continue
        return response
    raise ValueError(f"attempts must be at least 1, got {attempts}")
