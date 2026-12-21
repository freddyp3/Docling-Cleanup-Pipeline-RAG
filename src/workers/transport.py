"""Celery's Redis transport, with one repair: a worker survives that Redis goes away while it works on a document.

After a lost connection Celery closes the old channel, and later a finished document still acknowledges its message there. kombu
(5.7.0) then looks for the address of a connection that is gone: an AttributeError. Celery only expects connection errors at this
point, so the whole worker would stop, with exit code 0. As a connection error it is logged, and the worker connects again. The
message is lost or comes back, and both are fine (see tasks.py).
"""

from __future__ import annotations

from kombu.transport import TRANSPORT_ALIASES
from kombu.transport import redis as kombu_redis
from redis.exceptions import ConnectionError as RedisConnectionError


class Channel(kombu_redis.Channel):
    def _connparams(self, asynchronous: bool = False) -> dict:
        if self.connection.client is None:
            raise RedisConnectionError("this connection to Redis was closed")
        return super()._connparams(asynchronous=asynchronous)


class Transport(kombu_redis.Transport):
    Channel = Channel


def install() -> None:
    """For redis:// and rediss:// URLs. Celery's option broker_transport would do it too, but it hides the scheme from kombu, which
    then connects to a rediss:// address without TLS."""
    TRANSPORT_ALIASES.update(dict.fromkeys(("redis", "rediss"), f"{__name__}:Transport"))
