"""
Redis Cache - Connection manager for Redis-backed patient memory.
"""

import os
import redis as redis_client

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

_redis = None


def get_redis():
    """Get or create a Redis connection."""
    global _redis
    if _redis is None:
        _redis = redis_client.from_url(REDIS_URL, decode_responses=True)
    return _redis


def close_redis():
    """Close the Redis connection."""
    global _redis
    if _redis is not None:
        _redis.close()
        _redis = None