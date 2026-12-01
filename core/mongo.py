"""Shared MongoDB connection with a health check.

MongoDB is optional. If MONGODB_URI is set but the cluster cannot be reached
(wrong connection string, paused cluster, IP not allow-listed), callers fall back
to local storage and the reason is kept in ``MONGO_ERROR`` so the API and UI can
show it instead of crashing.
"""

from __future__ import annotations

import logging
from functools import lru_cache

log = logging.getLogger(__name__)

MONGO_ERROR: dict[str, str] = {}


@lru_cache
def connect(uri: str, db: str):
    """Return a pymongo Database, or None if the server cannot be reached."""
    from pymongo import MongoClient
    from pymongo.errors import ConfigurationError, PyMongoError

    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        client.admin.command("ping")
    except (ConfigurationError, PyMongoError) as e:
        reason = str(e).split("\n")[0][:300]
        MONGO_ERROR["error"] = reason
        log.warning("MongoDB unreachable, falling back to local storage: %s", reason)
        return None
    return client[db]
