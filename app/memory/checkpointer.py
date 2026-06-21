"""
Checkpointer factory — centralises the memory backend decision.

Swap MEMORY_TYPE in .env to change persistence without touching agent code:
  in_memory  → MemorySaver (development / single-process)
  redis      → RedisSaver   (horizontal scaling, requires langgraph-checkpoint-redis)
  postgres   → PostgresSaver (durable, requires langgraph-checkpoint-postgres)
"""

from langgraph.checkpoint.memory import MemorySaver

from app.config.settings import get_settings


def get_checkpointer():
    settings = get_settings()

    if settings.memory_type == "redis":
        # pip install langgraph-checkpoint-redis
        from langgraph.checkpoint.redis import RedisSaver  # type: ignore

        return RedisSaver.from_conn_string(settings.redis_url)

    if settings.memory_type == "postgres":
        # pip install langgraph-checkpoint-postgres
        from langgraph.checkpoint.postgres import PostgresSaver  # type: ignore

        return PostgresSaver.from_conn_string(settings.database_url)

    return MemorySaver()
