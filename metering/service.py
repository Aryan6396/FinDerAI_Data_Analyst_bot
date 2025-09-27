import os
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, List, Tuple
import asyncio

from database.database import database


METERING_COLLECTION_NAME = os.getenv("METERING_COLLECTION", "metering")
DEFAULT_DAILY_LIMIT = int(os.getenv("METERING_DAILY_LIMIT", "1000000"))
# Testing-friendly reset interval in minutes. If 0 or missing, fallback to midnight UTC reset.
RESET_INTERVAL_MINUTES = int(os.getenv("METERING_RESET_INTERVAL_MINUTES", "5"))

metering_collection = database[METERING_COLLECTION_NAME]

# Background task for periodic reset checks
_reset_task = None


async def _periodic_reset_check():
    """Background task that checks and resets metering every minute."""
    while True:
        try:
            await asyncio.sleep(60)  # Check every minute
            await _check_and_reset_if_needed()
        except Exception:
            # Continue running even if there are errors
            pass


async def _check_and_reset_if_needed():
    """Check if reset is needed and perform it."""
    try:
        day = _day_key()
        doc = await metering_collection.find_one({"day": day})
        if not doc:
            return
        
        ra = doc.get("resets_at")
        if isinstance(ra, str):
            try:
                ra = datetime.fromisoformat(ra.replace('Z', '+00:00'))
            except Exception:
                ra = None
        
        if (ra is None) or (_utc_now() >= ra):
            await metering_collection.find_one_and_update(
                {"day": day},
                {"$set": {"used_tokens": 0, "resets_at": _next_reset_time(), "updated_at": _utc_now()}},
            )
    except Exception:
        pass


async def start_periodic_reset():
    """Start the background reset task."""
    global _reset_task
    if _reset_task is None or _reset_task.done():
        _reset_task = asyncio.create_task(_periodic_reset_check())


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _day_key(dt: datetime | None = None) -> str:
    dt = dt or _utc_now()
    return dt.date().isoformat()


def _next_midnight_utc(dt: datetime | None = None) -> datetime:
    dt = (dt or _utc_now()).astimezone(timezone.utc)
    next_day = (dt + timedelta(days=1)).date()
    return datetime(next_day.year, next_day.month, next_day.day, tzinfo=timezone.utc)


def _next_reset_time(dt: datetime | None = None) -> datetime:
    now = (dt or _utc_now()).astimezone(timezone.utc)
    if RESET_INTERVAL_MINUTES and RESET_INTERVAL_MINUTES > 0:
        return now + timedelta(minutes=RESET_INTERVAL_MINUTES)
    return _next_midnight_utc(now)


async def ensure_metering_indexes() -> None:
    # Clean legacy/null docs that would violate unique index
    try:
        await metering_collection.delete_many({"$or": [{"day": None}, {"day": {"$exists": False}}]})
    except Exception:
        pass
    # Create a partial unique index to enforce one doc per day (string day)
    try:
        await metering_collection.create_index(
            "day",
            unique=True,
            partialFilterExpression={"day": {"$type": "string"}},
            name="day_unique_string_only",
        )
    except Exception:
        # If index already exists with different options, ignore
        pass
    try:
        await metering_collection.create_index("updated_at")
    except Exception:
        pass


async def _get_or_create_today(limit: int | None = None) -> Dict[str, Any]:
    day = _day_key()
    doc = await metering_collection.find_one({"day": day})
    if doc:
        # Reset window reached? zero usage and set next reset
        try:
            ra = doc.get("resets_at")
            if isinstance(ra, str):
                try:
                    ra = datetime.fromisoformat(ra)
                except Exception:
                    ra = None
            if (ra is None) or (_utc_now() >= ra):
                updated = await metering_collection.find_one_and_update(
                    {"day": day},
                    {"$set": {"used_tokens": 0, "resets_at": _next_reset_time(), "updated_at": _utc_now()}},
                    return_document=True,
                )
                return updated or doc
        except Exception:
            pass
        return doc
    resets_at = _next_reset_time()
    payload = {
        "day": day,
        "used_tokens": 0,
        "limit_tokens": int(limit or DEFAULT_DAILY_LIMIT),
        "resets_at": resets_at,
        "updated_at": _utc_now(),
    }
    await metering_collection.insert_one(payload)
    return payload


async def get_metering_status() -> Dict[str, Any]:
    doc = await _get_or_create_today()
    limit_tokens = int(doc.get("limit_tokens", DEFAULT_DAILY_LIMIT) or DEFAULT_DAILY_LIMIT)
    used_tokens = int(doc.get("used_tokens", 0) or 0)
    remaining = max(0, limit_tokens - used_tokens)
    return {
        "day": doc.get("day"),
        "limit_tokens": limit_tokens,
        "used_tokens": used_tokens,
        "remaining_tokens": remaining,
        "resets_at": doc.get("resets_at"),
        "updated_at": doc.get("updated_at"),
    }


async def get_metering_history(days: int = 30) -> List[Dict[str, Any]]:
    cursor = metering_collection.find({}, sort=[("day", -1)], limit=max(1, int(days)))
    rows: List[Dict[str, Any]] = []
    async for d in cursor:
        limit_tokens = int(d.get("limit_tokens", DEFAULT_DAILY_LIMIT) or DEFAULT_DAILY_LIMIT)
        used_tokens = int(d.get("used_tokens", 0) or 0)
        rows.append(
            {
                "day": d.get("day"),
                "limit_tokens": limit_tokens,
                "used_tokens": used_tokens,
                "remaining_tokens": max(0, limit_tokens - used_tokens),
                "resets_at": d.get("resets_at"),
                "updated_at": d.get("updated_at"),
            }
        )
    return rows


async def can_consume_tokens(expected_tokens: int = 1) -> Tuple[bool, int, Dict[str, Any]]:
    doc = await _get_or_create_today()
    limit_tokens = int(doc.get("limit_tokens", DEFAULT_DAILY_LIMIT) or DEFAULT_DAILY_LIMIT)
    used_tokens = int(doc.get("used_tokens", 0) or 0)
    remaining = max(0, limit_tokens - used_tokens)
    return (remaining >= max(0, int(expected_tokens))), remaining, doc


async def add_token_usage(tokens: int) -> Dict[str, Any]:
    tokens = max(0, int(tokens or 0))
    doc = await _get_or_create_today()
    day = doc.get("day") or _day_key()
    res = await metering_collection.find_one_and_update(
        {"day": day},
        {"$inc": {"used_tokens": tokens}, "$set": {"updated_at": _utc_now()}},
        return_document=True,
    )
    if res is None:
        # Fallback create if race
        await _get_or_create_today()
        return await get_metering_status()
    limit_tokens = int(res.get("limit_tokens", DEFAULT_DAILY_LIMIT) or DEFAULT_DAILY_LIMIT)
    used_tokens = int(res.get("used_tokens", 0) or 0)
    return {
        "day": res.get("day"),
        "limit_tokens": limit_tokens,
        "used_tokens": used_tokens,
        "remaining_tokens": max(0, limit_tokens - used_tokens),
        "resets_at": res.get("resets_at"),
        "updated_at": res.get("updated_at"),
    }


async def reset_today(limit: int | None = None) -> Dict[str, Any]:
    """Zero today's usage and set the next reset time.

    Optionally update the daily limit.
    """
    await ensure_metering_indexes()
    day = _day_key()
    payload: Dict[str, Any] = {
        "used_tokens": 0,
        "resets_at": _next_reset_time(),
        "updated_at": _utc_now(),
    }
    if limit is not None:
        payload["limit_tokens"] = int(limit)
    doc = await metering_collection.find_one_and_update(
        {"day": day},
        {"$set": payload},
        upsert=True,
        return_document=True,
    )
    # Ensure full shape for response
    limit_tokens = int((doc or {}).get("limit_tokens", payload.get("limit_tokens", DEFAULT_DAILY_LIMIT)))
    used_tokens = int((doc or {}).get("used_tokens", 0))
    return {
        "day": day,
        "limit_tokens": limit_tokens,
        "used_tokens": used_tokens,
        "remaining_tokens": max(0, limit_tokens - used_tokens),
        "resets_at": (doc or {}).get("resets_at", payload["resets_at"]),
        "updated_at": (doc or {}).get("updated_at", payload["updated_at"]),
    }


async def save_query_history(
    user_query: str,
    answer: str,
    tokens_used: int,
    filename: str | None = None,
    file_id: str | None = None,
    duration_ms: int | None = None,
    model: str | None = None,
    provider: str | None = None,
) -> Dict[str, Any]:
    """Save query history to a separate collection for audit trail."""
    try:
        history_collection = database["query_history"]
        # Ensure index on timestamp for fast queries
        await history_collection.create_index("timestamp")
        await history_collection.create_index("filename")
        await history_collection.create_index("file_id")
        
        history_doc = {
            "user_query": user_query,
            "answer": answer[:1000],  # Limit answer length to avoid huge documents
            "tokens_used": int(tokens_used or 0),
            "filename": filename,
            "file_id": file_id,
            "duration_ms": int(duration_ms or 0),
            "model": model or "unknown",
            "provider": provider or "unknown",
            "timestamp": _utc_now(),
            "day": _day_key(),  # For easy daily aggregation
        }
        
        result = await history_collection.insert_one(history_doc)
        return {"success": True, "history_id": str(result.inserted_id)}
    except Exception as e:
        return {"success": False, "error": str(e)}


async def get_query_history(
    days: int = 30,
    filename: str | None = None,
    limit: int = 100,
    skip: int = 0,
) -> List[Dict[str, Any]]:
    """Get query history with optional filtering."""
    try:
        history_collection = database["query_history"]
        
        # Build filter
        filter_query = {}
        if filename:
            filter_query["filename"] = filename
        
        # Date filter
        if days > 0:
            cutoff_date = _utc_now() - timedelta(days=days)
            filter_query["timestamp"] = {"$gte": cutoff_date}
        
        cursor = history_collection.find(
            filter_query,
            sort=[("timestamp", -1)],
            limit=limit,
            skip=skip
        )
        
        history = []
        async for doc in cursor:
            history.append({
                "id": str(doc["_id"]),
                "user_query": doc.get("user_query", ""),
                "answer": doc.get("answer", ""),
                "tokens_used": doc.get("tokens_used", 0),
                "filename": doc.get("filename"),
                "file_id": doc.get("file_id"),
                "duration_ms": doc.get("duration_ms", 0),
                "model": doc.get("model"),
                "provider": doc.get("provider"),
                "timestamp": doc.get("timestamp"),
                "day": doc.get("day"),
            })
        
        return history
    except Exception:
        return []


async def get_query_stats(days: int = 30, filename: str | None = None) -> Dict[str, Any]:
    """Get aggregated statistics from query history."""
    try:
        history_collection = database["query_history"]
        
        # Build filter
        filter_query = {}
        if filename:
            filter_query["filename"] = filename
        
        # Date filter
        if days > 0:
            cutoff_date = _utc_now() - timedelta(days=days)
            filter_query["timestamp"] = {"$gte": cutoff_date}
        
        pipeline = [
            {"$match": filter_query},
            {"$group": {
                "_id": None,
                "total_queries": {"$sum": 1},
                "total_tokens": {"$sum": {"$ifNull": ["$tokens_used", 0]}},
                "avg_duration": {"$avg": {"$ifNull": ["$duration_ms", 0]}},
                "unique_files": {"$addToSet": "$filename"},
                "models_used": {"$addToSet": "$model"},
                "providers_used": {"$addToSet": "$provider"},
            }},
            {"$project": {
                "_id": 0,
                "total_queries": 1,
                "total_tokens": 1,
                "avg_duration_ms": {"$round": ["$avg_duration", 2]},
                "unique_files": {"$size": "$unique_files"},
                "models_used": 1,
                "providers_used": 1,
            }}
        ]
        
        result = await history_collection.aggregate(pipeline).to_list(1)
        if result:
            return result[0]
        else:
            return {
                "total_queries": 0,
                "total_tokens": 0,
                "avg_duration_ms": 0,
                "unique_files": 0,
                "models_used": [],
                "providers_used": [],
            }
    except Exception:
        return {
            "total_queries": 0,
            "total_tokens": 0,
            "avg_duration_ms": 0,
            "unique_files": 0,
            "models_used": [],
            "providers_used": [],
        }

