from __future__ import annotations

import json
import os
from typing import Any, Mapping, Sequence

from dotenv import load_dotenv

from ..chunking.models import Chunk, ChunkType
from ..orchestration.interfaces import (
    ChunkCacheEntry,
    InMemoryChunkStore,
    normalize_cache_path,
)

load_dotenv()

DEFAULT_CHUNK_CACHE_TTL = 1800  # 30 minutes


def _hash_key(workspace_id: str, session_id: str) -> str:
    return f"codeassist:chunks:{workspace_id}:{session_id}"


def _file_index_key(workspace_id: str, session_id: str, file_path: str) -> str:
    return f"codeassist:chunks:idx:{workspace_id}:{session_id}:{normalize_cache_path(file_path)}"


def _field_name(file_path: str, file_content_hash: str, chunk_id: str) -> str:
    return f"{normalize_cache_path(file_path)}::{file_content_hash}::{chunk_id}"


def _serialize_entry(entry: ChunkCacheEntry) -> str:
    return json.dumps(entry.to_dict(), separators=(",", ":"))


def _deserialize_entry(raw: str | bytes) -> ChunkCacheEntry:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    data = json.loads(raw)
    c = data["chunk"]
    chunk = Chunk(
        chunk_id=str(c["chunk_id"]),
        parent_chunk_id=str(c["parent_chunk_id"]),
        part_index=int(c["part_index"]),
        total_parts=int(c["total_parts"]),
        chunk_type=ChunkType(c["chunk_type"]),
        symbol_name=c.get("symbol_name"),
        enclosing_scope=c.get("enclosing_scope"),
        signature=c.get("signature"),
        file_path=str(c["file_path"]),
        language=str(c["language"]),
        start_line=int(c["start_line"]),
        end_line=int(c["end_line"]),
        raw_code=str(c["raw_code"]),
        bm25_tokens=list(c.get("bm25_tokens", [])),
        ast_hash=str(c["ast_hash"]),
    )
    return ChunkCacheEntry(
        chunk=chunk,
        file_content_hash=str(data["file_content_hash"]),
        embedding=list(data["embedding"]) if data.get("embedding") is not None else None,
        embedding_model=str(data.get("embedding_model", "microsoft/codebert-base")),
    )


class RedisChunkStore:
    """Session-scoped Redis Hash chunk cache with 30-minute sliding TTL and in-memory fallback."""

    def __init__(
        self,
        client: Any = None,
        ttl_seconds: int = DEFAULT_CHUNK_CACHE_TTL,
        fallback: InMemoryChunkStore | None = None,
    ) -> None:
        self._client = client
        self.ttl_seconds = ttl_seconds
        self._fallback = fallback or InMemoryChunkStore()

    @classmethod
    def from_env(cls, ttl_seconds: int = DEFAULT_CHUNK_CACHE_TTL) -> RedisChunkStore:
        host = os.getenv("REDIS_HOST", "").strip()
        port_raw = os.getenv("REDIS_PORT", "").strip()
        password = os.getenv("REDIS_PASSWORD", "").strip() or None
        ssl_flag = os.getenv("REDIS_SSL", "").strip().casefold() in {"1", "true", "yes"}
        if not host:
            return cls(client=None, ttl_seconds=ttl_seconds)
        try:
            import redis
            port = int(port_raw) if port_raw else 6379
            client = redis.Redis(
                host=host,
                port=port,
                password=password,
                ssl=ssl_flag,
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
            )
            return cls(client=client, ttl_seconds=ttl_seconds)
        except Exception:
            return cls(client=None, ttl_seconds=ttl_seconds)

    def put_chunks(
        self,
        workspace_id: str,
        session_id: str,
        file_path: str,
        file_content_hash: str,
        entries: Sequence[ChunkCacheEntry],
    ) -> None:
        self._fallback.put_chunks(workspace_id, session_id, file_path, file_content_hash, entries)
        if self._client is None or not entries:
            return
        hkey = _hash_key(workspace_id, session_id)
        ikey = _file_index_key(workspace_id, session_id, file_path)
        norm_path = normalize_cache_path(file_path)
        try:
            old_fields = list(self._client.smembers(ikey) or ())
            mapping = {
                _field_name(norm_path, file_content_hash, e.chunk.chunk_id): _serialize_entry(e)
                for e in entries
            }
            obsolete = [f for f in old_fields if f not in mapping]
            if obsolete:
                self._client.hdel(hkey, *obsolete)
                self._client.srem(ikey, *obsolete)
            self._client.hset(hkey, mapping=mapping)
            self._client.sadd(ikey, *mapping.keys())
            self._client.expire(hkey, self.ttl_seconds)
            self._client.expire(ikey, self.ttl_seconds)
        except Exception:
            pass

    def get_chunks(
        self,
        workspace_id: str,
        session_id: str,
        chunk_ids: Sequence[str],
        snapshot_manifest: Mapping[str, str] | None = None,
    ) -> dict[str, ChunkCacheEntry]:
        if not chunk_ids:
            return {}
        if self._client is None:
            return self._fallback.get_chunks(workspace_id, session_id, chunk_ids, snapshot_manifest)

        hkey = _hash_key(workspace_id, session_id)
        try:
            fields: list[str] = []
            ordered_cids: list[str] = []
            if snapshot_manifest is not None:
                for cid in chunk_ids:
                    file_part = normalize_cache_path(cid.split("::", 1)[0])
                    fhash = snapshot_manifest.get(file_part)
                    if fhash:
                        fields.append(_field_name(file_part, fhash, cid))
                        ordered_cids.append(cid)
            else:
                # Resolve via per-file index sets when no snapshot_manifest is supplied.
                by_file: dict[str, list[str]] = {}
                for cid in chunk_ids:
                    file_part = normalize_cache_path(cid.split("::", 1)[0])
                    by_file.setdefault(file_part, []).append(cid)
                for file_part, cids in by_file.items():
                    ikey = _file_index_key(workspace_id, session_id, file_part)
                    members = list(self._client.smembers(ikey) or ())
                    for cid in cids:
                        suffix = f"::{cid}"
                        matched = next((m for m in members if str(m).endswith(suffix)), None)
                        if matched is not None:
                            fields.append(str(matched))
                            ordered_cids.append(cid)

            if fields:
                raw_values = self._client.hmget(hkey, fields)
                self._client.expire(hkey, self.ttl_seconds)
                out: dict[str, ChunkCacheEntry] = {}
                for cid, raw in zip(ordered_cids, raw_values):
                    if raw is None:
                        continue
                    try:
                        entry = _deserialize_entry(raw)
                        if snapshot_manifest is not None:
                            norm_path = normalize_cache_path(entry.chunk.file_path)
                            if snapshot_manifest.get(norm_path) != entry.file_content_hash:
                                continue
                        out[cid] = entry
                    except Exception:
                        continue
                if len(out) == len(chunk_ids):
                    return out
                # Fill any cache misses from request-local fallback if present.
                missing = [cid for cid in chunk_ids if cid not in out]
                out.update(self._fallback.get_chunks(workspace_id, session_id, missing, snapshot_manifest))
                return out
        except Exception:
            pass
        return self._fallback.get_chunks(workspace_id, session_id, chunk_ids, snapshot_manifest)

    def has_chunks(
        self,
        workspace_id: str,
        session_id: str,
        chunk_ids: Sequence[str],
        snapshot_manifest: Mapping[str, str] | None = None,
    ) -> set[str]:
        return set(self.get_chunks(workspace_id, session_id, chunk_ids, snapshot_manifest).keys())

    def get_file_chunks(
        self,
        workspace_id: str,
        session_id: str,
        file_path: str,
        file_content_hash: str,
    ) -> list[ChunkCacheEntry]:
        if self._client is None:
            return self._fallback.get_file_chunks(workspace_id, session_id, file_path, file_content_hash)

        hkey = _hash_key(workspace_id, session_id)
        ikey = _file_index_key(workspace_id, session_id, file_path)
        norm_path = normalize_cache_path(file_path)
        prefix = f"{norm_path}::{file_content_hash}::"
        try:
            members = [str(m) for m in (self._client.smembers(ikey) or ()) if str(m).startswith(prefix)]
            if members:
                raw_values = self._client.hmget(hkey, members)
                self._client.expire(hkey, self.ttl_seconds)
                self._client.expire(ikey, self.ttl_seconds)
                entries: list[ChunkCacheEntry] = []
                for raw in raw_values:
                    if raw is None:
                        continue
                    try:
                        entries.append(_deserialize_entry(raw))
                    except Exception:
                        continue
                if entries:
                    entries.sort(key=lambda e: (e.chunk.start_line, e.chunk.part_index))
                    return entries
        except Exception:
            pass
        return self._fallback.get_file_chunks(workspace_id, session_id, file_path, file_content_hash)

    def evict_file(self, workspace_id: str, session_id: str, file_path: str) -> int:
        removed_local = self._fallback.evict_file(workspace_id, session_id, file_path)
        if self._client is None:
            return removed_local
        hkey = _hash_key(workspace_id, session_id)
        ikey = _file_index_key(workspace_id, session_id, file_path)
        try:
            members = [str(m) for m in (self._client.smembers(ikey) or ())]
            removed = 0
            if members:
                removed = int(self._client.hdel(hkey, *members) or 0)
            self._client.delete(ikey)
            return max(removed, removed_local)
        except Exception:
            return removed_local
