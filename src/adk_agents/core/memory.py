"""
Memory System for ADK Agents.

A comprehensive memory framework supporting:
- Short-term working memory
- Long-term episodic memory
- Semantic memory with embeddings
- Memory retrieval and search
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Generic, TypeVar
from uuid import UUID, uuid4

import numpy as np
from pydantic import BaseModel, Field, ConfigDict


T = TypeVar("T")


class MemoryType(str, Enum):
    """Types of memory entries."""
    EPISODIC = "episodic"      # Specific events/experiences
    SEMANTIC = "semantic"       # Facts and knowledge
    PROCEDURAL = "procedural"   # Skills and procedures
    WORKING = "working"         # Short-term active memory


class MemoryEntry(BaseModel):
    """A single memory entry."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: UUID = Field(default_factory=uuid4)
    type: MemoryType = MemoryType.EPISODIC
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None
    importance: float = 0.5  # 0-1 scale
    access_count: int = 0
    created_at: datetime = Field(default_factory=datetime.now)
    last_accessed: datetime = Field(default_factory=datetime.now)
    expires_at: datetime | None = None
    tags: list[str] = Field(default_factory=list)
    related_ids: list[UUID] = Field(default_factory=list)

    def access(self) -> None:
        """Record an access to this memory."""
        self.access_count += 1
        self.last_accessed = datetime.now()

    def is_expired(self) -> bool:
        """Check if memory has expired."""
        if self.expires_at is None:
            return False
        return datetime.now() > self.expires_at

    @property
    def recency_score(self) -> float:
        """Calculate recency score (higher = more recent)."""
        age = (datetime.now() - self.last_accessed).total_seconds()
        # Exponential decay with 1-hour half-life
        return np.exp(-age / 3600)

    @property
    def relevance_score(self) -> float:
        """Calculate overall relevance score."""
        # Combine importance, recency, and access frequency
        frequency_score = min(1.0, self.access_count / 10)
        return (
            0.4 * self.importance +
            0.4 * self.recency_score +
            0.2 * frequency_score
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": str(self.id),
            "type": self.type.value,
            "content": self.content,
            "metadata": self.metadata,
            "importance": self.importance,
            "access_count": self.access_count,
            "created_at": self.created_at.isoformat(),
            "last_accessed": self.last_accessed.isoformat(),
            "tags": self.tags,
            "related_ids": [str(rid) for rid in self.related_ids],
        }


class MemoryStore(ABC):
    """Abstract base class for memory storage backends."""

    @abstractmethod
    async def add(self, entry: MemoryEntry) -> None:
        """Add a memory entry."""
        pass

    @abstractmethod
    async def get(self, id: UUID) -> MemoryEntry | None:
        """Get a memory entry by ID."""
        pass

    @abstractmethod
    async def search(
        self,
        query: str,
        limit: int = 10,
        memory_type: MemoryType | None = None,
        tags: list[str] | None = None,
    ) -> list[MemoryEntry]:
        """Search for memory entries."""
        pass

    @abstractmethod
    async def delete(self, id: UUID) -> bool:
        """Delete a memory entry."""
        pass

    @abstractmethod
    async def clear(self, memory_type: MemoryType | None = None) -> int:
        """Clear memory entries, optionally by type."""
        pass


class InMemoryStore(MemoryStore):
    """In-memory storage backend."""

    def __init__(self, max_entries: int = 10000):
        self.max_entries = max_entries
        self._entries: dict[UUID, MemoryEntry] = {}
        self._embeddings: dict[UUID, np.ndarray] = {}

    async def add(self, entry: MemoryEntry) -> None:
        """Add a memory entry."""
        # Enforce max entries by removing least relevant
        if len(self._entries) >= self.max_entries:
            await self._evict_least_relevant()

        self._entries[entry.id] = entry
        if entry.embedding:
            self._embeddings[entry.id] = np.array(entry.embedding)

    async def get(self, id: UUID) -> MemoryEntry | None:
        """Get a memory entry by ID."""
        entry = self._entries.get(id)
        if entry:
            entry.access()
        return entry

    async def search(
        self,
        query: str,
        limit: int = 10,
        memory_type: MemoryType | None = None,
        tags: list[str] | None = None,
    ) -> list[MemoryEntry]:
        """Search for memory entries."""
        candidates = list(self._entries.values())

        # Filter by type
        if memory_type:
            candidates = [e for e in candidates if e.type == memory_type]

        # Filter by tags
        if tags:
            candidates = [
                e for e in candidates
                if any(tag in e.tags for tag in tags)
            ]

        # Filter expired
        candidates = [e for e in candidates if not e.is_expired()]

        # Text-based search (simple containment)
        query_lower = query.lower()
        scored = []
        for entry in candidates:
            content_lower = entry.content.lower()
            if query_lower in content_lower:
                # Boost score based on match quality
                match_score = len(query_lower) / len(content_lower)
                total_score = entry.relevance_score + match_score
                scored.append((total_score, entry))
            else:
                # Still include based on relevance
                scored.append((entry.relevance_score * 0.5, entry))

        # Sort by score and return top results
        scored.sort(key=lambda x: x[0], reverse=True)
        results = [entry for _, entry in scored[:limit]]

        # Record access
        for entry in results:
            entry.access()

        return results

    async def delete(self, id: UUID) -> bool:
        """Delete a memory entry."""
        if id in self._entries:
            del self._entries[id]
            self._embeddings.pop(id, None)
            return True
        return False

    async def clear(self, memory_type: MemoryType | None = None) -> int:
        """Clear memory entries."""
        if memory_type is None:
            count = len(self._entries)
            self._entries.clear()
            self._embeddings.clear()
            return count

        to_delete = [
            id for id, entry in self._entries.items()
            if entry.type == memory_type
        ]
        for id in to_delete:
            del self._entries[id]
            self._embeddings.pop(id, None)
        return len(to_delete)

    async def _evict_least_relevant(self) -> None:
        """Remove the least relevant entry."""
        if not self._entries:
            return

        least_relevant = min(
            self._entries.values(),
            key=lambda e: e.relevance_score,
        )
        await self.delete(least_relevant.id)


class VectorStore(MemoryStore):
    """Vector-based memory store using embeddings for semantic search."""

    def __init__(
        self,
        embedding_fn: Callable[[str], list[float]] | None = None,
        similarity_threshold: float = 0.7,
        max_entries: int = 50000,
    ):
        self.embedding_fn = embedding_fn
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self._entries: dict[UUID, MemoryEntry] = {}
        self._embeddings: dict[UUID, np.ndarray] = {}

    async def add(self, entry: MemoryEntry) -> None:
        """Add a memory entry with embedding."""
        if len(self._entries) >= self.max_entries:
            await self._evict_least_relevant()

        # Generate embedding if not provided
        if entry.embedding is None and self.embedding_fn:
            entry.embedding = self.embedding_fn(entry.content)

        self._entries[entry.id] = entry
        if entry.embedding:
            self._embeddings[entry.id] = np.array(entry.embedding)

    async def get(self, id: UUID) -> MemoryEntry | None:
        """Get a memory entry by ID."""
        entry = self._entries.get(id)
        if entry:
            entry.access()
        return entry

    async def search(
        self,
        query: str,
        limit: int = 10,
        memory_type: MemoryType | None = None,
        tags: list[str] | None = None,
    ) -> list[MemoryEntry]:
        """Search using vector similarity."""
        if not self.embedding_fn or not self._embeddings:
            return await self._text_search(query, limit, memory_type, tags)

        # Get query embedding
        query_embedding = np.array(self.embedding_fn(query))

        # Calculate similarities
        similarities: list[tuple[float, MemoryEntry]] = []
        for entry_id, embedding in self._embeddings.items():
            entry = self._entries.get(entry_id)
            if not entry or entry.is_expired():
                continue

            if memory_type and entry.type != memory_type:
                continue

            if tags and not any(tag in entry.tags for tag in tags):
                continue

            # Cosine similarity
            similarity = np.dot(query_embedding, embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(embedding) + 1e-8
            )

            if similarity >= self.similarity_threshold:
                # Combine similarity with relevance
                combined_score = 0.7 * similarity + 0.3 * entry.relevance_score
                similarities.append((combined_score, entry))

        # Sort by combined score
        similarities.sort(key=lambda x: x[0], reverse=True)
        results = [entry for _, entry in similarities[:limit]]

        for entry in results:
            entry.access()

        return results

    async def _text_search(
        self,
        query: str,
        limit: int,
        memory_type: MemoryType | None,
        tags: list[str] | None,
    ) -> list[MemoryEntry]:
        """Fallback text-based search."""
        candidates = list(self._entries.values())

        if memory_type:
            candidates = [e for e in candidates if e.type == memory_type]

        if tags:
            candidates = [
                e for e in candidates
                if any(tag in e.tags for tag in tags)
            ]

        candidates = [e for e in candidates if not e.is_expired()]

        query_lower = query.lower()
        scored = [
            (e.relevance_score + (0.5 if query_lower in e.content.lower() else 0), e)
            for e in candidates
        ]
        scored.sort(key=lambda x: x[0], reverse=True)

        return [e for _, e in scored[:limit]]

    async def delete(self, id: UUID) -> bool:
        """Delete a memory entry."""
        if id in self._entries:
            del self._entries[id]
            self._embeddings.pop(id, None)
            return True
        return False

    async def clear(self, memory_type: MemoryType | None = None) -> int:
        """Clear memory entries."""
        if memory_type is None:
            count = len(self._entries)
            self._entries.clear()
            self._embeddings.clear()
            return count

        to_delete = [
            id for id, entry in self._entries.items()
            if entry.type == memory_type
        ]
        for id in to_delete:
            del self._entries[id]
            self._embeddings.pop(id, None)
        return len(to_delete)

    async def _evict_least_relevant(self) -> None:
        """Remove the least relevant entry."""
        if not self._entries:
            return

        least_relevant = min(
            self._entries.values(),
            key=lambda e: e.relevance_score,
        )
        await self.delete(least_relevant.id)


class Memory:
    """
    High-level memory interface for agents.

    Provides unified access to different memory types
    with automatic management and optimization.
    """

    def __init__(
        self,
        store: MemoryStore | None = None,
        working_memory_size: int = 10,
        consolidation_threshold: int = 100,
    ):
        self.store = store or InMemoryStore()
        self.working_memory_size = working_memory_size
        self.consolidation_threshold = consolidation_threshold
        self._working_memory: list[MemoryEntry] = []
        self._pending_consolidation: list[MemoryEntry] = []

    async def remember(
        self,
        content: str,
        memory_type: MemoryType = MemoryType.EPISODIC,
        importance: float = 0.5,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        ttl_seconds: float | None = None,
    ) -> MemoryEntry:
        """Create and store a new memory."""
        entry = MemoryEntry(
            type=memory_type,
            content=content,
            importance=importance,
            tags=tags or [],
            metadata=metadata or {},
            expires_at=(
                datetime.now() + timedelta(seconds=ttl_seconds)
                if ttl_seconds else None
            ),
        )

        # Add to working memory if important enough
        if importance >= 0.7:
            await self._add_to_working_memory(entry)

        # Store in long-term memory
        await self.store.add(entry)

        # Check if consolidation needed
        self._pending_consolidation.append(entry)
        if len(self._pending_consolidation) >= self.consolidation_threshold:
            await self._consolidate_memories()

        return entry

    async def recall(
        self,
        query: str,
        limit: int = 5,
        memory_type: MemoryType | None = None,
        include_working: bool = True,
    ) -> list[MemoryEntry]:
        """Recall memories relevant to a query."""
        results = []

        # Check working memory first
        if include_working:
            for entry in self._working_memory:
                if query.lower() in entry.content.lower():
                    results.append(entry)

        # Search long-term memory
        long_term = await self.store.search(
            query=query,
            limit=limit,
            memory_type=memory_type,
        )

        # Merge and deduplicate
        seen_ids = {e.id for e in results}
        for entry in long_term:
            if entry.id not in seen_ids:
                results.append(entry)
                seen_ids.add(entry.id)

        # Sort by relevance and return top results
        results.sort(key=lambda e: e.relevance_score, reverse=True)
        return results[:limit]

    async def forget(self, id: UUID) -> bool:
        """Forget a specific memory."""
        # Remove from working memory
        self._working_memory = [
            e for e in self._working_memory if e.id != id
        ]
        return await self.store.delete(id)

    async def get_working_memory(self) -> list[MemoryEntry]:
        """Get current working memory contents."""
        return list(self._working_memory)

    async def clear_working_memory(self) -> None:
        """Clear working memory."""
        self._working_memory.clear()

    async def summarize_memories(
        self,
        query: str | None = None,
        memory_type: MemoryType | None = None,
        limit: int = 20,
    ) -> str:
        """Generate a summary of relevant memories."""
        if query:
            memories = await self.recall(query, limit=limit, memory_type=memory_type)
        else:
            memories = await self.store.search("", limit=limit, memory_type=memory_type)

        if not memories:
            return "No relevant memories found."

        summary_parts = []
        for i, entry in enumerate(memories, 1):
            summary_parts.append(
                f"{i}. [{entry.type.value}] {entry.content[:200]}..."
                if len(entry.content) > 200 else
                f"{i}. [{entry.type.value}] {entry.content}"
            )

        return "\n".join(summary_parts)

    async def _add_to_working_memory(self, entry: MemoryEntry) -> None:
        """Add entry to working memory, evicting if necessary."""
        if len(self._working_memory) >= self.working_memory_size:
            # Remove least relevant
            self._working_memory.sort(key=lambda e: e.relevance_score)
            self._working_memory.pop(0)

        self._working_memory.append(entry)

    async def _consolidate_memories(self) -> None:
        """Consolidate pending memories (e.g., create summaries, find patterns)."""
        # Group by tags and type
        grouped: dict[tuple[MemoryType, str], list[MemoryEntry]] = {}
        for entry in self._pending_consolidation:
            key = (entry.type, ",".join(sorted(entry.tags)))
            if key not in grouped:
                grouped[key] = []
            grouped[key].append(entry)

        # Create consolidated entries for large groups
        for (mem_type, tags_str), entries in grouped.items():
            if len(entries) >= 5:
                # Create a semantic memory summarizing the group
                summary_content = f"Consolidated memory of {len(entries)} {mem_type.value} entries"
                if tags_str:
                    summary_content += f" with tags: {tags_str}"

                consolidated = MemoryEntry(
                    type=MemoryType.SEMANTIC,
                    content=summary_content,
                    importance=0.8,
                    tags=tags_str.split(",") if tags_str else [],
                    metadata={"consolidated_count": len(entries)},
                    related_ids=[e.id for e in entries],
                )
                await self.store.add(consolidated)

        self._pending_consolidation.clear()

    def get_stats(self) -> dict[str, Any]:
        """Get memory statistics."""
        return {
            "working_memory_size": len(self._working_memory),
            "working_memory_capacity": self.working_memory_size,
            "pending_consolidation": len(self._pending_consolidation),
        }
