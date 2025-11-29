import os
from typing import List, Dict, Any, Optional
from app.services.embeddings import embed_text
import asyncpg
from dotenv import load_dotenv

load_dotenv()

# Use your existing database URL
SUPABASE_DB_URL = os.getenv("DB_URL")

# Global connection pool (singleton pattern)
_pool: Optional[asyncpg.Pool] = None


async def get_pool() -> asyncpg.Pool:
    """Get or create the global connection pool."""
    global _pool
    if _pool is None or _pool._closed:
        if not SUPABASE_DB_URL:
            raise RuntimeError("SUPABASE_DB_URL (or DATABASE_URL) must be set")
        _pool = await asyncpg.create_pool(
            dsn=SUPABASE_DB_URL, min_size=1, max_size=10, command_timeout=30
        )
    return _pool


async def close_pool():
    """Close the global connection pool (call on app shutdown)."""
    global _pool
    if _pool is not None and not _pool._closed:
        await _pool.close()
        _pool = None


async def search_research_chunks_from_text(
    query_text: str,
    top_k: int = 10,
    domain: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    1. Embed query_text using your existing embed_text()
    2. Call agent.search_research_chunks on Supabase Postgres
    3. Return structured research items for use in prompts
    """

    if not SUPABASE_DB_URL:
        raise RuntimeError("SUPABASE_DB_URL (or DATABASE_URL) must be set")

    # 1. Embed the query
    query_embedding = embed_text(query_text)  # <-- your existing embedding fn
    if query_embedding is None:
        raise ValueError("Failed to generate embedding for query_text")

    # Convert vector to pgvector literal: '[0.1, 0.2, 0.3]'
    emb_list = query_embedding.tolist()
    emb_literal = "[" + ", ".join(f"{x:.6f}" for x in emb_list) + "]"

    # 2. Query Supabase Postgres using reusable pool
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT 
                id,
                chunk_id,
                paper_id,
                filename,
                section,
                domain,
                content,
                distance
            FROM agent.search_research_chunks($1::vector, $2, $3)
            """,
            emb_literal,
            top_k,
            domain,
        )

    # 3. Return structured results
    results: List[Dict[str, Any]] = []
    for r in rows:
        results.append(
            {
                "id": r["id"],
                "chunk_id": r["chunk_id"],
                "paper_id": r["paper_id"],
                "filename": r["filename"],
                "section": r["section"],
                "domain": r["domain"],
                "content": r["content"],
                "distance": float(r["distance"]),
            }
        )

    return results


def format_research_context(chunks: List[Dict[str, Any]], max_chars: int = 500) -> str:
    """Make chunks readable and prompt-friendly for Claude/Gemini."""
    lines = []
    for c in chunks:
        lines.append(
            f"[chunk_id={c['chunk_id']}, paper_id={c['paper_id']}, "
            f"filename={c['filename']}, section={c['section']}, domain={c['domain']}]"
        )
        lines.append((c["content"] or "")[:max_chars])
        lines.append("")  # blank line
    return "\n".join(lines).strip()
