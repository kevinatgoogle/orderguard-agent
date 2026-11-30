# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Persistent SQLite database and vector policy retriever for OrderGuard.

All order records, policy documents, refund ledgers, escalation tickets, and
cross-session customer memory entries are strictly synthetic. In cloud
deployments, ``VertexAiSearchPolicyRetriever`` swaps in automatically when
``VERTEX_SEARCH_DATASTORE_ID`` is configured, while local development uses a
persistent SQLite-backed vector index with zero external service setup.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from app.config import get_db_path
from app.schemas import OrderLineItem, PolicyClause

_VECTOR_DIMS = 128
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def compute_text_embedding(text: str, dims: int = _VECTOR_DIMS) -> list[float]:
    """Compute a deterministic L2-normalized bag-of-word-and-bigram vector.

    Provides reproducible local semantic/lexical similarity in SQLite without
    requiring an external embedding API call during offline unit tests.
    """
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return [0.0] * dims

    vec = [0.0] * dims
    features = list(tokens) + [
        f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)
    ]
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dims
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity clamped to [0.0, 1.0]."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    return max(0.0, min(1.0, (dot + 1.0) / 2.0 if dot < 0 else dot))


_SYNTHETIC_ORDERS: tuple[dict[str, Any], ...] = (
    {
        "order_id": "ORD-1001",
        "customer_tier": "standard",
        "order_status": "in_transit",
        "days_since_delivery": None,
        "total_usd": 68.00,
        "already_refunded_usd": 0.00,
        "carrier": "SynthShip Express",
        "estimated_delivery": "2026-12-03",
        "items": [
            {
                "sku": "SKU-MOUSE-01",
                "name": "Ergonomic Wireless Mouse",
                "category": "electronics",
                "quantity": 1,
                "unit_price_usd": 48.00,
            },
            {
                "sku": "SKU-MAT-02",
                "name": "Wool Felt Desk Mat",
                "category": "home_goods",
                "quantity": 1,
                "unit_price_usd": 20.00,
            },
        ],
    },
    {
        "order_id": "ORD-1002",
        "customer_tier": "plus",
        "order_status": "delivered",
        "days_since_delivery": 5,
        "total_usd": 34.50,
        "already_refunded_usd": 0.00,
        "carrier": "SynthShip Ground",
        "estimated_delivery": "Delivered 5 days ago",
        "items": [
            {
                "sku": "SKU-MUG-04",
                "name": "Handcrafted Ceramic Mug",
                "category": "home_goods",
                "quantity": 1,
                "unit_price_usd": 34.50,
            }
        ],
    },
    {
        "order_id": "ORD-1003",
        "customer_tier": "vip",
        "order_status": "delivered",
        "days_since_delivery": 10,
        "total_usd": 249.99,
        "already_refunded_usd": 0.00,
        "carrier": "SynthShip Priority",
        "estimated_delivery": "Delivered 10 days ago",
        "items": [
            {
                "sku": "SKU-HDPH-09",
                "name": "Studio Noise-Cancelling Headphones",
                "category": "electronics",
                "quantity": 1,
                "unit_price_usd": 249.99,
            }
        ],
    },
    {
        "order_id": "ORD-1004",
        "customer_tier": "standard",
        "order_status": "delivered",
        "days_since_delivery": 45,
        "total_usd": 89.00,
        "already_refunded_usd": 0.00,
        "carrier": "SynthShip Ground",
        "estimated_delivery": "Delivered 45 days ago",
        "items": [
            {
                "sku": "SKU-SHOE-12",
                "name": "Trail Running Shoes",
                "category": "apparel",
                "quantity": 1,
                "unit_price_usd": 89.00,
            }
        ],
    },
    {
        "order_id": "ORD-1005",
        "customer_tier": "standard",
        "order_status": "delivered",
        "days_since_delivery": 3,
        "total_usd": 25.00,
        "already_refunded_usd": 0.00,
        "carrier": "Digital Delivery",
        "estimated_delivery": "Delivered 3 days ago",
        "items": [
            {
                "sku": "SKU-GIFT-25",
                "name": "SynthStore Digital Gift Card",
                "category": "digital_goods",
                "quantity": 1,
                "unit_price_usd": 25.00,
            }
        ],
    },
    {
        "order_id": "ORD-1006",
        "customer_tier": "vip",
        "order_status": "delivered",
        "days_since_delivery": 7,
        "total_usd": 420.00,
        "already_refunded_usd": 0.00,
        "carrier": "SynthShip Freight",
        "estimated_delivery": "Delivered 7 days ago",
        "items": [
            {
                "sku": "SKU-ESPR-99",
                "name": "Compact Barista Espresso Machine",
                "category": "appliances",
                "quantity": 1,
                "unit_price_usd": 420.00,
            }
        ],
    },
)

_SYNTHETIC_POLICIES: tuple[dict[str, str], ...] = (
    {
        "policy_id": "POL-01",
        "title": "Standard 30-Day Return & Refund Window",
        "category": "general",
        "content": (
            "Physical merchandise in home_goods, apparel, electronics, and "
            "appliances may be refunded within 30 calendar days of delivery for "
            "damaged_item, wrong_item, defective_hardware, or changed_mind."
        ),
    },
    {
        "policy_id": "POL-02",
        "title": "High-Value Refund Human Approval Policy",
        "category": "refund_controls",
        "content": (
            "Any refund exceeding $100.00 USD or classified as a fraud_dispute "
            "requires explicit human-in-the-loop (HITL) approval before funds "
            "are released. Refunds may never exceed the remaining order balance."
        ),
    },
    {
        "policy_id": "POL-03",
        "title": "Electronics & Appliances 90-Day Defective Hardware Warranty",
        "category": "electronics",
        "content": (
            "Electronics and appliances experiencing defective_hardware between "
            "day 31 and day 90 after delivery do not qualify for instant "
            "self-service refund; agents must open a warranty_exception "
            "escalation ticket for specialist review."
        ),
    },
    {
        "policy_id": "POL-04",
        "title": "Final-Sale Digital Goods Policy",
        "category": "digital_goods",
        "content": (
            "Digital gift cards and downloadable software (category: "
            "digital_goods) are final sale and non-refundable once delivered, "
            "except in verified fraud_dispute cases which require ticket escalation."
        ),
    },
    {
        "policy_id": "POL-05",
        "title": "In-Transit & Late Delivery Policy",
        "category": "shipping",
        "content": (
            "Orders still in_transit cannot receive a standard refund until "
            "delivery occurs or the shipment is confirmed lost. If an order is "
            "marked late_delivery or lost in transit, escalate a carrier_loss ticket."
        ),
    },
    {
        "policy_id": "POL-06",
        "title": "VIP Customer Extended Support Benefits",
        "category": "loyalty",
        "content": (
            "VIP tier customers receive priority 4-hour SLA on escalated "
            "tickets and waived restocking fees on eligible damaged or defective "
            "returns; high-value HITL approval above $100.00 still strictly applies."
        ),
    },
)


@runtime_checkable
class PolicyRetriever(Protocol):
    """Protocol for persistent return-policy vector/search retrieval."""

    @property
    def backend_name(self) -> Literal["sqlite_vector", "vertex_ai_search"]: ...

    def search(self, query: str, top_k: int = 3) -> list[PolicyClause]: ...


class OrderGuardStore:
    """Persistent SQLite store for synthetic orders, vector policies, refunds, tickets, and memory."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        resolved = Path(db_path) if db_path is not None else get_db_path()
        self._db_path = resolved
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema_and_seed()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema_and_seed(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    customer_tier TEXT NOT NULL,
                    order_status TEXT NOT NULL,
                    days_since_delivery INTEGER,
                    total_usd REAL NOT NULL,
                    already_refunded_usd REAL NOT NULL DEFAULT 0.0,
                    carrier TEXT NOT NULL,
                    estimated_delivery TEXT NOT NULL,
                    items_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS policy_documents (
                    policy_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS refunds (
                    refund_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL,
                    amount_usd REAL NOT NULL,
                    reason TEXT NOT NULL,
                    justification TEXT NOT NULL,
                    human_approved INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS escalation_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    category TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    assigned_queue TEXT NOT NULL,
                    sla_hours INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS customer_memories (
                    memory_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            for order in _SYNTHETIC_ORDERS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO orders (
                        order_id, customer_tier, order_status, days_since_delivery,
                        total_usd, already_refunded_usd, carrier, estimated_delivery,
                        items_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        order["order_id"],
                        order["customer_tier"],
                        order["order_status"],
                        order["days_since_delivery"],
                        order["total_usd"],
                        order["already_refunded_usd"],
                        order["carrier"],
                        order["estimated_delivery"],
                        json.dumps(order["items"]),
                    ),
                )

            for policy in _SYNTHETIC_POLICIES:
                searchable = f"{policy['title']} {policy['category']} {policy['content']}"
                embedding = compute_text_embedding(searchable)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO policy_documents (
                        policy_id, title, category, content, embedding_json
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        policy["policy_id"],
                        policy["title"],
                        policy["category"],
                        policy["content"],
                        json.dumps(embedding),
                    ),
                )

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        """Fetch a synthetic order record by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE order_id = ?", (order_id,)
            ).fetchone()
        if row is None:
            return None
        items = [OrderLineItem.model_validate(i) for i in json.loads(row["items_json"])]
        return {
            "order_id": row["order_id"],
            "customer_tier": row["customer_tier"],
            "order_status": row["order_status"],
            "days_since_delivery": row["days_since_delivery"],
            "total_usd": float(row["total_usd"]),
            "already_refunded_usd": float(row["already_refunded_usd"]),
            "carrier": row["carrier"],
            "estimated_delivery": row["estimated_delivery"],
            "items": items,
        }

    def list_order_ids(self) -> list[str]:
        """List all synthetic order IDs (for helpful guided recovery messages)."""
        with self._connect() as conn:
            rows = conn.execute("SELECT order_id FROM orders ORDER BY order_id").fetchall()
        return [str(r["order_id"]) for r in rows]

    def record_refund(
        self,
        *,
        order_id: str,
        amount_usd: float,
        reason: str,
        justification: str,
        human_approved: bool,
    ) -> str:
        """Persist a synthetic refund transaction and update the order balance."""
        refund_id = f"REF-{uuid.uuid4().hex[:8].upper()}"
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT total_usd, already_refunded_usd FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Order {order_id} not found")
            new_refunded = round(float(row["already_refunded_usd"]) + amount_usd, 2)
            new_status = (
                "refunded" if new_refunded >= float(row["total_usd"]) else None
            )
            conn.execute(
                """
                INSERT INTO refunds (
                    refund_id, order_id, amount_usd, reason, justification,
                    human_approved, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    refund_id,
                    order_id,
                    round(amount_usd, 2),
                    reason,
                    justification,
                    int(human_approved),
                    now,
                ),
            )
            if new_status is not None:
                conn.execute(
                    "UPDATE orders SET already_refunded_usd = ?, order_status = ? WHERE order_id = ?",
                    (new_refunded, new_status, order_id),
                )
            else:
                conn.execute(
                    "UPDATE orders SET already_refunded_usd = ? WHERE order_id = ?",
                    (new_refunded, order_id),
                )
        return refund_id

    def create_escalation_ticket(
        self,
        *,
        order_id: str,
        severity: str,
        category: str,
        summary: str,
        customer_tier: str,
    ) -> dict[str, Any]:
        """Persist a synthetic priority escalation ticket."""
        ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        queue_map = {
            "warranty_exception": "warranty-review-ops",
            "high_value_damage": "high-value-claims",
            "fraud_review": "trust-and-safety-review",
            "carrier_loss": "logistics-claims-ops",
            "policy_dispute": "tier2-customer-advocacy",
        }
        assigned_queue = queue_map.get(category, "tier2-customer-advocacy")
        if severity == "critical" or customer_tier == "vip":
            sla_hours = 4
        else:
            sla_hours = 24
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO escalation_tickets (
                    ticket_id, order_id, severity, category, summary,
                    assigned_queue, sla_hours, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id,
                    order_id,
                    severity,
                    category,
                    summary,
                    assigned_queue,
                    sla_hours,
                    now,
                ),
            )
        return {
            "ticket_id": ticket_id,
            "assigned_queue": assigned_queue,
            "sla_hours": sla_hours,
        }

    def save_memory_summary(
        self, *, user_id: str, session_id: str, summary: str
    ) -> str:
        """Persist a PII-scrubbed cross-session memory summary."""
        memory_id = f"MEM-{uuid.uuid4().hex[:8].upper()}"
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO customer_memories (
                    memory_id, user_id, session_id, summary, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (memory_id, user_id, session_id, summary, now),
            )
        return memory_id

    def list_memory_summaries(self, user_id: str, limit: int = 5) -> list[str]:
        """Retrieve recent scrubbed memory summaries for a user across sessions."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT summary FROM customer_memories
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [str(r["summary"]) for r in rows]

    def search_policy_vectors(self, query: str, top_k: int = 3) -> list[PolicyClause]:
        """Search policy documents using persistent SQLite embeddings + lexical boost."""
        query_vec = compute_text_embedding(query)
        query_tokens = set(_TOKEN_RE.findall(query.lower()))

        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM policy_documents").fetchall()

        scored: list[tuple[float, PolicyClause]] = []
        for row in rows:
            doc_vec = json.loads(row["embedding_json"])
            vec_score = cosine_similarity(query_vec, doc_vec)
            doc_tokens = set(
                _TOKEN_RE.findall(
                    f"{row['title']} {row['category']} {row['content']}".lower()
                )
            )
            overlap = (
                len(query_tokens & doc_tokens) / max(1, len(query_tokens))
                if query_tokens
                else 0.0
            )
            blended = round(min(1.0, 0.65 * vec_score + 0.35 * overlap), 4)
            scored.append(
                (
                    blended,
                    PolicyClause(
                        policy_id=str(row["policy_id"]),
                        title=str(row["title"]),
                        category=str(row["category"]),
                        content=str(row["content"]),
                        similarity_score=blended,
                    ),
                )
            )

        scored.sort(key=lambda item: item[0], reverse=True)
        return [clause for _, clause in scored[:top_k]]


class SqliteVectorPolicyRetriever:
    """Local persistent SQLite vector retriever for return policies."""

    def __init__(self, store: OrderGuardStore) -> None:
        self._store = store

    @property
    def backend_name(self) -> Literal["sqlite_vector", "vertex_ai_search"]:
        return "sqlite_vector"

    def search(self, query: str, top_k: int = 3) -> list[PolicyClause]:
        return self._store.search_policy_vectors(query=query, top_k=top_k)


class VertexAiSearchPolicyRetriever:
    """Cloud retriever backed by Google Cloud Vertex AI Search (Discovery Engine)."""

    def __init__(
        self,
        *,
        datastore_id: str,
        client: Any | None = None,
    ) -> None:
        self._datastore_id = datastore_id
        self._client = client

    @property
    def backend_name(self) -> Literal["sqlite_vector", "vertex_ai_search"]:
        return "vertex_ai_search"

    def _get_client(self) -> Any:
        if self._client is None:
            from google.cloud import discoveryengine_v1 as discoveryengine

            self._client = discoveryengine.SearchServiceClient()
        return self._client

    def search(self, query: str, top_k: int = 3) -> list[PolicyClause]:
        from google.cloud import discoveryengine_v1 as discoveryengine

        serving_config = f"{self._datastore_id}/servingConfigs/default_search"
        request = discoveryengine.SearchRequest(
            serving_config=serving_config,
            query=query,
            page_size=top_k,
        )
        results = self._get_client().search(request)
        clauses: list[PolicyClause] = []
        for idx, item in enumerate(results, start=1):
            doc = item.document
            struct_data = dict(doc.derived_struct_data) if doc.derived_struct_data else {}
            clauses.append(
                PolicyClause(
                    policy_id=str(doc.id or f"VAIS-{idx}"),
                    title=str(struct_data.get("title", "Return Policy Clause")),
                    category=str(struct_data.get("category", "general")),
                    content=str(
                        struct_data.get("snippet", struct_data.get("content", ""))
                    ),
                    similarity_score=round(max(0.1, 1.0 - (idx - 1) * 0.1), 4),
                )
            )
        return clauses


_STORE: OrderGuardStore | None = None
_RETRIEVER: PolicyRetriever | None = None


def get_store() -> OrderGuardStore:
    """Return the process-wide persistent OrderGuardStore."""
    global _STORE
    if _STORE is None:
        _STORE = OrderGuardStore()
    return _STORE


def set_store(store: OrderGuardStore | None) -> None:
    """Override the process-wide store (used by unit tests)."""
    global _STORE, _RETRIEVER
    _STORE = store
    _RETRIEVER = None


def get_policy_retriever() -> PolicyRetriever:
    """Return Vertex AI Search retriever if configured, else SQLite vector store."""
    global _RETRIEVER
    if _RETRIEVER is not None:
        return _RETRIEVER
    datastore_id = os.getenv("VERTEX_SEARCH_DATASTORE_ID", "").strip()
    if datastore_id:
        _RETRIEVER = VertexAiSearchPolicyRetriever(datastore_id=datastore_id)
    else:
        _RETRIEVER = SqliteVectorPolicyRetriever(get_store())
    return _RETRIEVER


def set_policy_retriever(retriever: PolicyRetriever | None) -> None:
    """Override the active policy retriever (used by unit tests)."""
    global _RETRIEVER
    _RETRIEVER = retriever
