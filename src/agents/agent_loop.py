"""
Bounded multi-hop reasoning agent: plan -> retrieve / SQL / graph -> verify -> answer.

Enforces `max_steps` and records a full execution trace for auditability.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from src.agents.router import QueryRouter
from src.agents.text_to_sql import TextToSQLEngine
from src.retrieval.graph_rag import EntityGraphIndex


@dataclass
class AgentStep:
    step: int
    action: str
    detail: str
    output_summary: str


@dataclass
class AgentResult:
    route: str
    answer: str
    sql_used: str | None = None
    sql_rows: list[dict[str, Any]] = field(default_factory=list)
    graph_context: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)


class BoundedAgent:
    def __init__(
        self,
        router: QueryRouter | None = None,
        sql_engine: TextToSQLEngine | None = None,
        graph_index: EntityGraphIndex | None = None,
        max_steps: int = 4,
    ):
        self.router = router or QueryRouter()
        self.sql_engine = sql_engine
        self.graph_index = graph_index
        self.max_steps = max(1, max_steps)

    def run(
        self,
        query: str,
        org_id: str = "default",
        rag_fn: Any | None = None,
    ) -> AgentResult:
        trace: list[AgentStep] = []
        decision = self.router.route(query)
        trace.append(
            AgentStep(
                step=1,
                action="plan_route",
                detail=f"Routed to '{decision.route}'",
                output_summary=decision.reason,
            )
        )

        sql_used: str | None = None
        sql_rows: list[dict[str, Any]] = []
        graph_context = ""
        sources: list[dict[str, Any]] = []
        answer_parts: list[str] = []

        step_num = 2
        if (
            decision.route in ("sql", "agent")
            and self.sql_engine is not None
            and step_num <= self.max_steps
        ):
            sql_res = self.sql_engine.query(query, org_id=org_id)
            sql_used = sql_res.sql
            sql_rows = sql_res.rows
            trace.append(
                AgentStep(
                    step=step_num,
                    action="execute_safe_sql",
                    detail=sql_used,
                    output_summary=f"Returned {sql_res.row_count} row(s)",
                )
            )
            step_num += 1
            if sql_rows:
                preview = "; ".join(
                    ", ".join(f"{k}={v}" for k, v in r.items()) for r in sql_rows[:5]
                )
                answer_parts.append(f"Structured data ({sql_res.row_count} row(s)): {preview}")

        if self.graph_index is not None and step_num <= self.max_steps:
            graph_context = self.graph_index.query_context(query)
            if graph_context:
                trace.append(
                    AgentStep(
                        step=step_num,
                        action="traverse_entity_graph",
                        detail="Multi-hop entity expansion",
                        output_summary=f"{len(graph_context.splitlines())} edge(s) found",
                    )
                )
                step_num += 1
                answer_parts.append(f"Entity links:\n{graph_context}")

        if decision.route in ("rag", "agent") and rag_fn is not None and step_num <= self.max_steps:
            rag_res = rag_fn(query)
            sources = rag_res.get("sources", [])
            trace.append(
                AgentStep(
                    step=step_num,
                    action="retrieve_documents",
                    detail="Hybrid RAG retrieval",
                    output_summary=f"Retrieved {len(sources)} source(s)",
                )
            )
            if rag_res.get("answer"):
                answer_parts.append(str(rag_res["answer"]))

        final_answer = (
            "\n\n".join(answer_parts)
            if answer_parts
            else ("No structured records or policy documents matched this query.")
        )

        return AgentResult(
            route=decision.route,
            answer=final_answer,
            sql_used=sql_used,
            sql_rows=sql_rows,
            graph_context=graph_context,
            sources=sources,
            trace=[asdict(s) for s in trace],
        )
