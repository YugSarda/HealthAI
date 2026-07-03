"""
Hybrid Graph RAG - True vector + graph retrieval with reranking.
"""

import asyncio
from typing import Dict, Any, Optional, List, Tuple

from app.rag.vector_retriever import search_vector
from app.rag.graph_retriever import graph_search, GraphSearchResult, GraphRelationship
from app.rag.reranker import rerank_documents
from app.core.llm import llm
from app.services.patient_memory import get_patient_summary, get_patient_trends


def _chunk_text(text: str, chunk_size: int = 500) -> str:
    if not text:
        return ""
    if len(text) <= chunk_size * 3:
        return text
    chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    if len(chunks) > 6:
        return "\n\n...\n\n".join(chunks[:3] + chunks[-3:])
    return "\n\n".join(chunks)


def _format_graph_context(graph_result: GraphSearchResult) -> Tuple[str, List[Dict]]:
    if not graph_result or not graph_result.has_data():
        return "[No patient graph data found.]", []

    lines = []
    evidence = []
    seen = set()

    for rel in graph_result.relationships:
        key = f"{rel.patient_name}|{rel.relationship}|{rel.target_name}"
        if key not in seen:
            seen.add(key)
            if rel.value:
                lines.append(f"- {rel.patient_name} {rel.relationship} {rel.target_name} (value: {rel.value})")
                evidence.append({
                    "source": "Neo4j Graph",
                    "type": rel.relationship,
                    "content": f"{rel.patient_name} {rel.relationship} {rel.target_name}: {rel.value}"
                })
            else:
                lines.append(f"- {rel.patient_name} {rel.relationship} {rel.target_name}")
                evidence.append({
                    "source": "Neo4j Graph",
                    "type": rel.relationship,
                    "content": f"{rel.patient_name} {rel.relationship} {rel.target_name}"
                })

    if not lines:
        return "[No patient graph data found.]", []

    return "\n".join(lines), evidence


def _format_vector_context(vector_results: Dict[str, Any]) -> Tuple[str, List[str], List[Dict], List[Dict]]:
    if not vector_results:
        return "[No document context found.]", [], [], []

    documents = vector_results.get("documents", [[]])
    metadatas = vector_results.get("metadatas", [[]])
    distances = vector_results.get("distances", [[]])

    if not documents or not documents[0]:
        return "[No document context found.]", [], [], []

    context_parts = []
    doc_list = []
    meta_list = []
    evidence_list = []

    for i, doc in enumerate(documents[0]):
        chunked = _chunk_text(str(doc))
        distance = distances[0][i] if distances and distances[0] and i < len(distances[0]) else 0
        relevance = 1 - (distance / 2) if distance else 0.5

        context_parts.append(f"[Document {i + 1}] (relevance: {relevance:.2f}):\n{chunked}")
        doc_list.append(str(doc))
        meta = metadatas[0][i] if metadatas and metadatas[0] and i < len(metadatas[0]) else {}
        meta_list.append(meta)

        chunk_type = meta.get("chunk_type", "document")
        source = meta.get("source", "unknown")
        evidence_list.append({
            "source": f"ChromaDB ({chunk_type})",
            "type": chunk_type,
            "content": str(doc)[:200] + "..." if len(str(doc)) > 200 else str(doc),
            "relevance": round(relevance, 2),
            "document": source
        })

    return "\n\n".join(context_parts), doc_list, meta_list, evidence_list


def _understand_query(query: str, patient: str) -> str:
    enhanced = query.strip()
    if patient and patient.lower() not in query.lower():
        enhanced = f"{enhanced} (patient: {patient})"

    medical_expansions = {
        "meds": "medications drugs prescriptions",
        "labs": "laboratory tests blood work",
        "dx": "diagnosis disease condition",
        "hx": "history medical history",
        "rx": "prescription medications",
    }

    query_lower = query.lower()
    for abbrev, expansion in medical_expansions.items():
        if abbrev in query_lower:
            enhanced = f"{enhanced} {expansion}"

    return enhanced


def _merge_reranked(reranked: List[Dict], top_k: int = 5) -> List[str]:
    parts = []
    for i, r in enumerate(reranked[:top_k]):
        parts.append(f"[Document {i + 1}] (relevance: {r['score']:.2f}):\n{_chunk_text(r['document'])}")
    return parts


async def _build_context_async(query: str, patient: str) -> Tuple[str, str, str, str, str, List[Dict], Dict[str, Any]]:
    all_evidence = []
    stats = {
        "vector_docs_found": 0,
        "graph_rels_found": 0,
        "patient_history_available": False,
        "lab_trends_available": False
    }

    enhanced_query = _understand_query(query, patient)

    async def get_vector():
        vec_results = await asyncio.to_thread(
            search_vector, enhanced_query, 8,
            {"patient": patient} if patient and patient != "Unknown" else None
        )
        vec_ctx, docs, metas, vec_evidence = _format_vector_context(vec_results)

        if not docs:
            vec_results = await asyncio.to_thread(search_vector, enhanced_query, 8, None)
            vec_ctx, docs, metas, vec_evidence = _format_vector_context(vec_results)

        stats["vector_docs_found"] = len(docs)

        if docs:
            reranked = await asyncio.to_thread(rerank_documents, enhanced_query, docs, metas, 5)
            reranked_parts = _merge_reranked(reranked)
            return reranked_parts, vec_evidence
        return [], vec_evidence

    async def get_graph():
        graph_result = await asyncio.to_thread(graph_search, patient)
        graph_ctx, graph_evidence = _format_graph_context(graph_result)
        stats["graph_rels_found"] = len(graph_evidence)
        return graph_ctx, graph_evidence

    async def get_memory():
        memory_ctx = ""
        lab_ctx = ""
        if patient and patient != "Unknown":
            try:
                summary = await asyncio.to_thread(get_patient_summary, patient)
                if summary and summary.get("total_visits", 0) > 0:
                    stats["patient_history_available"] = True
                    memory_ctx = (
                        f"Total Visits: {summary['total_visits']}\n"
                        f"First Visit: {summary.get('first_visit', 'N/A')}\n"
                        f"Last Visit: {summary.get('last_visit', 'N/A')}\n"
                        f"Diseases: {', '.join(summary.get('unique_diseases', []) or ['None'])}\n"
                        f"Symptoms: {', '.join(summary.get('unique_symptoms', []) or ['None'])}\n"
                        f"Medications: {', '.join(summary.get('unique_medications', []) or ['None'])}\n"
                        f"Lab Tests: {', '.join(summary.get('unique_lab_tests', []) or ['None'])}\n"
                        f"Procedures: {', '.join(summary.get('unique_procedures', []) or ['None'])}\n"
                        f"Findings: {', '.join(summary.get('unique_findings', []) or ['None'])}"
                    )
                    all_evidence.append({
                        "source": "Patient Memory",
                        "type": "history_summary",
                        "content": f"{summary['total_visits']} visits, {len(summary.get('unique_diseases', []))} diseases"
                    })

                trends = await asyncio.to_thread(get_patient_trends, patient)
                if trends:
                    stats["lab_trends_available"] = True
                    trend_lines = []
                    for t in trends[:10]:
                        trend_lines.append(f"  {t.get('recorded_date', '?')}: {t.get('metric_name', '?')} = {t.get('metric_value', '?')}")
                    if trend_lines:
                        lab_ctx = "\n".join(trend_lines)
                        all_evidence.append({
                            "source": "Patient Memory",
                            "type": "lab_trends",
                            "content": f"{len(trends)} trend data points"
                        })
            except Exception:
                pass

        return memory_ctx, lab_ctx

    (reranked_parts, vector_evidence), (graph_ctx, graph_evidence), (memory_ctx, lab_ctx) = await asyncio.gather(
        get_vector(),
        get_graph(),
        get_memory()
    )

    all_evidence.extend(vector_evidence)
    all_evidence.extend(graph_evidence)

    vector_ctx_str = "\n".join(reranked_parts) if reranked_parts else "[No relevant documents found.]"
    graph_ctx_str = graph_ctx
    memory_ctx_str = memory_ctx if memory_ctx else "[No patient history summary available.]"
    lab_ctx_str = lab_ctx if lab_ctx else "[No lab trend data available.]"

    full_parts = []
    full_parts.append("=== VECTOR KNOWLEDGE BASE ===")
    full_parts.append(vector_ctx_str)
    full_parts.append("\n=== PATIENT GRAPH RELATIONSHIPS ===")
    full_parts.append(graph_ctx_str)
    if memory_ctx:
        full_parts.append("\n=== PATIENT HISTORY SUMMARY ===")
        full_parts.append(memory_ctx_str)
    if lab_ctx:
        full_parts.append("\n=== LAB TRENDS ===")
        full_parts.append(lab_ctx_str)
    full_context = "\n".join(full_parts)

    return vector_ctx_str, graph_ctx_str, memory_ctx_str, lab_ctx_str, full_context, all_evidence, stats


def _calculate_confidence(answer: str, evidence: List[Dict], stats: Dict[str, Any]) -> float:
    score = 0.5

    if stats["vector_docs_found"] > 0:
        score += 0.15
    if stats["graph_rels_found"] > 0:
        score += 0.1
    if stats["patient_history_available"]:
        score += 0.1
    if stats["lab_trends_available"]:
        score += 0.05

    insufficient_indicators = [
        "insufficient data", "not enough information", "cannot determine",
        "no data available", "i don't have enough"
    ]
    answer_lower = answer.lower()
    for indicator in insufficient_indicators:
        if indicator in answer_lower:
            score -= 0.3
            break

    return max(0.0, min(1.0, score))


def _build_structured_prompt(
    query: str,
    vector_ctx: str,
    graph_ctx: str,
    memory_ctx: str,
    lab_ctx: str,
) -> str:
    return f"""You are a medical AI assistant acting as a Clinical Copilot. Answer the question ONLY using the structured sections below.

CRITICAL RULES:
- Answer ONLY from the sections below — cite which section you used
- If [VECTOR KNOWLEDGE BASE] says "No relevant documents found" → say "No document records available"
- If [PATIENT GRAPH] says "No patient graph data found" → say "No relationship data available"
- If a section is empty or lacking data, acknowledge it explicitly per section
- Do NOT make up or hallucinate information not present in any section
- Be concise and clinically relevant

RETRIEVED KNOWLEDGE SECTIONS:

[VECTOR KNOWLEDGE BASE]
{vector_ctx}

[PATIENT GRAPH RELATIONSHIPS]
{graph_ctx}

[PATIENT HISTORY SUMMARY]
{memory_ctx}

[LAB TRENDS]
{lab_ctx}

QUESTION:
{query}

ANSWER:"""


async def answer_query(query: str, patient: str, metadata_filter: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """
    Answer a medical question using Hybrid Graph RAG with source citations.

    Args:
        query: The medical question.
        patient: Patient name for context.

    Returns:
        Dict with 'answer', 'sources', 'retrieved_context', 'graph_data',
             'confidence_score', 'evidence', and 'explanation' keys.
    """
    if not query or not query.strip():
        return {
            "answer": "Please provide a valid question.",
            "sources": [],
            "retrieved_context": "",
            "graph_data": [],
            "confidence_score": 0.0,
            "evidence": [],
            "explanation": "No query provided."
        }

    if not patient or not patient.strip():
        return {
            "answer": "Please provide a valid patient name.",
            "sources": [],
            "retrieved_context": "",
            "graph_data": [],
            "confidence_score": 0.0,
            "evidence": [],
            "explanation": "No patient specified."
        }

    try:
        vector_ctx, graph_ctx, memory_ctx, lab_ctx, full_context, evidence, stats = await _build_context_async(query, patient)

        if stats["vector_docs_found"] == 0 and stats["graph_rels_found"] == 0:
            return {
                "answer": "Insufficient Data - I don't have enough information to answer that question. Please upload the patient's medical documents first.",
                "sources": [],
                "retrieved_context": full_context,
                "graph_data": [],
                "confidence_score": 0.1,
                "evidence": [],
                "explanation": "No relevant patient data found in vector store, graph database, or patient memory."
            }

        prompt = _build_structured_prompt(query, vector_ctx, graph_ctx, memory_ctx, lab_ctx)
        response = await asyncio.to_thread(llm.invoke, prompt)
        answer = response.content.strip()

        confidence_score = _calculate_confidence(answer, evidence, stats)

        sources = []
        if stats["vector_docs_found"] > 0:
            sources.append("Vector Knowledge Base")
        if stats["graph_rels_found"] > 0:
            sources.append("Patient Graph Relationships")
        if stats["patient_history_available"]:
            sources.append("Patient History Summary")
        if stats["lab_trends_available"]:
            sources.append("Lab Trends")

        explanation_parts = [
            "Answer generated using Hybrid Graph RAG (async):",
            f"- Vector search found {stats['vector_docs_found']} relevant documents",
            f"- Graph search found {stats['graph_rels_found']} relationships",
            f"- Patient history: {'Available' if stats['patient_history_available'] else 'Not available'}",
            f"- Lab trends: {'Available' if stats['lab_trends_available'] else 'Not available'}",
            f"- Confidence score: {confidence_score:.2f}"
        ]
        explanation = "\n".join(explanation_parts)

        graph_data_list = []
        if graph_ctx and graph_ctx != "[No patient graph data found.]":
            graph_data_list = [{"section": "graph", "content": graph_ctx}]

        return {
            "answer": answer,
            "sources": sources,
            "retrieved_context": full_context,
            "graph_data": graph_data_list,
            "confidence_score": round(confidence_score, 2),
            "evidence": evidence[:10],
            "explanation": explanation,
            "supporting_evidence": [
                {"source": e["source"], "content": e["content"][:150] + "..." if len(e["content"]) > 150 else e["content"]}
                for e in evidence[:5]
            ]
        }

    except Exception as e:
        return {
            "answer": f"An error occurred while processing your query: {str(e)}",
            "sources": [],
            "retrieved_context": "",
            "graph_data": [],
            "confidence_score": 0.0,
            "evidence": [],
            "explanation": "Error during retrieval or generation."
        }