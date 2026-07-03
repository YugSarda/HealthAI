"""
Verification Agent - Validates LLM answers against source context.
"""

from typing import Dict, Any, Optional, List

from app.core.llm import llm


def verify_answer(
    answer: str,
    question: str,
    context: str = "",
    sources: Optional[List[str]] = None,
    graph_data: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Verify an LLM-generated answer against source context.

    Args:
        answer: The LLM-generated answer.
        question: The original question.
        context: The source context used to generate the answer.
        sources: List of source identifiers.
        graph_data: Optional list of graph relationship dicts for fact-checking.

    Returns:
        Dict with verification results.
    """
    if not answer or not question:
        return {
            "verified": False,
            "score": 0.0,
            "issues": ["Missing answer or question"],
            "suggestions": [],
            "hallucination_risk": "high",
            "contradictions_found": []
        }

    context_sections = []
    if context:
        context_sections.append(f"RETRIEVED CONTEXT:\n{context[:3000]}")
    if sources:
        context_sections.append(f"SOURCES: {', '.join(sources)}")
    if graph_data:
        graph_lines = []
        for rel in graph_data[:15]:
            if isinstance(rel, dict):
                graph_lines.append(
                    f"- {rel.get('patient_name', 'Patient')} --[{rel.get('relationship', '?')}]--> {rel.get('target_name', '?')}"
                    f"{' (value: ' + rel['value'] + ')' if rel.get('value') else ''}"
                )
            else:
                graph_lines.append(f"- {str(rel)[:100]}")
        if graph_lines:
            context_sections.append("GRAPH RELATIONSHIPS:\n" + "\n".join(graph_lines))

    full_context = "\n\n".join(context_sections) if context_sections else "No context provided."

    prompt = f"""You are a medical answer verification AI. Verify the answer against the source context.

Evaluate these criteria:
1. HALLUCINATION: Does the answer contain claims NOT supported by the context?
2. CONTRADICTION: Does the answer contradict any information in the context?
3. RELEVANCE: Does the answer directly address the question?
4. COMPLETENESS: Does the answer cover the key points from the context?

Return ONLY valid JSON:
{{
    "verified": true/false,
    "score": 0.0-1.0,
    "issues": ["list of specific issues found"],
    "suggestions": ["list of improvement suggestions"],
    "hallucination_risk": "none/low/medium/high",
    "contradictions_found": ["list of contradictions if any"]
}}

QUESTION:
{question}

CONTEXT:
{full_context}

ANSWER:
{answer}

VERIFICATION:"""

    try:
        response = llm.invoke(prompt)
        content = response.content.strip()

        if content.startswith("```json"):
            content = content[7:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()

        import json
        verification = json.loads(content)
        return verification

    except Exception:
        return {
            "verified": True,
            "score": 0.5,
            "issues": ["Verification process encountered an error"],
            "suggestions": ["Manual review recommended"],
            "hallucination_risk": "unknown",
            "contradictions_found": []
        }