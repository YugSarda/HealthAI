"""
Medical Entity Extraction Agent.

Uses LLM with structured prompting to extract medical entities from text.
Processes chunks in parallel for faster extraction.
"""

import json
import re
from typing import Dict, List, Optional, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

from app.core.llm import llm
from app.core.chunker import chunk_text

MAX_WORKERS = 3


def _clean_json_response(content: str) -> str:
    """Aggressively clean LLM response to extract valid JSON."""
    if not content:
        return ""
    content = content.strip()
    content = re.sub(r'```(?:json)?', '', content)
    start = content.find('{')
    end = content.rfind('}')
    if start != -1 and end != -1 and end > start:
        content = content[start:end + 1]
    content = re.sub(r',\s*}', '}', content)
    content = re.sub(r',\s*\]', ']', content)
    content = re.sub(r"'([^']*?)'", r'"\1"', content)
    content = content.replace('\\"', '"')
    return content.strip()


def _merge_extractions(extractions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge multiple extraction results from different chunks."""
    merged = {
        "patient_name": "Unknown",
        "diseases": [],
        "symptoms": [],
        "medications": [],
        "lab_tests": [],
        "procedures": [],
        "findings": [],
        "doctor_notes": [],
        "dates": [],
    }

    seen_diseases = set()
    seen_symptoms = set()
    seen_medications = set()
    seen_labs = set()
    seen_procedures = set()
    seen_findings = set()
    seen_notes = set()
    seen_dates = set()

    for ext in extractions:
        if not isinstance(ext, dict):
            continue

        if merged["patient_name"] == "Unknown":
            name = ext.get("patient_name", "Unknown")
            if name and name != "Unknown":
                merged["patient_name"] = name

        for d in ext.get("diseases", []):
            if isinstance(d, str) and d.strip() and d.lower() not in seen_diseases:
                seen_diseases.add(d.lower())
                merged["diseases"].append(d.strip())

        for s in ext.get("symptoms", []):
            if isinstance(s, str) and s.strip() and s.lower() not in seen_symptoms:
                seen_symptoms.add(s.lower())
                merged["symptoms"].append(s.strip())

        for m in ext.get("medications", []):
            if isinstance(m, str) and m.strip() and m.lower() not in seen_medications:
                seen_medications.add(m.lower())
                merged["medications"].append(m.strip())

        for l in ext.get("lab_tests", []):
            if isinstance(l, str) and l.strip() and l.lower() not in seen_labs:
                seen_labs.add(l.lower())
                merged["lab_tests"].append(l.strip())

        for p in ext.get("procedures", []):
            if isinstance(p, str) and p.strip() and p.lower() not in seen_procedures:
                seen_procedures.add(p.lower())
                merged["procedures"].append(p.strip())

        for f in ext.get("findings", []):
            if isinstance(f, str) and f.strip() and f.lower() not in seen_findings:
                seen_findings.add(f.lower())
                merged["findings"].append(f.strip())

        for n in ext.get("doctor_notes", []):
            if isinstance(n, str) and n.strip() and n.lower() not in seen_notes:
                seen_notes.add(n.lower())
                merged["doctor_notes"].append(n.strip())

        for d in ext.get("dates", []):
            if isinstance(d, str) and d.strip() and d.lower() not in seen_dates:
                seen_dates.add(d.lower())
                merged["dates"].append(d.strip())

    return merged


def _extract_from_chunk(text_chunk: str, chunk_index: int = 0) -> Optional[Dict[str, Any]]:
    """Extract medical entities from a single text chunk."""
    prompt = f"""You are a medical entity extraction AI. Extract medical entities from the text below.

Return ONLY a valid JSON object with these EXACT keys:
- "patient_name" (string, or "Unknown" if not found)
- "diseases" (list of strings - medical conditions, diagnoses)
- "symptoms" (list of strings - patient complaints, signs, symptoms)
- "medications" (list of strings - drug names, dosages if mentioned)
- "lab_tests" (list of strings - lab test names and results)
- "procedures" (list of strings - medical procedures, surgeries, interventions)
- "findings" (list of strings - clinical findings, observations, examination results)
- "doctor_notes" (list of strings - doctor's notes, comments, recommendations, clinical impressions)
- "dates" (list of strings - dates mentioned in the text)

CRITICAL RULES:
- Return ONLY valid JSON. No markdown, no explanation, no extra text.
- Do NOT wrap in ```json or any code block.
- If a field has no data, use an empty list [].
- Extract ALL entities mentioned, even if they seem minor.
- Not all documents contain all fields - only extract what is present.

Example response format:
{{"patient_name": "John Doe", "diseases": ["Type 2 Diabetes", "Hypertension"], "symptoms": ["fatigue", "increased thirst"], "medications": ["Metformin 500mg"], "lab_tests": ["HbA1c: 7.2%", "Blood Pressure: 130/85"], "procedures": ["ECG"], "findings": ["elevated blood glucose"], "doctor_notes": ["Patient advised to increase medication dosage"], "dates": ["2024-01-15"]}}

Text chunk {chunk_index + 1}:
{text_chunk}"""

    try:
        response = llm.invoke(prompt)
        if not response or not response.content:
            return None

        content = _clean_json_response(response.content)
        if not content:
            return None

        entities = json.loads(content)
        if not isinstance(entities, dict):
            return None

        return {
            "patient_name": str(entities.get("patient_name", "Unknown")),
            "diseases": [str(d) for d in entities.get("diseases", []) if d],
            "symptoms": [str(s) for s in entities.get("symptoms", []) if s],
            "medications": [str(m) for m in entities.get("medications", []) if m],
            "lab_tests": [str(l) for l in entities.get("lab_tests", []) if l],
            "procedures": [str(p) for p in entities.get("procedures", []) if p],
            "findings": [str(f) for f in entities.get("findings", []) if f],
            "doctor_notes": [str(n) for n in entities.get("doctor_notes", []) if n],
            "dates": [str(d) for d in entities.get("dates", []) if d],
        }
    except (json.JSONDecodeError, Exception):
        return None


def _empty_extraction():
    return {
        "patient_name": "Unknown",
        "diseases": [],
        "symptoms": [],
        "medications": [],
        "lab_tests": [],
        "procedures": [],
        "findings": [],
        "doctor_notes": [],
        "dates": [],
    }


def extract_medical_entities(text: str) -> dict:
    """
    Extract structured medical entities from text using LLM.
    Processes multiple chunks in parallel for speed.

    Args:
        text: The medical text to extract from.

    Returns:
        Dict with keys: patient_name, diseases, symptoms, medications, lab_tests,
        procedures, findings, doctor_notes, dates.
    """
    if not text or not text.strip():
        return _empty_extraction()

    try:
        # Use RecursiveCharacterTextSplitter for chunking
        chunks = chunk_text(text, chunk_size=5000, chunk_overlap=200)

        if not chunks:
            return _empty_extraction()

        # Process all chunks in parallel using ThreadPoolExecutor
        extractions = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_map = {
                executor.submit(_extract_from_chunk, chunk, i): i
                for i, chunk in enumerate(chunks)
            }
            for future in as_completed(future_map):
                result = future.result()
                if result:
                    extractions.append(result)

        if not extractions:
            return _empty_extraction()

        merged = _merge_extractions(extractions)
        return merged

    except Exception:
        return _empty_extraction()