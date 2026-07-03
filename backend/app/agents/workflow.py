"""
Document Processing Workflow.

Complete pipeline (Branch A - Text Documents):
1. OCR extracts text from PDF
2. Medical NLP extracts entities (diseases, symptoms, medications, labs, procedures, findings, notes)
3. Validation Agent validates extracted entities
4. Neo4j knowledge graph updated
5. Document chunked and embeddings stored in ChromaDB
6. Patient memory updated (longitudinal)
7. Verification Agent validates pipeline results
"""

import os
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List

from app.agents.ocr_agent import extract_text_from_pdf
from app.agents.extraction_agent import extract_medical_entities
from app.agents.graph_agent import update_graph
from app.agents.verification_agent import verify_answer
from app.agents.validation_agent import validate_entities
from app.core.chroma_db import store_embeddings
from app.core.chunker import chunk_text
from app.services.patient_memory import store_patient_history


def process_document(pdf_path: str, patient_name: Optional[str] = None, skip_verification: bool = False) -> Dict[str, Any]:
    """
    Process a medical PDF through the complete pipeline.

    Pipeline:
    1. OCR Extraction
    2. Entity Extraction (Medical NLP) - PARALLEL processing for speed
    3. Validation Agent
    4. Graph Update Agent (Neo4j)
    5. Vector Storage Agent (ChromaDB with chunking)
    6. Patient Memory Update
    7. Verification Agent (optional - can be skipped for speed)

    Args:
        pdf_path: Path to the PDF file.
        patient_name: Optional patient name override.
        skip_verification: If True, skip the Verification Agent stage for faster processing.

    Returns:
        Dict with processing results at each stage.
    """
    if not os.path.exists(pdf_path):
        return {"error": f"PDF file not found: {pdf_path}"}

    result = {
        "pdf_path": pdf_path,
        "status": "processing",
        "stages": {},
        "errors": []
    }

    # STAGE 1: OCR EXTRACTION
    try:
        extracted_text = extract_text_from_pdf(pdf_path)
        result["stages"]["ocr"] = {
            "status": "success" if extracted_text else "empty",
            "text_length": len(extracted_text),
            "text_preview": extracted_text[:300] if extracted_text else ""
        }
    except Exception as e:
        result["stages"]["ocr"] = {"status": "failed", "error": str(e)}
        result["errors"].append(f"OCR failed: {str(e)}")
        extracted_text = ""

    if not extracted_text:
        result["status"] = "failed"
        return result

    # STAGE 2: ENTITY EXTRACTION (parallel processing)
    try:
        entities = extract_medical_entities(extracted_text)
        result["stages"]["extraction"] = {
            "status": "success",
            "entities": entities
        }
    except Exception as e:
        result["stages"]["extraction"] = {"status": "failed", "error": str(e)}
        result["errors"].append(f"Extraction failed: {str(e)}")
        entities = {
            "patient_name": "Unknown",
            "diseases": [],
            "symptoms": [],
            "medications": [],
            "lab_tests": [],
            "procedures": [],
            "findings": [],
            "doctor_notes": [],
            "dates": []
        }

    patient = patient_name or entities.get("patient_name", "Unknown")

    # STAGE 3: VALIDATION AGENT
    try:
        is_valid = validate_entities(entities)
        result["stages"]["validation"] = {"status": "success", "valid": is_valid}
    except Exception as e:
        result["stages"]["validation"] = {"status": "failed", "error": str(e)}

    # STAGE 4: NEO4J GRAPH UPDATE
    try:
        update_graph(entities)
        result["stages"]["graph"] = {"status": "success"}
    except Exception as e:
        result["stages"]["graph"] = {"status": "failed", "error": str(e)}

    # STAGE 5: CHROMADB EMBEDDINGS (with semantic chunking)
    try:
        # Use RecursiveCharacterTextSplitter for chunking
        chunks = chunk_text(extracted_text, chunk_size=1000, chunk_overlap=200)

        if not chunks:
            chunks = [extracted_text]

        base_metadata = {
            "patient": patient,
            "source": pdf_path,
            "source_type": "pdf",
            "processed_at": datetime.now().isoformat(),
            "diseases": json.dumps(entities.get("diseases", [])),
            "medications": json.dumps(entities.get("medications", [])),
            "symptoms": json.dumps(entities.get("symptoms", [])),
            "findings": json.dumps(entities.get("findings", [])),
        }

        chunk_ids = []
        chunk_metadatas = []
        for i, chunk in enumerate(chunks):
            chunk_id = f"doc_{Path(pdf_path).stem}_{datetime.now().strftime('%Y%m%d%H%M%S')}_chunk{i}"
            chunk_ids.append(chunk_id)
            meta = base_metadata.copy()
            meta["chunk_index"] = i
            meta["chunk_type"] = "document_chunk"
            chunk_metadatas.append(meta)

        store_embeddings(texts=chunks, metadatas=chunk_metadatas, ids=chunk_ids)

        # Store findings separately if available
        findings = entities.get("findings", [])
        if findings:
            findings_text = "\n".join([f"- {f}" for f in findings])
            store_embeddings(
                texts=[findings_text],
                metadatas=[{
                    "patient": patient, "source": pdf_path,
                    "source_type": "pdf", "chunk_type": "findings",
                    "processed_at": datetime.now().isoformat(),
                }],
                ids=[f"findings_{Path(pdf_path).stem}_{datetime.now().strftime('%Y%m%d%H%M%S')}"]
            )

        doctor_notes = entities.get("doctor_notes", [])
        if doctor_notes:
            notes_text = "\n".join([f"- {n}" for n in doctor_notes])
            store_embeddings(
                texts=[notes_text],
                metadatas=[{
                    "patient": patient, "source": pdf_path,
                    "source_type": "pdf", "chunk_type": "doctor_notes",
                    "processed_at": datetime.now().isoformat(),
                }],
                ids=[f"notes_{Path(pdf_path).stem}_{datetime.now().strftime('%Y%m%d%H%M%S')}"]
            )

        summary_text = extracted_text[:500]
        store_embeddings(
            texts=[summary_text],
            metadatas=[{
                "patient": patient, "source": pdf_path,
                "source_type": "pdf", "chunk_type": "summary",
                "processed_at": datetime.now().isoformat(),
            }],
            ids=[f"summary_{Path(pdf_path).stem}_{datetime.now().strftime('%Y%m%d%H%M%S')}"]
        )

        result["stages"]["embeddings"] = {
            "status": "success",
            "chunks_stored": len(chunks),
            "findings_stored": len(findings) > 0,
            "notes_stored": len(doctor_notes) > 0
        }
    except Exception as e:
        result["stages"]["embeddings"] = {"status": "failed", "error": str(e)}

    # STAGE 6: PATIENT MEMORY UPDATE
    try:
        store_patient_history(patient, {
            "entities": entities,
            "summary": extracted_text[:500],
            "source_path": pdf_path,
            "source_type": "pdf",
            "visit_date": datetime.now().strftime("%Y-%m-%d")
        })
        result["stages"]["memory"] = {"status": "success", "patient": patient}
    except Exception as e:
        result["stages"]["memory"] = {"status": "failed", "error": str(e)}

    # STAGE 7: VERIFICATION AGENT (OPTIONAL)
    if skip_verification:
        result["stages"]["verification"] = {
            "status": "skipped",
            "verified": True,
            "score": 1.0,
            "issues": []
        }
    else:
        try:
            verification_context = f"""
            Document: {pdf_path}
            Patient: {patient}
            Extracted Entities:
            - Diseases: {entities.get('diseases', [])}
            - Symptoms: {entities.get('symptoms', [])}
            - Medications: {entities.get('medications', [])}
            - Lab Tests: {entities.get('lab_tests', [])}
            - Procedures: {entities.get('procedures', [])}
            - Findings: {entities.get('findings', [])}
            - Doctor Notes: {entities.get('doctor_notes', [])}
            """

            verification_result = verify_answer(
                answer=f"Document processed successfully for patient {patient}",
                question="Was the document processing pipeline completed successfully?",
                context=verification_context
            )

            result["stages"]["verification"] = {
                "status": "success",
                "verified": verification_result.get("verified", False),
                "score": verification_result.get("score", 0.0),
                "issues": verification_result.get("issues", [])
            }
        except Exception as e:
            result["stages"]["verification"] = {"status": "failed", "error": str(e)}

    result["status"] = "completed"
    result["patient"] = patient
    result["entities"] = entities

    return result