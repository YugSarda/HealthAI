"""
Upload Route - Handles medical PDF/image upload and processing.
"""

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks

from app.services.document_service import delete_patient_document
from app.agents.image_analysis_agent import analyze_medical_image
from app.agents.extraction_agent import extract_medical_entities
from app.agents.graph_agent import update_graph
from app.agents.validation_agent import validate_entities
from app.agents.verification_agent import verify_answer
from app.core.chroma_db import store_embeddings
from app.services.patient_memory import store_patient_history

router = APIRouter()

# In-memory task status store (for async upload)
_task_store: dict = {}


def _build_findings_text(analysis: dict, patient_name: str) -> str:
    """Build a structured text representation of image analysis findings."""
    parts = [f"Patient: {patient_name}"]
    parts.append(f"Image Type: {analysis.get('image_type', 'Unknown').upper()}")
    findings = analysis.get("findings", [])
    if findings:
        parts.append("Findings:")
        for f in findings:
            parts.append(f"  - {f}")
    impression = analysis.get("impression", "")
    if impression:
        parts.append(f"Impression: {impression}")
    recommendations = analysis.get("recommendations", [])
    if recommendations:
        parts.append("Recommendations:")
        for r in recommendations:
            parts.append(f"  - {r}")
    critical = analysis.get("critical_findings", [])
    if critical:
        parts.append("Critical Findings:")
        for c in critical:
            parts.append(f"  - {c}")
    confidence = analysis.get("confidence", "unknown")
    parts.append(f"Confidence: {confidence}")
    return "\n".join(parts)


def _empty_entities(patient_name: str = "Unknown") -> dict:
    return {
        "patient_name": patient_name,
        "diseases": [],
        "symptoms": [],
        "medications": [],
        "lab_tests": [],
        "procedures": [],
        "findings": [],
        "doctor_notes": [],
        "dates": [],
    }


async def _process_image(file_bytes: bytes, filename: str, patient: str, task_id: str):
    """Run the image processing pipeline in background."""
    ext = filename.lower().rsplit(".", 1)[-1]
    temp_dir = Path("temp_images")
    temp_dir.mkdir(exist_ok=True)
    temp_path = temp_dir / f"upload_{uuid.uuid4().hex}.{ext}"

    with open(str(temp_path), "wb") as f:
        f.write(file_bytes)

    result = {
        "status": "processing",
        "patient": patient,
        "source_type": "image",
        "stages": {},
        "errors": []
    }

    try:
        # STAGE 1: Vision Analysis
        analysis = analyze_medical_image(str(temp_path), filename=filename, patient_name=patient)
        if "error" in analysis and not analysis.get("findings"):
            result["status"] = "failed"
            result["errors"].append(analysis["error"])
            _task_store[task_id] = result
            return

        result["stages"]["vision_analysis"] = {
            "status": "success",
            "image_type": analysis.get("image_type", "unknown"),
            "findings_count": len(analysis.get("findings", [])),
            "confidence": analysis.get("confidence", "unknown")
        }

        findings_text = _build_findings_text(analysis, patient)

        # STAGE 2: Entity Extraction
        try:
            entities = extract_medical_entities(findings_text)
            image_findings = analysis.get("findings", [])
            if image_findings:
                existing_findings = entities.get("findings", [])
                for f in image_findings:
                    if f and f not in existing_findings:
                        existing_findings.append(f)
                entities["findings"] = existing_findings
            impression = analysis.get("impression", "")
            if impression:
                notes = entities.get("doctor_notes", [])
                if impression not in notes:
                    notes.append(impression)
                entities["doctor_notes"] = notes
            recommendations = analysis.get("recommendations", [])
            if recommendations:
                notes = entities.get("doctor_notes", [])
                for r in recommendations:
                    if r and r not in notes:
                        notes.append(r)
                entities["doctor_notes"] = notes
            result["stages"]["extraction"] = {"status": "success", "entities": entities}
        except Exception as e:
            result["stages"]["extraction"] = {"status": "failed", "error": str(e)}
            result["errors"].append(f"Extraction failed: {str(e)}")
            entities = _empty_entities(patient)

        patient = patient or entities.get("patient_name", patient)
        entities["patient_name"] = patient

        # STAGE 3: Validation
        try:
            is_valid = validate_entities(entities)
            result["stages"]["validation"] = {"status": "success", "valid": is_valid}
        except Exception as e:
            result["stages"]["validation"] = {"status": "failed", "error": str(e)}

        # STAGE 4: Graph Update
        try:
            update_graph(entities)
            result["stages"]["graph"] = {"status": "success"}
        except Exception as e:
            result["stages"]["graph"] = {"status": "failed", "error": str(e)}

        # STAGE 5: Vector Storage
        try:
            base_id = f"img_{uuid.uuid4().hex[:12]}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
            store_embeddings(
                texts=[findings_text],
                metadatas=[{
                    "patient": patient, "source": filename,
                    "source_type": "image",
                    "image_type": analysis.get("image_type", "unknown"),
                    "chunk_type": "radiology_findings",
                    "processed_at": datetime.now().isoformat(),
                    "diseases": json.dumps(entities.get("diseases", [])),
                    "medications": json.dumps(entities.get("medications", [])),
                    "findings": json.dumps(entities.get("findings", [])),
                }],
                ids=[f"{base_id}_findings"]
            )
            image_findings = entities.get("findings", [])
            if image_findings:
                for i, finding in enumerate(image_findings):
                    if finding and isinstance(finding, str) and finding.strip():
                        store_embeddings(
                            texts=[finding],
                            metadatas=[{
                                "patient": patient, "source": filename,
                                "source_type": "image", "chunk_type": "finding",
                                "processed_at": datetime.now().isoformat(),
                            }],
                            ids=[f"{base_id}_finding_{i}"]
                        )
            impression = analysis.get("impression", "")
            if impression:
                store_embeddings(
                    texts=[impression],
                    metadatas=[{
                        "patient": patient, "source": filename,
                        "source_type": "image", "chunk_type": "summary",
                        "processed_at": datetime.now().isoformat(),
                    }],
                    ids=[f"{base_id}_summary"]
                )
            result["stages"]["embeddings"] = {"status": "success", "findings_stored": len(image_findings)}
        except Exception as e:
            result["stages"]["embeddings"] = {"status": "failed", "error": str(e)}

        # STAGE 6: Patient Memory Update
        try:
            store_patient_history(patient, {
                "entities": entities,
                "summary": findings_text[:500],
                "source_path": filename,
                "source_type": "image",
                "image_analysis": {
                    "image_type": analysis.get("image_type"),
                    "findings": analysis.get("findings", []),
                    "impression": analysis.get("impression", ""),
                    "recommendations": analysis.get("recommendations", []),
                    "confidence": analysis.get("confidence", "unknown"),
                    "critical_findings": analysis.get("critical_findings", []),
                },
                "visit_date": datetime.now().strftime("%Y-%m-%d")
            })
            result["stages"]["memory"] = {"status": "success", "patient": patient}
        except Exception as e:
            result["stages"]["memory"] = {"status": "failed", "error": str(e)}

        # STAGE 7: Verification
        try:
            verification_context = f"""
            Image: {filename}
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
                answer=f"Image analysis completed for patient {patient}",
                question="Was the image processing pipeline completed successfully?",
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
        result["analysis"] = analysis
        result["entities"] = entities
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except Exception:
            pass

    _task_store[task_id] = result


async def _process_pdf(file_bytes: bytes, filename: str, patient_name: Optional[str], task_id: str):
    """Run the PDF processing pipeline in background."""
    from app.services.document_service import upload_and_process
    result = upload_and_process(file_bytes, filename, patient_name)
    _task_store[task_id] = result


@router.post("/upload")
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    patient_name: Optional[str] = Form(None)
):
    """
    Upload a medical PDF or image for processing.
    Returns immediately with a task_id. Processing happens in the background.

    Args:
        file: The uploaded file (PDF or image).
        patient_name: Optional patient name override.

    Returns:
        Dict with task_id and status URL.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    ext = file.filename.lower().rsplit(".", 1)[-1] if "." in file.filename else ""

    task_id = str(uuid.uuid4())
    patient = patient_name or "Unknown"

    # Store initial status
    _task_store[task_id] = {
        "status": "queued",
        "patient": patient,
        "filename": file.filename,
        "source_type": "image" if ext in {"png", "jpg", "jpeg", "tiff", "bmp"} else "pdf",
    }

    if ext == "pdf":
        background_tasks.add_task(_process_pdf, file_bytes, file.filename, patient_name, task_id)
    elif ext in {"png", "jpg", "jpeg", "tiff", "bmp"}:
        background_tasks.add_task(_process_image, file_bytes, file.filename, patient, task_id)
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: .{ext}. Supported: PDF, PNG, JPG, JPEG, TIFF, BMP"
        )

    return {
        "task_id": task_id,
        "status": "queued",
        "status_url": f"/upload/status/{task_id}",
        "message": "Document queued for processing. Check status endpoint for results."
    }


@router.get("/upload/status/{task_id}")
async def get_upload_status(task_id: str):
    """
    Get the status of an upload task.

    Args:
        task_id: The task ID returned from /upload.

    Returns:
        The current status and result if completed.
    """
    if task_id not in _task_store:
        raise HTTPException(status_code=404, detail="Task not found")
    return _task_store[task_id]


@router.delete("/upload/{patient}")
async def delete_documents(patient: str):
    """
    Delete all uploaded documents for a patient.

    Args:
        patient: Patient name.

    Returns:
        Deletion status.
    """
    if not patient or not patient.strip():
        raise HTTPException(status_code=400, detail="Patient name is required")
    return delete_patient_document(patient)