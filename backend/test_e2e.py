"""
End-to-End Test for HealthDoc AI Pipeline.

Tests the complete flow:
1. OCR extraction
2. Entity extraction
3. Graph update
4. ChromaDB embeddings
5. Patient memory
6. Hybrid RAG query
7. Verification
8. Explainability
"""

import os
import sys
import json
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from app.agents.ocr_agent import extract_text_from_pdf
from app.agents.extraction_agent import extract_medical_entities
from app.agents.graph_agent import update_graph
from app.agents.verification_agent import verify_answer
from app.core.chroma_db import store_embeddings, search_vector
from app.services.patient_memory import store_patient_history, get_patient_summary
from app.rag.hybrid_rag import answer_query
from app.utils.logger import setup_logger

logger = setup_logger("test_e2e")


def test_ocr():
    """Test OCR extraction on sample PDFs."""
    print("\n" + "=" * 60)
    print("TEST 1: OCR EXTRACTION")
    print("=" * 60)

    pdf_dir = Path(__file__).parent
    pdf_files = list(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        print("⚠️  No PDF files found in backend directory")
        print("   Place a PDF in the backend/ folder to test OCR")
        return None

    for pdf_path in pdf_files:
        print(f"\n📄 Testing OCR on: {pdf_path.name}")
        text = extract_text_from_pdf(str(pdf_path))

        if text:
            print(f"✅ OCR Success: {len(text)} characters extracted")
            print(f"   Preview: {text[:200]}...")
            return text
        else:
            print(f"❌ OCR Failed for {pdf_path.name}")

    return None


def test_extraction(text):
    """Test entity extraction."""
    print("\n" + "=" * 60)
    print("TEST 2: ENTITY EXTRACTION")
    print("=" * 60)

    if not text:
        print("⚠️  No text to extract from")
        return None

    entities = extract_medical_entities(text)

    print(f"Patient: {entities.get('patient_name', 'Unknown')}")
    print(f"Diseases ({len(entities.get('diseases', []))}): {entities.get('diseases', [])}")
    print(f"Medications ({len(entities.get('medications', []))}): {entities.get('medications', [])}")
    print(f"Lab Tests ({len(entities.get('lab_tests', []))}): {entities.get('lab_tests', [])}")
    print(f"Dates ({len(entities.get('dates', []))}): {entities.get('dates', [])}")

    return entities


def test_graph(entities):
    """Test graph update."""
    print("\n" + "=" * 60)
    print("TEST 3: NEO4J GRAPH UPDATE")
    print("=" * 60)

    if not entities:
        print("⚠️  No entities to update graph with")
        return

    try:
        update_graph(entities)
        print("✅ Graph update completed")
    except Exception as e:
        print(f"❌ Graph update failed: {e}")


def test_embeddings(text, entities):
    """Test ChromaDB embeddings."""
    print("\n" + "=" * 60)
    print("TEST 4: CHROMADB EMBEDDINGS")
    print("=" * 60)

    if not text:
        print("⚠️  No text to embed")
        return

    try:
        patient = entities.get("patient_name", "Unknown") if entities else "Unknown"
        store_embeddings(
            texts=[text],
            metadatas=[{
                "patient": patient,
                "source": "test_e2e",
                "diseases": json.dumps(entities.get("diseases", [])) if entities else "[]",
                "medications": json.dumps(entities.get("medications", [])) if entities else "[]",
            }],
            ids=["test_doc_001"]
        )
        print("✅ Embeddings stored successfully")

        # Test search
        results = search_vector("What medications?", n_results=3)
        if results and results.get("documents") and results["documents"][0]:
            print(f"✅ Vector search returned {len(results['documents'][0])} results")
        else:
            print("⚠️  Vector search returned no results")

    except Exception as e:
        print(f"❌ Embeddings test failed: {e}")


def test_memory(entities):
    """Test patient memory."""
    print("\n" + "=" * 60)
    print("TEST 5: PATIENT MEMORY")
    print("=" * 60)

    if not entities:
        print("⚠️  No entities to store in memory")
        return

    try:
        patient = entities.get("patient_name", "Unknown")
        store_patient_history(patient, {
            "entities": entities,
            "summary": "Test document for e2e testing",
            "source_path": "test_e2e.py",
            "visit_date": "2024-01-01"
        })
        print(f"✅ Patient memory stored for '{patient}'")

        summary = get_patient_summary(patient)
        print(f"   Summary: {summary.get('total_visits', 0)} visits, "
              f"{len(summary.get('unique_diseases', []))} diseases, "
              f"{len(summary.get('unique_medications', []))} medications")

    except Exception as e:
        print(f"❌ Memory test failed: {e}")


def test_hybrid_rag(entities):
    """Test Hybrid Graph RAG query."""
    print("\n" + "=" * 60)
    print("TEST 6: HYBRID GRAPH RAG")
    print("=" * 60)

    if not entities:
        print("⚠️  No entities for RAG query")
        return

    try:
        patient = entities.get("patient_name", "Unknown")
        result = answer_query("What medications is the patient taking?", patient)

        print(f"Answer: {result.get('answer', 'No answer')[:200]}...")
        print(f"Sources: {result.get('sources', [])}")
        print(f"✅ Hybrid RAG query completed")

    except Exception as e:
        print(f"❌ Hybrid RAG test failed: {e}")


def test_verification():
    """Test answer verification."""
    print("\n" + "=" * 60)
    print("TEST 7: ANSWER VERIFICATION")
    print("=" * 60)

    try:
        result = verify_answer(
            "The patient has diabetes and takes metformin.",
            "What medications is the patient taking?",
            "Patient has Type 2 Diabetes. Prescribed Metformin 500mg twice daily."
        )
        print(f"Verified: {result.get('verified', False)}")
        print(f"Score: {result.get('score', 0.0):.2f}")
        print(f"Hallucination Risk: {result.get('hallucination_risk', 'unknown')}")
        print("✅ Verification test completed")

    except Exception as e:
        print(f"❌ Verification test failed: {e}")


def run_all_tests():
    """Run all E2E tests."""
    print("\n" + "=" * 60)
    print("HEALTHDOC AI - END-TO-END TEST SUITE")
    print("=" * 60)

    # Test 1: OCR
    text = test_ocr()

    # Test 2: Entity Extraction
    entities = test_extraction(text)

    # Test 3: Graph Update
    test_graph(entities)

    # Test 4: Embeddings
    test_embeddings(text, entities)

    # Test 5: Patient Memory
    test_memory(entities)

    # Test 6: Hybrid RAG
    test_hybrid_rag(entities)

    # Test 7: Verification
    test_verification()

    print("\n" + "=" * 60)
    print("E2E TEST SUITE COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
