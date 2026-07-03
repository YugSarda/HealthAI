"""
HealthDoc AI — Clinical Intelligence Platform
Simplified UI: Upload Documents → Query Results
"""

import streamlit as st
import requests
import json
from datetime import datetime
from pathlib import Path
from PIL import Image

# ─── Page Config ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HealthDoc AI — Clinical Copilot",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── Constants ────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"

# ─── Styling ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #f8fafc; }
    .main .block-container { padding-top: 1rem; padding-bottom: 1rem; max-width: 1400px; }
    
    .card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        border: 1px solid #e2e8f0;
    }
    .card-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #1e293b;
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .result-box {
        background: #f0f9ff;
        border: 1px solid #bae6fd;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    .entity-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 16px;
        font-size: 0.8rem;
        font-weight: 500;
        margin: 2px 4px 2px 0;
    }
    .badge-disease { background: #fee2e2; color: #991b1b; }
    .badge-symptom { background: #fef3c7; color: #92400e; }
    .badge-medication { background: #dbeafe; color: #1e40af; }
    .badge-lab { background: #d1fae5; color: #065f46; }
    .badge-procedure { background: #e0e7ff; color: #3730a3; }
    .badge-finding { background: #fce7f3; color: #9d174d; }
    .badge-note { background: #f3f4f6; color: #374151; }
    
    .confidence-meter {
        height: 8px;
        border-radius: 4px;
        background: #e5e7eb;
        margin: 8px 0;
    }
    .confidence-fill {
        height: 100%;
        border-radius: 4px;
        transition: width 0.3s ease;
    }
    .confidence-high { background: #22c55e; }
    .confidence-medium { background: #eab308; }
    .confidence-low { background: #ef4444; }
    
    .chat-user {
        background: #dbeafe;
        border-radius: 18px 18px 4px 18px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        max-width: 85%;
        margin-left: auto;
    }
    .chat-assistant {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 18px 18px 18px 4px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        max-width: 85%;
    }
    
    .stage-item {
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 6px 0;
        font-size: 0.9rem;
    }
    .stage-success { color: #166534; }
    .stage-failed { color: #991b1b; }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ─── Session State ─────────────────────────────────────────────────────────
if "upload_result" not in st.session_state:
    st.session_state.upload_result = None
if "current_patient" not in st.session_state:
    st.session_state.current_patient = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ─── Header ────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align: center; padding: 1rem 0 2rem 0;">
    <span style="font-size: 3rem;">🏥</span>
    <h1 style="margin: 0; color: #1e293b;">HealthDoc AI</h1>
    <p style="color: #64748b; font-size: 1rem; margin-top: 0.5rem;">
        AI Clinical Copilot — Upload medical documents and ask questions
    </p>
</div>
""", unsafe_allow_html=True)

# ─── Main Layout: Two Columns ──────────────────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")

# ═══════════════════════════════════════════════════════════════════════════
# LEFT COLUMN: UPLOAD DOCUMENTS
# ═══════════════════════════════════════════════════════════════════════════
with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-header">📄 Upload Medical Document</div>', unsafe_allow_html=True)
    
    upload_patient = st.text_input(
        "Patient Name",
        value=st.session_state.current_patient,
        key="upload_patient",
        placeholder="Enter patient name (e.g., John Doe)"
    )
    
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["pdf", "png", "jpg", "jpeg", "tiff", "bmp"],
        key="doc_upload",
        label_visibility="collapsed"
    )
    
    if uploaded_file:
        ext = uploaded_file.name.lower().rsplit(".", 1)[-1] if "." in uploaded_file.name else ""
        is_image = ext in {"png", "jpg", "jpeg", "tiff", "bmp"}
        
        st.markdown(f"**📎 {uploaded_file.name}** ({len(uploaded_file.getvalue()) / 1024:.1f} KB)")
        
        if is_image:
            try:
                img = Image.open(uploaded_file)
                st.image(img, caption=uploaded_file.name, use_container_width=True)
            except:
                pass
        
        if st.button("🔍 Process Document", type="primary", use_container_width=True):
            if not upload_patient.strip():
                st.warning("Please enter a patient name before processing.")
            else:
                with st.spinner("Processing document through pipeline..."):
                    try:
                        uploaded_file.seek(0)
                        files = {"file": uploaded_file}
                        data = {"patient_name": upload_patient.strip()}
                        
                        response = requests.post(f"{API_BASE}/upload", files=files, data=data, timeout=600)
                        
                        if response.status_code == 200:
                            result = response.json()
                            st.session_state.upload_result = result
                            st.session_state.current_patient = upload_patient.strip()
                            st.success("✅ Document processed successfully!")
                            st.rerun()
                        else:
                            st.error(f"Processing failed: {response.text}")
                    except requests.exceptions.ConnectionError:
                        st.error("Cannot connect to backend. Ensure the API server is running on port 8000.")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # ─── Processing Results ────────────────────────────────────────────────
    if st.session_state.upload_result:
        result = st.session_state.upload_result
        
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-header">✅ Processing Results</div>', unsafe_allow_html=True)
        
        # Status and patient
        status = result.get("status", "Unknown")
        patient = result.get("patient", "Unknown")
        source_type = result.get("source_type", "pdf")
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"**Patient:** {patient}")
            st.markdown(f"**Type:** {'🖼️ Image' if source_type == 'image' else '📄 PDF'}")
        with col_b:
            status_icon = "✅" if status == "completed" else "⚠️"
            st.markdown(f"**Status:** {status_icon} {status.title()}")
        
        # Pipeline stages
        st.markdown("**Pipeline Stages:**")
        stages = result.get("stages", {})
        for stage_name, stage_data in stages.items():
            s = stage_data.get("status", "unknown")
            icon = "✅" if s == "success" else "⚠️" if s == "failed" else "⏳"
            st.markdown(f'<div class="stage-item {("stage-success" if s == "success" else "stage-failed")}">{icon} {stage_name.replace("_", " ").title()}</div>', unsafe_allow_html=True)
        
        # Extracted entities
        entities = result.get("entities", {})
        if entities:
            st.divider()
            st.markdown("**Extracted Entities:**")
            
            # Diseases
            diseases = entities.get("diseases", [])
            if diseases:
                st.markdown("**🦠 Diseases:**")
                for d in diseases:
                    st.markdown(f'<span class="entity-badge badge-disease">{d}</span>', unsafe_allow_html=True)
            
            # Symptoms
            symptoms = entities.get("symptoms", [])
            if symptoms:
                st.markdown("**🤒 Symptoms:**")
                for s in symptoms:
                    st.markdown(f'<span class="entity-badge badge-symptom">{s}</span>', unsafe_allow_html=True)
            
            # Medications
            medications = entities.get("medications", [])
            if medications:
                st.markdown("**💊 Medications:**")
                for m in medications:
                    st.markdown(f'<span class="entity-badge badge-medication">{m}</span>', unsafe_allow_html=True)
            
            # Lab Tests
            labs = entities.get("lab_tests", [])
            if labs:
                st.markdown("**🔬 Lab Tests:**")
                for l in labs:
                    st.markdown(f'<span class="entity-badge badge-lab">{l}</span>', unsafe_allow_html=True)
            
            # Procedures
            procedures = entities.get("procedures", [])
            if procedures:
                st.markdown("**🏥 Procedures:**")
                for p in procedures:
                    st.markdown(f'<span class="entity-badge badge-procedure">{p}</span>', unsafe_allow_html=True)
            
            # Findings
            findings = entities.get("findings", [])
            if findings:
                st.markdown("**📋 Findings:**")
                for f in findings:
                    st.markdown(f'<span class="entity-badge badge-finding">{f}</span>', unsafe_allow_html=True)
            
            # Doctor Notes
            notes = entities.get("doctor_notes", [])
            if notes:
                st.markdown("**📝 Doctor Notes:**")
                for n in notes:
                    st.markdown(f'<span class="entity-badge badge-note">{n}</span>', unsafe_allow_html=True)
        
        # Image analysis results
        analysis = result.get("analysis")
        if analysis:
            st.divider()
            st.markdown("**🔬 Image Analysis:**")
            st.markdown(f"**Image Type:** {analysis.get('image_type', 'Unknown').upper()}")
            st.markdown(f"**Confidence:** {analysis.get('confidence', 'Unknown')}")
            
            if analysis.get("impression"):
                st.info(f"**Impression:** {analysis['impression']}")
            
            if analysis.get("critical_findings"):
                st.error(f"**Critical Findings:** {', '.join(analysis['critical_findings'])}")
        
        st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# RIGHT COLUMN: QUERY / CHAT
# ═══════════════════════════════════════════════════════════════════════════
with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-header">💬 Ask Questions</div>', unsafe_allow_html=True)
    
    query_patient = st.text_input(
        "Patient Name",
        value=st.session_state.current_patient,
        key="query_patient",
        placeholder="Enter patient name for context"
    )
    
    # Chat history display
    chat_container = st.container(height=350, border=False)
    with chat_container:
        if st.session_state.chat_history:
            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    st.markdown(f"""<div class="chat-user">
                        <div>👤 {msg['content']}</div>
                    </div>""", unsafe_allow_html=True)
                else:
                    # Assistant message with confidence
                    confidence = msg.get("confidence", 0)
                    conf_class = "confidence-high" if confidence >= 0.7 else "confidence-medium" if confidence >= 0.4 else "confidence-low"
                    conf_pct = int(confidence * 100)
                    
                    st.markdown(f"""<div class="chat-assistant">
                        <div>🤖 {msg['content']}</div>
                        <div class="confidence-meter">
                            <div class="confidence-fill {conf_class}" style="width: {conf_pct}%"></div>
                        </div>
                        <div style="font-size: 0.75rem; color: #64748b;">
                            Confidence: {conf_pct}% | Sources: {', '.join(msg.get('sources', []))}
                        </div>
                    </div>""", unsafe_allow_html=True)
                    
                    # Show evidence if available
                    if msg.get("evidence"):
                        with st.expander("📚 View Supporting Evidence"):
                            for ev in msg["evidence"][:5]:
                                st.markdown(f"**{ev.get('source', 'Unknown')}:** {ev.get('content', '')[:200]}")
        else:
            st.markdown("""
            <div style="text-align:center;padding:2rem;color:#94a3b8;">
                <span style="font-size:2.5rem;">💬</span>
                <p style="margin-top:1rem;">Upload a document first, then ask questions!</p>
                <p style="font-size:0.85rem;">Examples:<br>
                <em>"What medications is the patient taking?"</em><br>
                <em>"Summarize the lab results"</em><br>
                <em>"What diseases does the patient have?"</em></p>
            </div>
            """, unsafe_allow_html=True)
    
    # Query input
    col_a, col_b = st.columns([5, 1])
    with col_a:
        query_input = st.text_input(
            "Type your question...",
            key="query_input",
            placeholder="Ask a clinical question...",
            label_visibility="collapsed"
        )
    with col_b:
        send_btn = st.button("Send ➤", type="primary", use_container_width=True)
    
    if send_btn and query_input.strip():
        if not query_patient.strip():
            st.warning("Please enter a patient name.")
        else:
            # Add user message
            st.session_state.chat_history.append({
                "role": "user",
                "content": query_input.strip()
            })
            
            with st.spinner("Analyzing with Hybrid Graph RAG..."):
                try:
                    response = requests.post(
                        f"{API_BASE}/query",
                        json={"question": query_input.strip(), "patient": query_patient},
                        timeout=300
                    )
                    
                    if response.status_code == 200:
                        data = response.json()
                        answer = data.get("answer", "No response")
                        confidence = data.get("confidence_score", 0)
                        sources = data.get("sources", [])
                        evidence = data.get("supporting_evidence", [])
                        
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer,
                            "confidence": confidence,
                            "sources": sources,
                            "evidence": evidence
                        })
                        st.session_state.current_patient = query_patient
                    else:
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": f"⚠️ Error: Server returned status {response.status_code}",
                            "confidence": 0,
                            "sources": []
                        })
                except requests.exceptions.ConnectionError:
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": "⚠️ Cannot connect to backend. Ensure the API server is running.",
                        "confidence": 0,
                        "sources": []
                    })
                except Exception as e:
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": f"⚠️ Error: {str(e)}",
                        "confidence": 0,
                        "sources": []
                    })
            
            st.rerun()
    
    # Clear chat button
    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)
    