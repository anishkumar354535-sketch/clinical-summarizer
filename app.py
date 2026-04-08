"""
Clinical Note Summariser — Gradio UI
Run: python app.py
"""

import json
import gradio as gr
from inference import run_inference
from grader import grade_output

# ── Sample notes for the demo ─────────────────────────────────────────────────
SAMPLES = {
    "🟢 Easy — Strep Throat": (
        "Patient presents with sore throat for 2 days. Reports mild fever and difficulty "
        "swallowing. Denies cough. Temperature 100.8°F. Rapid strep test positive. No "
        "significant past medical history. Plan: Start penicillin for 10 days. Encourage "
        "fluids and rest."
    ),
    "🟡 Medium — Diabetic with Knee Pain": (
        "62-year-old female presents for diabetes follow-up. HbA1c today 8.4%, up from 7.8% "
        "three months ago. Currently on metformin 1000mg BD and glipizide 5mg daily. Also "
        "reports new right knee pain for 4 weeks, worse on climbing stairs. BMI 31. "
        "BP 142/88 mmHg. HR 76 bpm. Blood glucose 186 mg/dL. Plan: Increase metformin to "
        "2000mg BD. Add lisinopril 5mg for BP. Refer to orthopaedics. Repeat HbA1c 3 months."
    ),
    "🔴 Hard — Complex Multimorbidity": (
        "74-year-old male with PMH of COPD (GOLD II), CKD stage 3 (eGFR 42), atrial "
        "fibrillation on warfarin, and type 2 diabetes. Presents with 5-day worsening "
        "dyspnoea, increased sputum (yellow-green), and bilateral ankle oedema. INR today 3.8 "
        "(target 2-3). Creatinine 2.1 mg/dL (baseline 1.7). Temperature 37.9°C. SpO2 89% on "
        "2L O2. HR 108 bpm irregular. BP 158/96. CXR: hyperinflated lungs, no focal "
        "consolidation, mild cardiomegaly. BNP 480 pg/mL. Assessment: consider AECOPD vs "
        "decompensated heart failure vs pneumonia."
    ),
}


def process_note(note: str, sample_choice: str) -> tuple:
    """Main processing function called by Gradio."""
    if not note.strip() and sample_choice != "— custom —":
        note = SAMPLES.get(sample_choice, "")

    if not note.strip():
        return {}, "Please enter a clinical note or select a sample.", 0.0

    result = run_inference(note)

    soap = result.get("soap_summary", "")
    confidence = result.get("confidence_score", 0.0)

    # Quick self-grade against easy task for demo scoring
    try:
        from env import ClinicalEnv
        tasks = ClinicalEnv.load_tasks("tasks/easy.json")
        score_result = grade_output(result, tasks[0]["ground_truth"], note)
        demo_score = score_result["final_score"]
    except Exception:
        demo_score = confidence

    return result, soap, demo_score


def load_sample(choice: str) -> str:
    return SAMPLES.get(choice, "")


# ── Build UI ──────────────────────────────────────────────────────────────────
with gr.Blocks(title="🏥 Clinical Note Summariser", theme=gr.themes.Soft()) as demo:

    gr.Markdown(
        """
        # 🏥 Clinical Note Summariser — AI Agent
        **Transform unstructured clinical notes → structured SOAP summaries using a hallucination-safe AI agent.**

        > ⚠️ *For research and educational purposes only. Not a substitute for professional medical advice.*
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            sample_dd = gr.Dropdown(
                choices=["— custom —"] + list(SAMPLES.keys()),
                value="— custom —",
                label="📋 Load a sample note",
            )
            note_input = gr.Textbox(
                lines=10,
                placeholder="Paste a clinical note here...",
                label="Clinical Note",
            )
            sample_dd.change(fn=load_sample, inputs=sample_dd, outputs=note_input)

            run_btn = gr.Button("🔍 Analyse Note", variant="primary")

        with gr.Column(scale=3):
            score_output = gr.Number(label="🎯 Reward Score (0.0 – 1.0)", precision=3)
            soap_output  = gr.Textbox(lines=10, label="📝 SOAP Summary", interactive=False)
            json_output  = gr.JSON(label="📊 Structured Extraction")

    run_btn.click(
        fn=process_note,
        inputs=[note_input, sample_dd],
        outputs=[json_output, soap_output, score_output],
    )

    gr.Markdown(
        """
        ---
        ### How it works
        The AI agent follows an **OpenEnv step/reset/state loop**:
        1. `extract_chief_complaint` → `extract_vitals` → `extract_findings`
        2. `extract_diagnosis` → `extract_icd_code` → `extract_medications`
        3. `extract_treatment_plan` → `generate_summary`

        **Hallucination penalty:** inventing a symptom or diagnosis not in the note scores **−0.50**.
        The agent must balance completeness vs precision.
        """
    )


if __name__ == "__main__":
    demo.launch(share=False)
