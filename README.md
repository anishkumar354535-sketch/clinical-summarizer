# 🏥 Clinical Note Summariser — OpenEnv

An AI agent environment where a language model learns to safely extract structured clinical data from free-text medical notes.

## Overview

Clinicians spend 2+ hours per day on documentation. This environment trains agents to convert messy clinical notes into structured **SOAP summaries** (Subjective / Objective / Assessment / Plan) — with zero tolerance for hallucination.

## Key Features

- ✅ Full OpenEnv `step()` / `reset()` / `state()` API
- ✅ 3 difficulty levels: Easy → Medium → Hard
- ✅ Hallucination penalty: **−0.50** per fabricated finding
- ✅ Partial reward signals (ICD code, vitals, findings, completeness)
- ✅ AI agent powered by GPT-4o-mini (with rule-based fallback)
- ✅ Gradio demo UI

## Action Space

| Action | What it extracts |
|--------|-----------------|
| `extract_chief_complaint` | Main reason for visit |
| `extract_vitals` | Temp, BP, HR, RR, SpO2 |
| `extract_findings` | Exam findings, test results |
| `extract_diagnosis` | Primary diagnosis |
| `extract_icd_code` | ICD-10 code |
| `extract_medications` | Medications |
| `extract_treatment_plan` | Treatment steps |
| `generate_summary` | Final SOAP note |

## Reward Function

| Component | Weight |
|-----------|--------|
| Chief complaint | 0.15 |
| Diagnosis | 0.20 |
| ICD code | 0.15 |
| Vitals | 0.10 |
| Findings | 0.10 |
| Treatment plan | 0.10 |
| SOAP quality | 0.10 |
| Completeness | 0.10 |

**Critical penalties:**
- Hallucinated finding: **−0.50**
- Wrong diagnosis: **−0.30**
- Fabricated vital: **−0.40**

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/clinical-summarizer
cd clinical-summarizer

pip install -r requirements.txt

# Set your API key
export OPENAI_API_KEY="sk-..."
export API_BASE_URL="https://api.openai.com/v1"   # optional
export MODEL_NAME="gpt-4o-mini"                    # optional

# Run the UI
python app.py

# Run the full agent evaluation
python run.py
```

## Project Structure

```
clinical-summarizer/
├── inference.py      # Baseline inference script (submission entry point)
├── env.py            # OpenEnv environment (step/reset/state)
├── grader.py         # Reward function with hallucination penalty
├── agent.py          # Step-by-step AI agent
├── run.py            # Full evaluation runner
├── app.py            # Gradio demo UI
├── openenv.yaml      # Environment config
├── Dockerfile        # Container
├── requirements.txt
├── tasks/
│   ├── easy.json
│   ├── medium.json
│   └── hard.json
└── README.md
```

## Baseline Scores

| Difficulty | Baseline |
|-----------|----------|
| Easy | ~0.72 |
| Medium | ~0.50 |
| Hard | ~0.33 |

## Safety Note

> This system is for educational and research purposes only.  
> It is **not** a substitute for professional medical advice.

---
*Built for the OpenEnv Hackathon — Clinical Note Summariser track.*
