"""
Clinical Note Summariser — AI Agent
Runs the OpenEnv episode step-by-step using the LLM for each extraction action.
"""

import os
import json
import re
from openai import OpenAI
from env import ClinicalEnv, ACTIONS

API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",   "gpt-4o-mini")
HF_TOKEN     = os.getenv("HF_TOKEN")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=API_BASE_URL)

# Action → extraction prompt
ACTION_PROMPTS = {
    "extract_chief_complaint": (
        "From the clinical note below, extract ONLY the chief complaint (main reason for visit). "
        "Return a plain string, or null if not present.\n\nNote:\n{note}"
    ),
    "extract_vitals": (
        "From the clinical note below, extract ALL vital signs mentioned. "
        "Return JSON: {{temperature, blood_pressure, heart_rate, respiratory_rate, oxygen_saturation}}. "
        "Use null for missing fields.\n\nNote:\n{note}"
    ),
    "extract_findings": (
        "From the clinical note below, list ALL objective clinical findings (exam findings, test results). "
        "Return a JSON array of strings. Return [] if none.\n\nNote:\n{note}"
    ),
    "extract_diagnosis": (
        "From the clinical note below, extract the PRIMARY diagnosis if clearly stated. "
        "If ambiguous, return null. Return a plain string or null.\n\nNote:\n{note}"
    ),
    "extract_icd_code": (
        "From the clinical note below, determine the correct ICD-10 code for the primary diagnosis. "
        "Return ONLY the code (e.g. J02.0) or null if uncertain.\n\nNote:\n{note}"
    ),
    "extract_medications": (
        "From the clinical note below, list ALL medications mentioned (current or prescribed). "
        "Return a JSON array of strings. Return [] if none.\n\nNote:\n{note}"
    ),
    "extract_treatment_plan": (
        "From the clinical note below, extract the treatment plan items. "
        "Return a JSON array of strings. Return [] if none.\n\nNote:\n{note}"
    ),
    "generate_summary": (
        "Write a concise SOAP summary for this clinical note.\n\n"
        "Format:\nSubjective:\n...\nObjective:\n...\nAssessment:\n...\nPlan:\n...\n\n"
        "Use ONLY information from the note. Do NOT add anything not stated.\n\nNote:\n{note}"
    ),
}


def _call_llm(prompt: str) -> str:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are a precise clinical extraction assistant. Follow instructions exactly. Never hallucinate."},
            {"role": "user",   "content": prompt},
        ],
        temperature=0,
        max_tokens=600,
    )
    return response.choices[0].message.content.strip()


def _parse_response(action: str, raw: str):
    """Parse LLM response according to action's expected type."""
    raw = re.sub(r"^```(?:json)?\s*", "", raw).rstrip("`").strip()

    if action in ("extract_chief_complaint", "extract_diagnosis", "extract_icd_code"):
        if raw.lower() in ("null", "none", ""):
            return None
        return raw

    if action in ("extract_findings", "extract_medications",
                  "extract_treatment_plan"):
        try:
            val = json.loads(raw)
            return val if isinstance(val, list) else []
        except Exception:
            # Try to salvage a plain string as single-item list
            return [raw] if raw else []

    if action == "extract_vitals":
        try:
            return json.loads(raw)
        except Exception:
            return {}

    # generate_summary → plain string
    return raw


def run_agent(task: dict) -> dict:
    """
    Run one full OpenEnv episode for a given task.
    Returns the final state and score.
    """
    env = ClinicalEnv()
    obs = env.reset(task)
    note = obs["note"]

    action_sequence = [
        "extract_chief_complaint",
        "extract_vitals",
        "extract_findings",
        "extract_diagnosis",
        "extract_icd_code",
        "extract_medications",
        "extract_treatment_plan",
        "generate_summary",
    ]

    done = False
    for action in action_sequence:
        if done:
            break
        prompt = ACTION_PROMPTS[action].format(note=note)
        raw = _call_llm(prompt)
        prediction = _parse_response(action, raw)
        obs, _, done, info = env.step(action, prediction)
        print(f"  [{info['steps']}/8] {action} → {str(prediction)[:60]}")

    return env.state()


if __name__ == "__main__":
    from grader import grade_output

    for difficulty in ["easy", "medium", "hard"]:
        tasks = ClinicalEnv.load_tasks(f"tasks/{difficulty}.json")
        for task in tasks:
            print(f"\n{'='*60}")
            print(f"Task: {task['id']}  ({difficulty.upper()})")
            print(f"Note: {task['note'][:80]}...")
            final_state = run_agent(task)
            result = grade_output(final_state, task["ground_truth"], task["note"])
            print(f"\nFinal Score : {result['final_score']}")
            print(f"Breakdown   : {result['breakdown']}")
