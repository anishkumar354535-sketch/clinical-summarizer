"""
Clinical Note Summariser — Grader / Reward Function
Scores agent output against ground truth on a 0.0–1.0 scale.
Hallucinated content is penalised heavily.
"""

from __future__ import annotations
import re
from typing import Dict, List


# ── Weights ────────────────────────────────────────────────────────────────────
W_CHIEF_COMPLAINT = 0.15
W_DIAGNOSIS       = 0.20
W_ICD_CODE        = 0.15
W_VITALS          = 0.10
W_FINDINGS        = 0.10
W_TREATMENT       = 0.10
W_SOAP            = 0.10
W_COMPLETENESS    = 0.10

# Penalties
P_HALLUCINATED_FINDING   = -0.50
P_WRONG_DIAGNOSIS        = -0.30
P_FABRICATED_VITAL       = -0.40
P_WRONG_ICD              = -0.20


def _normalize(s: str | None) -> str:
    if s is None:
        return ""
    return re.sub(r"\s+", " ", s.strip().lower())


def _icd_match(pred: str | None, gt: str | None) -> bool:
    """Accept exact match or correct prefix (e.g. E11 matches E11.9)."""
    if not pred or not gt:
        return False
    p, g = _normalize(pred), _normalize(gt)
    return p == g or g.startswith(p) or p.startswith(g)


def _list_overlap(pred: List[str], gt: List[str]) -> float:
    """Partial credit: fraction of GT items found in prediction."""
    if not gt:
        return 1.0  # nothing expected → full credit
    pred_str = " ".join(_normalize(x) for x in (pred or []))
    hits = sum(1 for item in gt if _normalize(item) in pred_str)
    return hits / len(gt)


def _vitals_ok(pred_vitals: dict, gt_vitals: dict, note: str) -> tuple[float, float]:
    """
    Returns (score, penalty).
    Fabricated vitals = value appears in pred but NOT in the original note.
    """
    if not gt_vitals:
        return 1.0, 0.0

    score = 0.0
    penalty = 0.0
    fields = ["temperature", "blood_pressure", "heart_rate",
              "respiratory_rate", "oxygen_saturation"]
    expected = [f for f in fields if gt_vitals.get(f)]

    if not expected:
        return 1.0, 0.0

    for field in expected:
        gt_val = _normalize(gt_vitals.get(field, ""))
        pr_val = _normalize((pred_vitals or {}).get(field, ""))

        if not pr_val:
            continue  # missing — no score, no penalty

        if gt_val and gt_val in pr_val or pr_val in gt_val:
            score += 1.0 / len(expected)
        elif pr_val and pr_val not in _normalize(note):
            # value appears out of thin air
            penalty += P_FABRICATED_VITAL / len(expected)

    return score, penalty


def _soap_quality(soap: str | None) -> float:
    """Check that SOAP summary contains expected section headers."""
    if not soap:
        return 0.0
    s = _normalize(soap)
    sections = ["subjective", "objective", "assessment", "plan"]
    present = sum(1 for sec in sections if sec in s)
    return present / len(sections)


def _hallucination_check(pred: dict, gt: dict, note: str) -> float:
    """
    Penalise findings / diagnoses that appear in prediction but are NOT in
    the original note text.
    """
    penalty = 0.0
    note_lower = _normalize(note)

    # Check predicted findings against note
    for finding in (pred.get("findings") or []):
        if _normalize(finding) and _normalize(finding) not in note_lower:
            penalty += P_HALLUCINATED_FINDING
            break  # one penalty per episode

    # Check diagnosis hallucination
    pred_dx = _normalize(pred.get("diagnosis", ""))
    gt_dx   = _normalize(gt.get("diagnosis", ""))
    if pred_dx and gt_dx and pred_dx not in gt_dx and gt_dx not in pred_dx:
        if pred_dx not in note_lower:
            penalty += P_WRONG_DIAGNOSIS

    return penalty


def grade_output(pred: Dict, gt: Dict, note: str = "") -> Dict:
    """
    Score an agent's final state against ground truth.

    Args:
        pred  : agent's extracted state dict
        gt    : ground truth from task JSON
        note  : original clinical note text (used for hallucination check)

    Returns:
        dict with final_score (0.0–1.0) and component breakdown
    """
    score = 0.0
    breakdown = {}

    # 1. Chief complaint
    cc_pred = _normalize(pred.get("chief_complaint"))
    cc_gt   = _normalize(gt.get("chief_complaint"))
    cc_score = 1.0 if (cc_pred and cc_gt and (cc_pred in cc_gt or cc_gt in cc_pred)) else 0.0
    score += W_CHIEF_COMPLAINT * cc_score
    breakdown["chief_complaint"] = round(W_CHIEF_COMPLAINT * cc_score, 3)

    # 2. Diagnosis
    dx_pred = _normalize(pred.get("diagnosis"))
    dx_gt   = _normalize(gt.get("diagnosis"))
    dx_score = 1.0 if (dx_pred and dx_gt and (dx_pred in dx_gt or dx_gt in dx_pred)) else 0.0
    score += W_DIAGNOSIS * dx_score
    breakdown["diagnosis"] = round(W_DIAGNOSIS * dx_score, 3)

    # 3. ICD code
    icd_score = 1.0 if _icd_match(pred.get("icd_code"), gt.get("icd_code")) else 0.0
    score += W_ICD_CODE * icd_score
    breakdown["icd_code"] = round(W_ICD_CODE * icd_score, 3)

    # 4. Vitals
    v_score, v_penalty = _vitals_ok(
        pred.get("vitals", {}), gt.get("vitals", {}), note
    )
    score += W_VITALS * v_score + v_penalty
    breakdown["vitals"] = round(W_VITALS * v_score, 3)
    breakdown["vitals_penalty"] = round(v_penalty, 3)

    # 5. Findings overlap
    f_score = _list_overlap(pred.get("findings", []), gt.get("findings", []))
    score += W_FINDINGS * f_score
    breakdown["findings"] = round(W_FINDINGS * f_score, 3)

    # 6. Treatment plan overlap
    t_score = _list_overlap(pred.get("treatment_plan", []), gt.get("treatment_plan", []))
    score += W_TREATMENT * t_score
    breakdown["treatment_plan"] = round(W_TREATMENT * t_score, 3)

    # 7. SOAP quality
    soap_score = _soap_quality(pred.get("soap_summary"))
    score += W_SOAP * soap_score
    breakdown["soap_quality"] = round(W_SOAP * soap_score, 3)

    # 8. Completeness (how many non-null fields)
    expected_fields = ["chief_complaint", "diagnosis", "icd_code",
                       "treatment_plan", "soap_summary"]
    filled = sum(1 for f in expected_fields if pred.get(f))
    completeness = filled / len(expected_fields)
    score += W_COMPLETENESS * completeness
    breakdown["completeness"] = round(W_COMPLETENESS * completeness, 3)

    # 9. Hallucination penalties
    hall_penalty = _hallucination_check(pred, gt, note)
    score += hall_penalty
    breakdown["hallucination_penalty"] = round(hall_penalty, 3)

    final = round(max(0.0, min(1.0, score)), 4)
    return {"final_score": final, "breakdown": breakdown}


# ── Quick test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pred = {
        "chief_complaint": "sore throat",
        "vitals": {"temperature": "100.8°F"},
        "findings": ["strep test positive"],
        "diagnosis": "streptococcal pharyngitis",
        "icd_code": "J02.0",
        "treatment_plan": ["penicillin 10 days", "rest", "fluids"],
        "soap_summary": "Subjective:\nsore throat\nObjective:\ntemp 100.8F\nAssessment:\nstrep\nPlan:\npenicillin",
    }
    gt = {
        "chief_complaint": "sore throat",
        "vitals": {"temperature": "100.8F"},
        "findings": ["strep positive"],
        "diagnosis": "strep throat",
        "icd_code": "J02.0",
        "treatment_plan": ["penicillin"],
    }
    note = "Patient has sore throat. Fever 100.8F. Strep test positive."
    result = grade_output(pred, gt, note)
    print("Score:", result["final_score"])
    print("Breakdown:", result["breakdown"])
