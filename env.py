"""
Clinical Note Summariser — OpenEnv Environment
Implements step() / reset() / state() API as required by the spec.
"""

import json
from pathlib import Path
from typing import Any, Dict, Tuple


# ── Action constants ──────────────────────────────────────────────────────────
ACTIONS = [
    "extract_chief_complaint",
    "extract_vitals",
    "extract_findings",
    "extract_diagnosis",
    "extract_icd_code",
    "extract_medications",
    "extract_treatment_plan",
    "generate_summary",
]

MAX_STEPS = 8


class ClinicalEnv:
    """
    OpenEnv-compatible environment for clinical note summarisation.

    The agent receives a free-text clinical note and must issue a sequence
    of structured extraction actions before generating a final SOAP summary.

    Observation space : dict  { note: str, state: dict, steps_remaining: int }
    Action space      : enum  (see ACTIONS list above)
    Reward            : float 0.0 – 1.0  (computed by grader.py)
    """

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def __init__(self):
        self._task: Dict = {}
        self._state: Dict = {}
        self._steps: int = 0
        self._done: bool = False

    def reset(self, task: Dict) -> Dict:
        """
        Start a new episode with the given task dict.
        Returns the initial observation.
        """
        self._task = task
        self._steps = 0
        self._done = False
        self._state = {
            "chief_complaint":        None,
            "vitals":                 {},
            "findings":               [],
            "diagnosis":              None,
            "icd_code":               None,
            "differential_diagnosis": [],
            "medications":            [],
            "treatment_plan":         [],
            "soap_summary":           None,
        }
        return self._observation()

    def step(self, action: str, prediction: Any) -> Tuple[Dict, float, bool, Dict]:
        """
        Apply one agent action.

        Args:
            action     : one of ACTIONS
            prediction : value extracted by the agent for this field

        Returns:
            observation  : current env state
            reward       : partial reward signal (0.0 placeholder until done)
            done         : True when episode ends
            info         : auxiliary info dict
        """
        if self._done:
            raise RuntimeError("Episode is finished. Call reset() to start a new one.")

        if action not in ACTIONS:
            raise ValueError(f"Unknown action '{action}'. Valid: {ACTIONS}")

        self._steps += 1

        # ── Apply action to state ─────────────────────────────────────────────
        field_map = {
            "extract_chief_complaint":  "chief_complaint",
            "extract_vitals":           "vitals",
            "extract_findings":         "findings",
            "extract_diagnosis":        "diagnosis",
            "extract_icd_code":         "icd_code",
            "extract_medications":      "medications",
            "extract_treatment_plan":   "treatment_plan",
        }

        if action in field_map:
            self._state[field_map[action]] = prediction

        elif action == "generate_summary":
            self._state["soap_summary"] = prediction
            self._done = True

        # Episode ends if max steps reached
        if self._steps >= MAX_STEPS:
            self._done = True

        reward = 0.0  # full reward computed at episode end by grader
        info = {"steps": self._steps, "done": self._done}
        return self._observation(), reward, self._done, info

    def state(self) -> Dict:
        """Return the current internal state (for external graders)."""
        return dict(self._state)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _observation(self) -> Dict:
        return {
            "note":            self._task.get("note", ""),
            "state":           dict(self._state),
            "steps_remaining": MAX_STEPS - self._steps,
        }

    @property
    def ground_truth(self) -> Dict:
        return self._task.get("ground_truth", {})

    @staticmethod
    def load_tasks(path: str):
        """Load a JSON task file and return list of task dicts."""
        with open(path) as f:
            return json.load(f)


# ── Quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    tasks = ClinicalEnv.load_tasks("tasks/easy.json")
    env = ClinicalEnv()
    obs = env.reset(tasks[0])
    print("Note:", obs["note"][:80], "...")
    obs, r, done, info = env.step("extract_chief_complaint", "sore throat")
    print("State after step 1:", obs["state"])
    obs, r, done, info = env.step("generate_summary", "S:sore throat\nO:fever\nA:strep\nP:penicillin")
    print("Done:", done, "| Steps:", info["steps"])
