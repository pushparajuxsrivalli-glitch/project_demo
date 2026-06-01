"""
MediGraph AI — Validation & Normalization Agent
================================================
Runs after Metadata Enrichment Agent.

Responsibilities
----------------
- Normalize disease names
- Normalize medicine names
- Normalize symptom names
- Remove duplicates
- Standardize terminology
- Clean OCR extraction noise
- Improve DB consistency

Examples
--------
Sugar → Diabetes
High BP → Hypertension
Type 2 Diabetes → Diabetes
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

log = logging.getLogger("medigraph.validation_agent")


NORMALIZATION_MAP = {
    "sugar": "Diabetes",
    "high blood sugar": "Diabetes",
    "type 2 diabetes": "Diabetes",
    "high bp": "Hypertension",
    "bp": "Hypertension",
}


@dataclass
class ValidationResult:

    normalized_entities: dict = field(default_factory=dict)

    validation_done: bool = False

    validation_summary: str = ""

    def to_state(self):

        return {
            "normalized_entities": self.normalized_entities,
            "validation_done": self.validation_done,
            "validation_summary": self.validation_summary,
        }


class ValidationAgent:

    async def run(
        self,
        medical_entities: dict
    ):

        normalized = {}

        for key, values in medical_entities.items():

            if isinstance(values, list):

                cleaned = []

                for value in values:

                    if isinstance(value, str):

                        value_lower = value.lower()

                        if value_lower in NORMALIZATION_MAP:

                            cleaned.append(
                                NORMALIZATION_MAP[value_lower]
                            )

                        else:
                            cleaned.append(value)

                normalized[key] = list(set(cleaned))

            else:
                normalized[key] = values

        result = ValidationResult(
            normalized_entities=normalized,
            validation_done=True,
            validation_summary="Medical entities normalized successfully."
        )

        return result.to_state()


async def validation_node(state: dict):

    agent = ValidationAgent()

    return await agent.run(
        medical_entities=state.get(
            "medical_entities",
            {}
        )
    )