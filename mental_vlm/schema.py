from __future__ import annotations

import copy
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


Confidence = float
MediaPresence = Literal["present", "absent", "possible", "unknown"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PredictionBoundary(StrictModel):
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _ordered(self) -> "PredictionBoundary":
        if self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must be greater than start_seconds")
        return self


class RawVideoStory(StrictModel):
    video: str
    scene_context: str


class MediaIntegrityNotes(StrictModel):
    background_music: MediaPresence = "unknown"
    decorative_sound_effects: MediaPresence = "unknown"
    embedded_subtitles: MediaPresence = "possible"
    narration_or_dubbing: MediaPresence = "unknown"
    postproduction_editing: MediaPresence = "present"
    speech_reliability: Literal["high", "conditional", "low", "unknown"] = "unknown"
    processing_note: str


class RawMentalVideoInput(StrictModel):
    schema_version: Literal["mental_raw_video_input.v0.1"]
    sample_id: str
    modality: Literal["video"] = "video"
    target_agent: str
    story: RawVideoStory
    prediction_boundary: PredictionBoundary
    media_integrity: MediaIntegrityNotes


class AttitudeAndTrustField(StrictModel):
    target: str
    stance: str
    trust: Literal["low", "medium", "high", "unknown"]
    confidence: Confidence = Field(ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)


class CurrentEmotionSnapshot(StrictModel):
    label: str
    valence: Literal["negative", "neutral", "positive", "mixed", "unknown"]
    intensity: Literal["low", "medium", "high", "unknown"]


class CurrentMentalSnapshot(StrictModel):
    emotion: CurrentEmotionSnapshot
    energy: Literal["low", "medium", "high", "unknown"]
    attention_focus: str
    current_need_or_concern: str
    communication_intent: str
    attitude_and_trust: list[AttitudeAndTrustField] = Field(default_factory=list)


class DesiredMentalInteractionState(StrictModel):
    desired_emotion: CurrentEmotionSnapshot
    desired_energy: Literal["low", "medium", "high", "unknown"]
    desired_self_state: str
    desired_interaction_state: str
    interaction_preference: str | None = None
    interaction_boundary: str | None = None


class MentalExpectationPerson(StrictModel):
    track_id: str
    person_description: str
    observation_mode: Literal["on_screen", "off_screen_audio", "both"]
    current_mental_state: CurrentMentalSnapshot
    desired_next_mental_and_interaction_state: DesiredMentalInteractionState
    observed_evidence: list[str] = Field(min_length=1, max_length=4)
    confidence: Confidence = Field(ge=0.0, le=1.0)


class MentalExpectationPrediction(StrictModel):
    scene_summary: str
    people: list[MentalExpectationPerson]
    uncertainty_notes: list[str] = Field(default_factory=list, max_length=4)

    @field_validator("people")
    @classmethod
    def _unique_people(
        cls, value: list[MentalExpectationPerson]
    ) -> list[MentalExpectationPerson]:
        ids = [person.track_id for person in value]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("people must contain at least one unique track_id")
        return value


def codex_strict_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Adapt Pydantic JSON Schema to Codex strict structured-output rules."""

    output = copy.deepcopy(schema)

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            node.pop("default", None)
            properties = node.get("properties")
            if isinstance(properties, dict):
                node["required"] = list(properties)
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(output)
    return output
