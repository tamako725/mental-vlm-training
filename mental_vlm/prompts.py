from __future__ import annotations

import json
from typing import Any

from .schema import RawMentalVideoInput


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


MEDIA_INTEGRITY_RULES = """The source is a post-produced internet video, not a guaranteed clean live recording. Media-integrity notes may describe only BGM, decorative effects, subtitles, narration/dubbing, editing, and speech reliability. They are not semantic annotations. Treat BGM and decorative effects as non-person evidence; do not attribute embedded subtitles or narration to an on-screen person unless audiovisual evidence supports it; discount unclear speech and possible audio/video discontinuity. Never infer a mental state merely from editing choices.
"""


def mental_expectation_prompt(record: RawMentalVideoInput) -> str:
    public_input = record.model_dump(mode="json")
    return (
        "Task: infer each meaningfully observable human's current mental state and the mental/"
        "interaction state that person wants to reach or maintain next. Return only schema-valid "
        "JSON. This is mental-state data, not action prediction.\n\n"
        "Use this internal check: (1) identify reliable audiovisual cues; (2) infer the person's "
        "current emotion, attention, need/concern, communication intent, and attitude; (3) infer "
        "the desired next internal and relational outcome; (4) check that the desire is supported "
        "and not merely a restatement of a likely physical action. Do not generate action "
        "candidates, physical transitions, branches, rankings, or robot actions.\n\n"
        + MEDIA_INTEGRITY_RULES
        + "\nSemantic rules:\n"
        "- current_mental_state means how the person presently feels, interprets, attends, and is motivated.\n"
        "- desired_next_mental_and_interaction_state means the subjective state the person wants to reach or preserve.\n"
        "- desired_self_state and desired_interaction_state must describe internal/relational outcomes, not body movements.\n"
        "- Bad desired-state answer: 'continue petting the cat'. Good answer: 'maintain a calm, affectionate, mutually responsive bond'.\n"
        "- Physical actions may appear only in observed_evidence.\n"
        "- If a desired state is not reliably inferable, write 'unknown' and lower confidence.\n"
        "- Do not add robot decisions or recommended actions.\n"
        "- Predict humans only. Animals may be interaction partners, never mental-state rows.\n"
        "- Give person_01, person_02, ... in first-observation order and a readable person_description.\n"
        "- Use at most four short observed_evidence items per person. Write free text in concise Simplified Chinese and enum values in English.\n\n"
        f"Raw video input:\n{_json(public_input)}\n"
        "The output schema is enforced separately by the structured-output interface."
    )
