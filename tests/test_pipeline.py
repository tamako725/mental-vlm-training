from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

import run
from mental_vlm.quality import desired_state_action_bias
from mental_vlm.schema import RawMentalVideoInput, codex_strict_json_schema
from mental_vlm.workflow import MentalDataWorkflow
from tools.run_codex_microbatches import resolve_codex_command


def raw_record(video: str) -> dict:
    return {
        "schema_version": "mental_raw_video_input.v0.1",
        "sample_id": "example_001",
        "modality": "video",
        "target_agent": "all observable humans",
        "story": {"video": video, "scene_context": "A person interacts with a pet."},
        "prediction_boundary": {"start_seconds": 0.0, "end_seconds": 8.0},
        "media_integrity": {
            "background_music": "unknown",
            "decorative_sound_effects": "unknown",
            "embedded_subtitles": "possible",
            "narration_or_dubbing": "unknown",
            "postproduction_editing": "present",
            "speech_reliability": "unknown",
            "processing_note": "Synthetic test input.",
        },
    }


def valid_response() -> dict:
    return {
        "scene_summary": "一名成人在室内与宠物平静互动。",
        "people": [
            {
                "track_id": "person_01",
                "person_description": "画面中央的成人",
                "observation_mode": "on_screen",
                "current_mental_state": {
                    "emotion": {
                        "label": "放松",
                        "valence": "positive",
                        "intensity": "low",
                    },
                    "energy": "medium",
                    "attention_focus": "面前的宠物",
                    "current_need_or_concern": "维持舒适互动",
                    "communication_intent": "温和回应",
                    "attitude_and_trust": [],
                },
                "desired_next_mental_and_interaction_state": {
                    "desired_emotion": {
                        "label": "安心",
                        "valence": "positive",
                        "intensity": "low",
                    },
                    "desired_energy": "medium",
                    "desired_self_state": "保持放松和满足",
                    "desired_interaction_state": "维持亲密且相互回应的关系",
                    "interaction_preference": None,
                    "interaction_boundary": None,
                },
                "observed_evidence": ["持续注视宠物", "姿态放松"],
                "confidence": 0.82,
            }
        ],
        "uncertainty_notes": [],
    }


def work_dir(name: str) -> Path:
    target = Path(".test_work") / name
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    return target.resolve()


def test_raw_input_rejects_semantic_annotations() -> None:
    record = raw_record("example.mp4")
    record["gold_mental_state"] = {"emotion": "happy"}
    with pytest.raises(ValidationError):
        RawMentalVideoInput.model_validate(record)


def test_cli_contains_only_current_pipeline_commands() -> None:
    parser = run.build_parser()
    subparsers = next(action for action in parser._actions if action.dest == "command")
    assert set(subparsers.choices) == {"prepare-mental", "finalize-mental"}


def test_task_is_blind_single_branch_and_current_only() -> None:
    tmp_path = work_dir("build_task")
    video = tmp_path / "example.mp4"
    video.touch()
    task = MentalDataWorkflow().build_task(raw_record(str(video)), str(tmp_path))
    assert task["single_branch"] is True
    assert task["task"] == "current_and_desired_mental_state"
    assert task["output_contract"] == "current_and_desired_mental_state_only"
    assert "six_stage" not in json.dumps(task, ensure_ascii=False).lower()
    assert "robot actions" in task["codex_instructions"]


def test_finalize_produces_training_candidate() -> None:
    tmp_path = work_dir("finalize")
    video = tmp_path / "example.mp4"
    video.touch()
    workflow = MentalDataWorkflow()
    task = workflow.build_task(raw_record(str(video)), str(tmp_path))
    output = workflow.finalize_response(
        task,
        {"sample_id": "example_001", "response": valid_response()},
    )
    assert output["result"]["status"] == "success"
    assert output["result"]["training_eligible"] is True
    assert output["result"]["workflow_stats"]["action_branches"] == 0


def test_action_only_desire_is_rejected_by_quality_gate() -> None:
    tmp_path = work_dir("quality")
    assert desired_state_action_bias("继续抚摸猫") is True
    assert desired_state_action_bias("维持亲密且相互回应的关系") is False
    video = tmp_path / "example.mp4"
    video.touch()
    workflow = MentalDataWorkflow()
    task = workflow.build_task(raw_record(str(video)), str(tmp_path))
    response = valid_response()
    response["people"][0]["desired_next_mental_and_interaction_state"][
        "desired_self_state"
    ] = "继续抚摸猫"
    output = workflow.finalize_response(task, {"response": response})
    assert output["result"]["training_eligible"] is False


def test_strict_schema_requires_every_property() -> None:
    schema = codex_strict_json_schema(valid_response_schema())

    def visit(node: object) -> None:
        if isinstance(node, dict):
            properties = node.get("properties")
            if isinstance(properties, dict):
                assert node["required"] == list(properties)
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(schema)


def valid_response_schema() -> dict:
    from mental_vlm.schema import MentalExpectationPrediction

    return MentalExpectationPrediction.model_json_schema()


def test_codex_executable_uses_environment_variable(monkeypatch) -> None:
    tmp_path = work_dir("codex")
    executable = tmp_path / "codex-test.exe"
    executable.touch()
    monkeypatch.setenv("MENTAL_VLM_CODEX", str(executable))
    assert resolve_codex_command() == str(executable.resolve())
