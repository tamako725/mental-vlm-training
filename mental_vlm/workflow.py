from __future__ import annotations

from pathlib import Path
from typing import Any

from .media import extract_video_frames_to_directory, extract_video_segment, resolve_media_path
from .prompts import mental_expectation_prompt
from .quality import audit_mental_expectation_result
from .schema import MentalExpectationPrediction, RawMentalVideoInput


class MentalDataWorkflow:
    """Prepare and validate single-pass mental-state data generation tasks."""

    def __init__(self, video_max_frames: int = 6) -> None:
        self.video_max_frames = max(1, int(video_max_frames))

    def prepare_sample(
        self,
        record: dict[str, Any],
        base_dir: str,
        task_dir: str | Path,
    ) -> dict[str, Any]:
        task_root = Path(task_dir).resolve()
        raw_input = RawMentalVideoInput.model_validate(record)
        source_video = resolve_media_path(raw_input.story.video, base_dir)
        task = self.build_task(record, base_dir)
        context_video = extract_video_segment(
            source_video,
            task_root / "media" / f"{task['sample_id']}_context.mp4",
            task["prediction_boundary"]["start_seconds"],
            task["prediction_boundary"]["end_seconds"],
        )
        frame_paths, timestamps = extract_video_frames_to_directory(
            context_video,
            task_root / "frames" / task["sample_id"],
            self.video_max_frames,
            0.0,
            task["prediction_boundary"]["end_seconds"]
            - task["prediction_boundary"]["start_seconds"],
        )
        task["media"]["context_video_path"] = Path(context_video).relative_to(task_root).as_posix()
        task["media"]["context_frame_paths"] = [
            Path(path).relative_to(task_root).as_posix() for path in frame_paths
        ]
        task["media"]["context_frame_timestamps"] = timestamps
        return task

    def build_task(self, record: dict[str, Any], base_dir: str = "") -> dict[str, Any]:
        raw_input = RawMentalVideoInput.model_validate(record)
        video_path = resolve_media_path(raw_input.story.video, base_dir)
        if not Path(video_path).is_file():
            raise FileNotFoundError(f"raw context video not found: {raw_input.story.video}")
        public_input = raw_input.model_copy(deep=True)
        public_input.story.video = "(attached context-only video)"
        return {
            "schema_version": "mental_expectation_codex_task.v0.3",
            "sample_id": raw_input.sample_id,
            "task": "current_and_desired_mental_state",
            "single_branch": True,
            "status": "ready_for_blind_codex",
            "execution_backend": "isolated_codex_workflow",
            "reasoning_scaffold": [
                "reliable_observations",
                "current_mental_state",
                "desired_mental_and_interaction_state",
                "mental_consistency_check",
            ],
            "output_contract": "current_and_desired_mental_state_only",
            "raw_video_input": public_input.model_dump(mode="json"),
            "prediction_boundary": raw_input.prediction_boundary.model_dump(mode="json"),
            "media": {
                "context_video_path": "",
                "context_frame_paths": [],
                "context_frame_timestamps": [],
            },
            "codex_instructions": mental_expectation_prompt(public_input),
            "response_schema": MentalExpectationPrediction.model_json_schema(),
        }

    def finalize_response(
        self,
        task: dict[str, Any],
        response_record: dict[str, Any],
    ) -> dict[str, Any]:
        sample_id = str(task.get("sample_id") or "")
        output: dict[str, Any] = {
            "schema_version": "mental_expectation_prediction.v0.3",
            "sample_id": sample_id,
        }
        try:
            response_sample_id = str(response_record.get("sample_id") or sample_id)
            if response_sample_id != sample_id:
                raise ValueError(
                    f"response sample_id mismatch: expected={sample_id}, returned={response_sample_id}"
                )
            payload = response_record.get("response") or response_record.get("result") or response_record
            prediction = MentalExpectationPrediction.model_validate(payload)
            prediction_payload = prediction.model_dump(mode="json")
            people = prediction_payload["people"]
            quality_audit = audit_mental_expectation_result(prediction_payload)
            output["result"] = {
                "status": "success",
                "task": "current_and_desired_mental_state",
                "execution_backend": "isolated_codex_workflow",
                "framework": "mental_vlm_single_pass",
                "single_branch": True,
                "prediction_boundary": task.get("prediction_boundary") or {},
                "scene_summary": prediction_payload["scene_summary"],
                "people": people,
                "prediction": {
                    person["track_id"]: {
                        "current_mental_state": person["current_mental_state"],
                        "desired_next_mental_and_interaction_state": person[
                            "desired_next_mental_and_interaction_state"
                        ],
                    }
                    for person in people
                },
                "uncertainty_notes": prediction_payload["uncertainty_notes"],
                "mental_quality_audit": quality_audit,
                "training_eligible": quality_audit["passed"],
                "workflow_stats": {
                    "codex_tasks": 1,
                    "internal_reasoning_steps": 4,
                    "action_branches": 0,
                    "physical_transition_simulations": 0,
                },
            }
        except Exception as exc:
            output["result"] = {
                "status": "failed",
                "task": "current_and_desired_mental_state",
                "execution_backend": "isolated_codex_workflow",
                "framework": "mental_vlm_single_pass",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "workflow_stats": {"codex_tasks": 1, "internal_reasoning_steps": 0},
            }
        return output
