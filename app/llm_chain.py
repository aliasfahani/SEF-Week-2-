import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

from google import genai
from pydantic import ValidationError

from app.schemas import ExtractionMetadata, PropertyFeatures, Stage1Extraction


class LLMChainError(Exception):
    pass


class LLMChain:
    def __init__(
        self,
        api_key: str,
        model_name: str,
        prompts_dir: Path,
        artifacts_dir: Path,
    ) -> None:
        self.prompts_dir = prompts_dir
        self.artifacts_dir = artifacts_dir
        self.prompt_logs_path = artifacts_dir / "prompt_eval_log.jsonl"
        self.prompt_winner_path = artifacts_dir / "prompt_winner.json"
        self.stage1_v1 = (prompts_dir / "stage1_v1.txt").read_text(encoding="utf-8")
        self.stage1_v2 = (prompts_dir / "stage1_v2.txt").read_text(encoding="utf-8")
        self.stage2_prompt = (prompts_dir / "stage2.txt").read_text(encoding="utf-8")
        self.llm_enabled = bool(api_key)

        self.client = None
        if self.llm_enabled:
            self.client = genai.Client(api_key=api_key)
            self.model_name = model_name

    def get_preferred_prompt_version(self) -> str:
        if self.prompt_winner_path.exists():
            data = json.loads(self.prompt_winner_path.read_text(encoding="utf-8"))
            version = data.get("winner", "v1")
            if version in {"v1", "v2"}:
                return version
        return "v1"

    @staticmethod
    def _extract_json_object(raw_text: str) -> Dict[str, object]:
        text = raw_text.strip()
        if "```" in text:
            text = text.replace("```json", "```")
            parts = text.split("```")
            text_candidates = [p.strip() for p in parts if p.strip().startswith("{")]
            if text_candidates:
                text = text_candidates[0]

        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise LLMChainError("Model output did not contain a valid JSON object.")
        payload = text[start : end + 1]
        try:
            return json.loads(payload)
        except json.JSONDecodeError as exc:
            raise LLMChainError(f"Failed to parse model JSON: {exc}") from exc

    def _build_stage1_prompt(self, version: str, query: str) -> str:
        template = self.stage1_v1 if version == "v1" else self.stage1_v2
        return template.replace("{user_query}", query)

    def _call_llm(self, prompt: str) -> str:
        if not self.llm_enabled or self.client is None:
            raise LLMChainError("Gemini API key is missing. LLM calls are disabled.")
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        if not response or not getattr(response, "text", None):
            raise LLMChainError("Empty response from Gemini.")
        return response.text

    def _log_prompt_run(
        self,
        version: str,
        query: str,
        raw_output: str,
        validation_passed: bool,
        missing_count: int,
        error: Optional[str] = None,
    ) -> None:
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "prompt_version": version,
            "query": query,
            "raw_output": raw_output,
            "validation_passed": validation_passed,
            "missing_count": missing_count,
            "error": error,
        }
        with open(self.prompt_logs_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def _validate_stage1(self, payload: Dict[str, object], version: str) -> Stage1Extraction:
        features_data = payload.get("features", {})
        metadata_data = payload.get("metadata", {})
        metadata_data.setdefault("prompt_version", version)

        try:
            extraction = Stage1Extraction(
                features=PropertyFeatures(**features_data),
                metadata=ExtractionMetadata(**metadata_data),
            )
        except ValidationError as exc:
            raise LLMChainError(f"Stage 1 schema validation failed: {exc}") from exc
        return extraction

    def extract_features(self, query: str, version: Optional[str] = None) -> Stage1Extraction:
        selected_version = version or self.get_preferred_prompt_version()
        prompt = self._build_stage1_prompt(selected_version, query)
        raw_output = ""

        try:
            raw_output = self._call_llm(prompt)
            parsed = self._extract_json_object(raw_output)
            extraction = self._validate_stage1(parsed, selected_version)
            self._log_prompt_run(
                version=selected_version,
                query=query,
                raw_output=raw_output,
                validation_passed=True,
                missing_count=len(extraction.metadata.missing_required),
            )
            return extraction
        except Exception as exc:
            required_fields = list(PropertyFeatures.model_fields.keys())
            fallback = Stage1Extraction(
                features=PropertyFeatures(),
                metadata=ExtractionMetadata(
                    confidently_extracted=[],
                    missing_required=required_fields,
                    extraction_notes=f"Fallback extraction used: {exc}",
                    prompt_version=selected_version,
                    validation_passed=False,
                ),
            )
            self._log_prompt_run(
                version=selected_version,
                query=query,
                raw_output=raw_output,
                validation_passed=False,
                missing_count=len(required_fields),
                error=str(exc),
            )
            return fallback

    def run_prompt_comparison(self, query: str) -> Tuple[Stage1Extraction, Stage1Extraction]:
        return self.extract_features(query, "v1"), self.extract_features(query, "v2")

    def select_prompt_winner(self, sample_queries: list[str]) -> Dict[str, object]:
        score = {
            "v1": {"valid_runs": 0, "total_missing": 0, "runs": 0},
            "v2": {"valid_runs": 0, "total_missing": 0, "runs": 0},
        }
        for query in sample_queries:
            for version in ("v1", "v2"):
                extraction = self.extract_features(query, version)
                score[version]["runs"] += 1
                if extraction.metadata.validation_passed:
                    score[version]["valid_runs"] += 1
                score[version]["total_missing"] += len(extraction.metadata.missing_required)

        def rank_key(item: tuple[str, dict]) -> tuple[int, int]:
            _, metrics = item
            return (metrics["valid_runs"], -metrics["total_missing"])

        winner = max(score.items(), key=rank_key)[0]
        result = {"winner": winner, "scoreboard": score}
        self.prompt_winner_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    def interpret_prediction(
        self,
        query: str,
        merged_features: Dict[str, object],
        prediction: float,
        training_stats: Dict[str, float],
    ) -> str:
        prompt = self.stage2_prompt
        prompt = prompt.replace("{user_query}", query)
        prompt = prompt.replace("{features_json}", json.dumps(merged_features, indent=2))
        prompt = prompt.replace("{prediction}", f"{prediction:.2f}")
        prompt = prompt.replace("{training_stats_json}", json.dumps(training_stats, indent=2))

        try:
            return self._call_llm(prompt).strip()
        except Exception as exc:
            median = training_stats.get("median_sale_price")
            q1 = training_stats.get("q1_sale_price")
            q3 = training_stats.get("q3_sale_price")
            return (
                f"Predicted price is ${prediction:,.0f}. "
                f"Training median is ${median:,.0f} with a typical range of ${q1:,.0f}-${q3:,.0f}. "
                f"LLM interpretation fallback triggered due to: {exc}"
            )
