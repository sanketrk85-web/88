"""Offline tests for rubric parsing and Gemini-score integration."""

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

import evaluator as ev


sample_image = (
    Path(__file__).resolve().parent / "sample_data" / "sample_answer.png"
).read_bytes()
encoded_image = ev.prepare_image(sample_image)
prepared_image = Image.open(io.BytesIO(base64.b64decode(encoded_image)))
assert prepared_image.format == "JPEG"
assert max(prepared_image.size) <= 1200


class FakeModels:
    def __init__(self, response_text):
        self.response_text = response_text
        self.request = None

    def generate_content(self, **kwargs):
        self.request = kwargs
        return SimpleNamespace(text=self.response_text)


class FakeClient:
    def __init__(self, response_text):
        self.models = FakeModels(response_text)


ocr_client = FakeClient(
    "Cloud computing means using remote servers over the internet."
)
ocr_result = ev.extract_text(ocr_client, encoded_image)
assert ocr_result["text"].startswith("Cloud computing means")
assert isinstance(ocr_client.models.request["contents"][0], ev.types.Part)
assert ocr_client.models.request["contents"][1].startswith("Transcribe")

rubric = """Definition of cloud computing - 2 marks
- Scalability — 2 marks
3) Cost reduction: 2
Accessibility | 2 marks
Any relevant additional advantage - 2 marks"""
criteria, bad_lines = ev.parse_rubric(rubric)
assert len(criteria) == 5
assert not bad_lines
assert sum(item["max_marks"] for item in criteria) == 10
assert criteria[1]["criterion"] == "Scalability"

_, bad_lines = ev.parse_rubric("Scalability two marks")
assert bad_lines == ["Scalability two marks"]
assert ev.evidence_found("servers over the internet", "Cloud servers over the internet")
assert not ev.evidence_found("unrelated claim", "Cloud servers over the internet")

client = FakeClient(json.dumps({
    "criteria": [
        {
            "criterion": "Definition of cloud computing",
            "awarded_marks": 2,
            "reason": "The answer defines cloud computing.",
            "evidence": "Cloud computing means using servers over the internet.",
        },
        {
            "criterion": "Scalability",
            "awarded_marks": 1.5,
            "reason": "The answer mentions scalability.",
            "evidence": "It is scalable.",
        },
        {
            "criterion": "Cost reduction",
            "awarded_marks": 0,
            "reason": "No cost benefit is stated.",
            "evidence": "",
        },
    ],
    "feedback": "Add detail about cost reduction.",
}))
result = ev.evaluate_answer(
    client,
    "Explain the advantages of cloud computing.",
    criteria[:3],
    "Cloud computing means using servers over the internet. It saves cost.",
    "Cloud services provide scalable, cost-effective computing.",
)

request_data = json.loads(client.models.request["contents"])
assert request_data["rubric"][0] == {
    "criterion": "Definition of cloud computing",
    "maximum_marks": 2,
}
assert request_data["model_answer"] == (
    "Cloud services provide scalable, cost-effective computing."
)
assert result["rows"][0]["awarded"] == 2
assert result["rows"][1]["awarded"] == 1.5
assert result["rows"][2]["awarded"] == 0
assert result["rows"][0]["evidence_verified"] is True
assert result["rows"][1]["evidence_verified"] is False
assert result["total"] == 3.5
assert result["max_total"] == 6
assert result["feedback"] == "Add detail about cost reduction."
print("All offline integration tests passed.")
