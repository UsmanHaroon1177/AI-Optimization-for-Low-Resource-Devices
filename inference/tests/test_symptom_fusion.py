"""Symptom text combined with the photo (late fusion): symptom_fusion.py and the /predict symptom_text field.
The real encoder is replaced by a fake one; tests/test_real_models.py-style checks on the real files are in
TestRealHead at the bottom (skipped when the files are not there)."""
import json
import os

import numpy as np
import pytest

from symptom_fusion import MAX_TEXT_CHARS, SymptomHead, clean_text, log_softmax

CLASSES = ["Vitiligo", "Melasma", "Psoriasis", "Eczema", "Tinea", "Contact Dermatitis", "Seborrheic Dermatitis"]


def write_head(path, lam=1.0, favour=4):
    """A text model that reads every embedding as evidence for class `favour` (Tinea by default)."""
    weight = np.zeros((7, 4))
    weight[favour, 0] = 5.0
    json.dump({"version": "test-head", "classes": CLASSES, "lambda": lam, "C": 1.0, "weight": weight.tolist(),
               "bias": [0.0] * 7, "log_prior": np.log(np.full(7, 1 / 7)).tolist()}, open(path, "w"))
    return path


class FakeStudent:
    """The student's ONNX session with fixed logits (as in test_predict.py)."""

    def __init__(self, logits):
        self.logits = logits

    def run(self, names, feed):
        return [np.array([self.logits], np.float32), np.full((1, 10, 10), 0.5, np.float32)]


class FakeEncoder:
    def __init__(self):
        self.seen = []

    def encode(self, texts):
        self.seen += texts
        return np.tile(np.array([[1.0, 0, 0, 0]]), (len(texts), 1))


class TestSymptomHead:
    def test_success_text_moves_the_prediction_toward_its_condition(self, tmp_path):
        head = SymptomHead(write_head(tmp_path / "h.json"), CLASSES)
        image = np.array([0, 0, 0, 1.0, 0.8, 0, 0])            # image says Eczema, Tinea close behind
        fused = head.fuse(image, np.array([1.0, 0, 0, 0]))
        assert abs(fused.sum() - 1) < 1e-9
        assert CLASSES[int(fused.argmax())] == "Tinea"

    def test_success_text_at_the_prior_changes_nothing(self, tmp_path):
        head = SymptomHead(write_head(tmp_path / "h.json"), CLASSES)
        image = np.array([0.3, 0, 2.0, 1.0, 0.8, 0, 0])
        fused = head.fuse(image, np.zeros(4))                    # zero embedding -> uniform text = the prior
        assert np.allclose(fused, np.exp(log_softmax(image)))

    def test_success_lambda_zero_is_the_image_alone(self, tmp_path):
        head = SymptomHead(write_head(tmp_path / "h.json", lam=0.0), CLASSES)
        image = np.array([0.3, 0, 2.0, 1.0, 0.8, 0, 0])
        assert np.allclose(head.fuse(image, np.array([1.0, 0, 0, 0])), np.exp(log_softmax(image)))

    def test_error_rejects_a_head_fitted_for_other_classes(self, tmp_path):
        with pytest.raises(ValueError):
            SymptomHead(write_head(tmp_path / "h.json"), CLASSES[::-1])


class TestCleanText:
    @pytest.mark.parametrize("raw", [None, "", "   ", "\n\t"])
    def test_edge_no_text(self, raw):
        assert clean_text(raw) is None

    def test_success_collapses_whitespace_and_caps_length(self):
        assert clean_text("  itchy \n red   patch ") == "itchy red patch"
        assert len(clean_text("x" * (MAX_TEXT_CHARS + 50))) == MAX_TEXT_CHARS


class TestPredictWithSymptomText:
    LOGITS = [0, 0, 0, 3.0, 2.6, 0, 0, -50.0]  # Eczema first, Tinea second; not-a-lesion off

    @pytest.fixture
    def fused_server(self, monkeypatch, tmp_path):
        import server
        encoder = FakeEncoder()
        monkeypatch.setattr(server, "student", FakeStudent(self.LOGITS))
        monkeypatch.setattr(server, "HAS_NOT_LESION_CLASS", True)
        monkeypatch.setattr(server, "text_encoder", encoder)
        monkeypatch.setattr(server, "symptom_head", SymptomHead(write_head(tmp_path / "h.json"), CLASSES))
        return encoder

    def post(self, client, png_bytes, text=None):
        data = {"symptom_text": text} if text is not None else None
        return client.post("/predict", files={"image": ("x.png", png_bytes, "image/png")}, data=data)

    def test_success_text_changes_the_result_and_keeps_the_photo_only_one(self, client, png_bytes, fused_server):
        body = self.post(client, png_bytes, "جانگھوں میں کھجلی والا داد ہے").json()
        assert fused_server.seen == ["جانگھوں میں کھجلی والا داد ہے"]
        assert body["text_used"] is True
        assert body["top_condition"] == "Tinea"
        assert body["image_only"]["top_condition"] == "Eczema"
        assert body["heatmap_condition"] == "Eczema"
        assert abs(sum(body["all_scores"].values()) - 1) < 0.01
        assert body["telemetry"]["text_encode_ms"] >= 0

    @pytest.mark.parametrize("text", [None, "", "   "])
    def test_success_no_text_is_the_photo_only_response(self, client, png_bytes, fused_server, text):
        body = self.post(client, png_bytes, text).json()
        assert fused_server.seen == []
        assert body["text_used"] is False
        assert "image_only" not in body
        assert body["top_condition"] == "Eczema"

    def test_success_text_ignored_when_fusion_is_off(self, client, png_bytes, monkeypatch):
        import server
        monkeypatch.setattr(server, "student", FakeStudent(self.LOGITS))
        monkeypatch.setattr(server, "symptom_head", None)
        body = self.post(client, png_bytes, "itchy ring").json()
        assert body["text_used"] is False
        assert body["top_condition"] == "Eczema"

    def test_guard_text_cannot_rescue_a_non_lesion_photo(self, client, png_bytes, monkeypatch, fused_server):
        import server
        monkeypatch.setattr(server, "student", FakeStudent([0, 0, 0, 0, 0, 0, 0, 50.0]))
        res = self.post(client, png_bytes, "itchy ring in my groin")
        assert res.status_code == 400
        assert res.json()["code"] == "NOT_A_LESION"
        assert fused_server.seen == []


REAL_ENCODER = os.path.join(os.path.dirname(__file__), "..", "models", "text", "embeddinggemma-2-en-ur")
REAL_HEAD = os.path.join(os.path.dirname(__file__), "..", "models", "text", "symptom_head_v1.json")


DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data", "symptom_text")


@pytest.mark.skipif(not (os.path.exists(os.path.join(REAL_ENCODER, "model_quantized.onnx"))
                         and os.path.exists(REAL_HEAD) and os.path.isdir(DATA)),
                    reason="text encoder not built (build_text_encoder.py)")
class TestRealHead:
    def test_success_text_alone_beats_chance_on_the_handwritten_sentences(self):
        """With an undecided photo the text alone decides. Measured when exported: 28.6 % of the 56 Urdu and 44.6 % of
        the 56 English handwritten sentences (chance 14.3 %); it is a nudge on top of the photo, not a classifier."""
        import csv
        from text_encoder import TextEncoder
        enc = TextEncoder(REAL_ENCODER)
        head = SymptomHead(REAL_HEAD, CLASSES)
        rows = [r for r in csv.DictReader(open(os.path.join(DATA, "urdu_symptoms_v0.tsv"), encoding="utf-8"),
                                          delimiter="	") if r["set"] == "test"]
        rows += list(csv.DictReader(open(os.path.join(DATA, "english_handwritten_v0.tsv"), encoding="utf-8"),
                                    delimiter="	"))
        emb = enc.encode([r["text"] for r in rows])
        right = [CLASSES[int(np.argmax(head.weight @ e + head.bias))] == r["condition"] for r, e in zip(rows, emb)]
        assert len(rows) == 112
        assert np.mean(right) > 0.3
