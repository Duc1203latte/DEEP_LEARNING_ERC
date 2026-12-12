"""scripts/evaluate_demo.py: WER and speaker agreement used to score the demo videos."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
evaluate_demo = pytest.importorskip("evaluate_demo")


def test_wer_counts_substitution_insertion_deletion():
    assert evaluate_demo.wer(["a", "b", "c"], ["a", "b", "c"]) == 0
    assert evaluate_demo.wer(["a", "b", "c"], ["a", "x", "c"]) == pytest.approx(1 / 3)
    assert evaluate_demo.wer(["a", "b"], ["a", "b", "c", "d"]) == pytest.approx(1.0)
    assert evaluate_demo.wer(["a", "b", "c", "d"], []) == 1.0


def test_words_ignore_case_and_punctuation():
    assert evaluate_demo.words("Oh, my God! I'm late.") == ["oh", "my", "god", "i'm", "late"]


def test_speaker_agreement_is_label_free_and_time_weighted():
    truth = [{"start": 0, "end": 2, "speaker": "Ross"}, {"start": 2, "end": 4, "speaker": "Rachel"}]
    swapped = [{"start": 0, "end": 2, "speaker": "S1"}, {"start": 2, "end": 4, "speaker": "S0"}]
    one = [{"start": 0, "end": 4, "speaker": "S0"}]
    assert evaluate_demo.speaker_agreement(truth, swapped) == pytest.approx(1.0)
    assert evaluate_demo.speaker_agreement(truth, one) == pytest.approx(0.5)
    assert evaluate_demo.speaker_agreement(truth, []) == 0.0
