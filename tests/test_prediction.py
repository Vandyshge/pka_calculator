from pathlib import Path
from dataclasses import replace

import pytest

pytest.importorskip("rdkit")

from pka_calculator import Predictor
from pka_calculator.prediction.bundle import ModelBundle, ModelSpec, TargetModels
from pka_calculator.prediction.contracts import QCFeatures


class FixtureModel:
    def __init__(self, value):
        self.value = value

    def predict(self, smiles, qc=None):
        if qc:
            return [x.macro_energy_kcal_mol for x in qc]
        return [self.value + (len(s) if self.value else 0) for s in smiles]


class FixtureLoader:
    def load(self, spec):
        return FixtureModel(0 if spec.id == "compact" else 1)


class FixtureQC:
    protocol = "fixture"

    def __init__(self):
        self.calls = []
        self.fail = False

    def calculate(self, smiles, target, run_dir):
        self.calls.append((smiles, target, run_dir))
        return {s: "failed" if self.fail else QCFeatures(self.protocol, 4.2, 1, 1, 1)
                for s in smiles}


@pytest.fixture
def cascade(tmp_path):
    models = {
        target: TargetModels(
            tuple(ModelSpec(mid, "fixture", target, Path("unused"), "")
                  for mid in ("compact", "wide")),
            ModelSpec("hybrid", "fixture", target, Path("unused"), "", "fixture"),
            4.0,
        )
        for target in ("pka", "pkah")
    }
    qc = FixtureQC()
    return Predictor(ModelBundle("fixture", models), qc_provider=qc,
                     model_loader=FixtureLoader(), run_dir=tmp_path), qc


def test_auto_threshold_and_budget_preserve_order(cascade):
    predictor, qc = cascade
    result = predictor.predict_many(["CN", "O=C(O)C", "CC(O)=O"], target="pka", qc_budget=.5)
    assert [r.method for r in result] == ["ml", "hybrid", "hybrid"]
    assert result[1] == result[2]
    assert result[1].value == 4.2
    assert qc.calls[0][:2] == (["CC(=O)O"], "pka")
    assert predictor.predict("CN", target="pkah").method == "ml"
    assert predictor.predict("c1ccncc1", target="pkah").method == "hybrid"


def test_explicit_fallback_and_strict_qc(cascade):
    predictor, qc = cascade
    qc.fail = True
    result = predictor.predict("c1ccncc1", target="pkah")
    assert (result.method, result.reason, result.qc_error) == ("ml", "qc_fallback", "failed")
    with pytest.raises(RuntimeError, match="QC failed"):
        predictor.predict("c1ccncc1", target="pkah", strict=True)
    assert predictor.predict("c1ccncc1", target="pkah", mode="ml").qc_error is None


def test_protocol_mismatch_is_rejected_before_qc(cascade):
    predictor, qc = cascade
    qc.protocol = "different"
    with pytest.raises(ValueError, match="does not match"):
        predictor.predict("c1ccncc1", target="pkah")
    assert not qc.calls


def test_qc_replaces_one_member_of_ensemble(cascade):
    predictor, _ = cascade
    target_models = replace(predictor.bundle.targets["pka"], replaces="compact")
    predictor.bundle = ModelBundle("blend", {"pka": target_models})
    result = predictor.predict("CC(=O)O", target="pka", mode="hybrid")
    assert result.structural_value == 4.0
    assert result.value == pytest.approx((8 + 4.2) / 2)
    assert result.model_ids == ("wide", "hybrid")
