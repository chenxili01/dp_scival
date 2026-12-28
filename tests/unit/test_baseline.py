import json

import numpy as np
import pytest
from helpers import make_result

from scival import BaselineError, BaselineStore, InputError, ResultError, Status, TestResult


@pytest.fixture
def store(tmp_path):
    return BaselineStore(tmp_path / "baselines")


def test_round_trip(store):
    result = make_result(energy=0.1 + 0.2, environment={"python": "3"})
    path = store.save("water", result, [TestResult("gradient", Status.PASS, "ok")])
    assert store.load("water").to_dict() == result.to_dict()
    content = json.loads(path.read_text(encoding="utf-8"))
    assert content["schema_version"] == 1
    assert content["validated_by"][0]["validator"] == "gradient"


def test_never_overwrites(store):
    path = store.save("a", make_result())
    before = path.read_bytes()
    with pytest.raises(BaselineError, match="already exists"):
        store.save("a", make_result(energy=5))
    assert path.read_bytes() == before


def test_refuses_unvalidated_or_invalid_results(store):
    with pytest.raises(BaselineError, match="FAIL"):
        store.save("a", make_result(), [TestResult("v", Status.FAIL, "")])
    with pytest.raises(ResultError):
        store.save("a", make_result(energy=np.nan))
    assert not store.path("a").exists()


@pytest.mark.parametrize("name", ["", "../x", "a/b", ".hidden", None])
def test_invalid_names(store, name):
    with pytest.raises(InputError):
        store.save(name, make_result())


def test_missing(store):
    with pytest.raises(BaselineError, match="not found"):
        store.load("nothing")


def _edit(change):
    def apply(text):
        content = json.loads(text)
        change(content)
        return json.dumps(content)

    return apply


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda text: text[: len(text) // 2],
        lambda text: "",
        lambda text: "[]",
        _edit(lambda c: c.update(schema_version=99)),
        _edit(lambda c: c.pop("schema_version")),
        _edit(lambda c: c.pop("result")),
        _edit(lambda c: c.update(result=3)),
        _edit(lambda c: c["result"].pop("energy")),
        _edit(lambda c: c["result"].pop("energy_unit")),
        _edit(lambda c: c["result"].update(energy=float("nan"))),
        _edit(lambda c: c["result"].update(forces=[[0, 0, 0]])),
        _edit(lambda c: c["result"].update(surprise=1)),
        _edit(lambda c: c["result"]["input"].update(symbols=["O", "H"])),
    ],
)
def test_corrupted(store, corrupt):
    path = store.save("a", make_result())
    path.write_text(corrupt(path.read_text(encoding="utf-8")), encoding="utf-8")
    with pytest.raises(BaselineError):
        store.load("a")
