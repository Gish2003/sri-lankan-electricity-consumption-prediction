import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs_with_defaults_and_shows_prediction():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "kWh" in at.metric[0].value
    assert not at.error


def test_more_acs_raise_prediction():
    at = AppTest.from_file(APP, default_timeout=60).run()
    base = float(at.metric[0].value.split()[0].replace(",", ""))
    ac = next(n for n in at.number_input if n.label == "Air conditioners")
    ac.set_value(3).run()
    assert not at.exception
    assert float(at.metric[0].value.split()[0].replace(",", "")) > base
