from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def shown(at):
    return any("Your wine belongs to" in m.value for m in at.markdown)


def submit(at):
    next(b for b in at.button if "Find" in b.label).click().run()


def test_first_load_has_form_and_no_result():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert len(at.number_input) == 11
    assert len(at.button) == 1                       # only the submit button
    assert not shown(at)


def test_submit_shows_a_result():
    at = AppTest.from_file(APP, default_timeout=60).run()
    submit(at)
    assert not at.exception and shown(at)


def test_invalid_sulfur_dioxide_is_rejected():
    at = AppTest.from_file(APP, default_timeout=60).run()
    for box in at.number_input:
        if box.label.startswith("Free SO"):
            box.set_value(200.0)
        if box.label.startswith("Total SO"):
            box.set_value(50.0)
    submit(at)
    assert at.error and not shown(at)
