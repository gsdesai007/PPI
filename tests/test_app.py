"""Click through the Streamlit app headlessly (no browser): every page and path must render without an exception."""
import json
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
HOME, PREDICT, RESULTS, VISUAL, PERF, SHAP, HISTORY = (
    "Home Dashboard", "PPI Prediction", "Prediction Results", "Visualization",
    "Model Performance", "SHAP Explainability", "Prediction History")
PAGES = [HOME, PREDICT, RESULTS, VISUAL, PERF, SHAP, HISTORY]
HIST = ROOT / "results" / "prediction_history.json"


@pytest.fixture(autouse=True)
def keep_the_users_history():
    """Running a prediction appends to results/prediction_history.json, so put the real file back afterwards."""
    saved = HIST.read_bytes() if HIST.exists() else None
    HIST.unlink(missing_ok=True)
    yield
    HIST.unlink(missing_ok=True)
    if saved is not None:
        HIST.write_bytes(saved)


def _need():
    for f in ("results/demo_test_probabilities.parquet", "results/demo_threshold_curve.csv",
              "results/demo_family_importance.json", "models/demo_model_S.json"):
        if not (ROOT / f).exists():
            pytest.skip(f"{f} missing - run src/demo_assets.py first")


def _fresh():
    _need()
    return AppTest.from_file(APP, default_timeout=180).run()


def _ok(at):
    assert not at.exception, [e.value for e in at.exception]


def _html(at, cls):
    """Every markdown block on the page that carries this class, joined."""
    return " ".join(m.value for m in at.markdown if cls in m.value)


def _summary(at):
    return _html(at, "is-meta") + " " + _html(at, "is-stat")


def _expected_3e1z_B():
    """What the results page must say for 3e1z_B at the saved default threshold (computed here, not hard-coded)."""
    import pandas as pd
    thr = json.loads((ROOT / "models" / "demo_model_S_meta.json").read_text(encoding="utf-8"))["threshold"]
    d = pd.read_parquet(ROOT / "results" / "demo_test_probabilities.parquet").query("protein_id == '3e1z_B'")
    flagged = d["prob"].to_numpy() >= thr
    return thr, int(flagged.sum()), int((flagged & (d["label"].to_numpy() == 1)).sum()), int(d["label"].sum())


def _run_3e1z_B(at):
    at.radio(key="page").set_value(PREDICT).run()
    at.button(key="predict").click().run()
    _ok(at)
    assert at.session_state["page"] == RESULTS
    return at


# ------------------------------------------------------------------------------------------------- the seven pages
@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page):
    at = _fresh()
    at.radio(key="page").set_value(page).run()
    _ok(at)
    assert at.session_state["page"] == page


@pytest.mark.parametrize("page", [RESULTS, VISUAL, SHAP])
def test_the_pages_that_need_a_run_say_so_and_offer_the_way_there(page):
    at = _fresh()
    at.radio(key="page").set_value(page).run()
    _ok(at)
    assert "Nothing to show yet" in _html(at, "is-ct")
    at.button(key="to_predict").click().run()
    _ok(at)
    assert at.session_state["page"] == PREDICT


def test_the_wordmark_and_the_start_button_move_between_pages():
    """Both copies of the wordmark (sidebar, and the corner one shown when the sidebar is collapsed) go home."""
    at = _fresh()
    at.button(key="start").click().run()
    _ok(at)
    assert at.session_state["page"] == PREDICT
    at.button(key="logo_corner").click().run()
    _ok(at)
    assert at.session_state["page"] == HOME
    at.radio(key="page").set_value(PERF).run()
    at.button(key="logo_home").click().run()
    _ok(at)
    assert at.session_state["page"] == HOME


# -------------------------------------------------------------------------------------------- predicting and results
def test_predict_opens_with_a_benchmark_protein_ready_to_run():
    at = _fresh()
    at.radio(key="page").set_value(PREDICT).run()
    _ok(at)
    assert at.selectbox(key="pid").value == "3e1z_B"
    assert at.text_area(key="seq_text").value.startswith(">3e1z_B")      # preloaded, so the page is never a blank box
    thr, _, _, _ = _expected_3e1z_B()
    assert at.slider(key="thr").value == pytest.approx(thr)


def test_running_a_benchmark_protein_shows_its_known_answer():
    at = _run_3e1z_B(_fresh())
    thr, n_flag, tp, n_true = _expected_3e1z_B()
    txt = _summary(at)
    assert "3e1z_B" in txt
    assert f"<b>{n_flag} <i>interface</i></b>" in txt                    # the classification tile
    assert f"found <b>{tp}</b> of the <b>{n_true}</b>" in txt


def test_the_confidence_tile_counts_the_strongest_calls():
    """'High confidence' is defined on the page as twice the cut-off - no second score is invented."""
    import pandas as pd
    at = _run_3e1z_B(_fresh())
    thr, n_flag, _, _ = _expected_3e1z_B()
    p = pd.read_parquet(ROOT / "results" / "demo_test_probabilities.parquet").query("protein_id == '3e1z_B'")["prob"]
    n_hi = int((p >= 2 * thr).sum())
    txt = _summary(at)
    assert f"<b>{n_hi} <i>high</i></b>" in txt and f"{n_flag - n_hi} moderate" in txt
    assert f"<b>{p.max():.2f}</b>" in txt                                 # the interaction-probability tile


def test_a_different_protein_survives_the_round_trip():
    """Regression: Streamlit drops the state of widgets it does not draw, so the choice used to reset on the results page."""
    at = _fresh()
    at.radio(key="page").set_value(PREDICT).run()
    at.selectbox(key="pid").select("2d5r_A").run()
    at.button(key="go_test").click().run()
    at.button(key="predict").click().run()
    _ok(at)
    assert "2d5r_A" in _summary(at)
    at.button(key="back").click().run()                                  # back to the form, then to another page and back
    at.radio(key="page").set_value(PERF).run()
    at.radio(key="page").set_value(PREDICT).run()
    _ok(at)
    assert at.selectbox(key="pid").value == "2d5r_A"


def test_the_threshold_changes_how_many_residues_are_classified_as_interface():
    at = _fresh()
    at.radio(key="page").set_value(PREDICT).run()
    at.slider(key="thr").set_value(0.50).run()
    at.button(key="predict").click().run()
    _ok(at)
    _, n_default, _, _ = _expected_3e1z_B()
    n_high = int(re.search(r"<b>(\d+) <i>interface</i></b>", _summary(at)).group(1))
    assert n_high < n_default


def test_the_example_button_fills_the_box():
    at = _fresh()
    at.radio(key="page").set_value(PREDICT).run()
    at.button(key="use_example").click().run()
    _ok(at)                                                    # regression: this button used to raise StreamlitAPIException
    assert at.text_area(key="seq_text").value.startswith(">ubiquitin")


def test_invalid_and_empty_input_give_clear_errors_and_stay_on_the_form():
    at = _fresh()
    at.radio(key="page").set_value(PREDICT).run()
    at.text_area(key="seq_text").set_value("").run()
    at.button(key="predict").click().run()
    assert any("Paste a sequence first" in e.value for e in at.error)
    at.text_area(key="seq_text").set_value("MKTAYIAKQRQISFVKSHFSRQXXZ").run()
    at.button(key="predict").click().run()
    assert any("not one of the 20 standard amino acids" in e.value and "X, Z" in e.value for e in at.error)
    assert at.session_state["page"] == PREDICT


def test_editing_a_loaded_benchmark_protein_makes_it_your_own_sequence():
    """Regression: the box starts with a benchmark protein, whose stored result must not be shown for edited text."""
    at = _fresh()
    at.radio(key="page").set_value(PREDICT).run()
    at.text_area(key="seq_text").set_value(">3e1z_B\nMKTAYIAKQRQISFVKSHFSRQXXZ").run()
    at.button(key="predict").click().run()
    _ok(at)
    assert at.session_state["page"] == PREDICT                 # scored, not looked up - so the letters are checked
    assert any("X, Z" in e.value for e in at.error)


# --------------------------------------------------------------------- visualization, performance, SHAP and history
def test_the_structure_page_draws_a_benchmark_protein():
    at = _run_3e1z_B(_fresh())
    at.radio(key="page").set_value(VISUAL).run()
    _ok(at)
    if not (ROOT / "results" / "demo_structures.json.gz").exists():
        pytest.skip("results/demo_structures.json.gz missing - run src/structure_assets.py first")
    assert "Crystal structure" in _html(at, "is-cs")
    assert "No 3D structure" not in _html(at, "is-ct")


def test_the_confusion_matrix_matches_the_held_out_file():
    import pandas as pd
    at = _fresh()
    at.radio(key="page").set_value(PERF).run()
    _ok(at)
    thr, _, _, _ = _expected_3e1z_B()
    d = pd.read_parquet(ROOT / "results" / "demo_test_probabilities.parquet")
    y, f = d["label"].to_numpy() == 1, d["prob"].to_numpy() >= thr
    cm = _html(at, "is-cm")
    for label, n in (("True positive", (y & f).sum()), ("False negative", (y & ~f).sum()),
                     ("False positive", (~y & f).sum()), ("True negative", (~y & ~f).sum())):
        assert f"<span>{label}</span><b>{int(n):,}</b>" in cm


def test_the_per_residue_explanation_adds_up_to_the_score():
    """The SHAP bars are exact: starting point + contributions, through the logistic, must give the residue's own score."""
    import pandas as pd
    at = _run_3e1z_B(_fresh())
    at.radio(key="page").set_value(SHAP).run()
    _ok(at)
    if not (ROOT / "data" / "processed" / "residues.parquet").exists():
        pytest.skip("data/processed missing - the per-residue explanation needs the cached embeddings")
    pos = at.selectbox(key="sel_pos").value
    p = pd.read_parquet(ROOT / "results" / "demo_test_probabilities.parquet").query("protein_id == '3e1z_B'")["prob"]
    strip = _html(at, "Starting point for every residue")
    assert f"a probability of <b>{float(p.iloc[pos - 1]):.2f}</b>" in strip
    bias, contrib, total = (float(x) for x in re.findall(r"<b>([+-]\d+\.\d\d)</b>", strip)[:3])
    assert bias + contrib == pytest.approx(total, abs=0.011)


def test_a_run_is_saved_to_the_history_and_can_be_opened_again():
    at = _run_3e1z_B(_fresh())
    at.radio(key="page").set_value(HISTORY).run()
    _ok(at)
    assert "3e1z_B" in _html(at, "is-tbl")
    assert json.loads(HIST.read_text(encoding="utf-8"))[0]["name"] == "3e1z_B"
    at.radio(key="page").set_value(HOME).run()                           # leave the results page, then come back via history
    at.button(key="to_hist").click().run()
    at.button(key="hopen").click().run()
    _ok(at)
    assert at.session_state["page"] == RESULTS
    _, n_flag, _, _ = _expected_3e1z_B()
    assert f"<b>{n_flag} <i>interface</i></b>" in _summary(at)


def test_clearing_the_history_empties_the_page():
    at = _run_3e1z_B(_fresh())
    at.radio(key="page").set_value(HISTORY).run()
    at.button(key="hclear").click().run()
    _ok(at)
    assert not HIST.exists()
    assert "No predictions saved yet" in _html(at, "is-cs")


def test_pasting_ubiquitin_scores_end_to_end():
    """Loads the real ESM-2 model (slow, ~30 s): parsing -> embedding -> model -> result."""
    at = _fresh()
    at.radio(key="page").set_value(PREDICT).run()
    at.button(key="use_example").click().run()
    at.button(key="predict").click().run()
    _ok(at)
    assert at.session_state["page"] == RESULTS
    assert "ubiquitin" in _summary(at) and "of 76 residues" in _summary(at)
