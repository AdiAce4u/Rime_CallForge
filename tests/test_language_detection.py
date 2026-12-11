from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.text_utils import detect_language_from_text  # noqa: E402


def test_detect_language_explicit_phrases():
    assert detect_language_from_text("I need a hotel in Goa") == "eng"
    assert detect_language_from_text("I need a hotel in Goa", default_language="spa") == "eng"
    assert detect_language_from_text("Quiero un hotel en Madrid") == "spa"
    assert detect_language_from_text("Quiero un hotel en Madrid", default_language="eng") == "spa"
    assert detect_language_from_text("मुझे गोवा में होटल चाहिए") == "hin"
    assert detect_language_from_text("मुझे गोवा में होटल चाहिए", default_language="eng") == "hin"


def test_detect_language_preserves_session_on_neutral_or_loanwords():
    # Neutral city name after English turn stays English
    assert detect_language_from_text("Goa", default_language="eng") == "eng"
    assert detect_language_from_text("Goa", default_language="hin") == "hin"
    assert detect_language_from_text("Goa", default_language="spa") == "spa"

    # Ambiguous loanwords alone keep the session's current language
    for word in ("hotel", "taxi", "cab", "ok"):
        assert detect_language_from_text(word, default_language="eng") == "eng"
        assert detect_language_from_text(word, default_language="hin") == "hin"
        assert detect_language_from_text(word, default_language="spa") == "spa"


def test_detect_language_requires_margin_to_switch_and_handles_strong_signals():
    # Single weak indicator hit should not flip an active session language
    assert detect_language_from_text("gracias", default_language="eng") == "eng"
    assert detect_language_from_text("thanks", default_language="spa") == "spa"
    assert detect_language_from_text("namaste", default_language="eng") == "eng"

    # Strong signals: Devanagari -> hin, Spanish diacritics / ¿¡ -> spa
    assert detect_language_from_text("कल", default_language="eng") == "hin"
    assert detect_language_from_text("mañana", default_language="eng") == "spa"
    assert detect_language_from_text("Sí", default_language="eng") == "spa"
    assert detect_language_from_text("¿Hola?", default_language="eng") == "spa"


def test_conversation_state_preserves_language_on_neutral_followup():
    from backend.conversation_state import ConversationState

    st_es = ConversationState(session_id="lang_sess_es")
    st_es.extract_and_update("Quiero un hotel en Madrid")
    assert st_es.language == "spa"
    st_es.extract_and_update("hotel")
    assert st_es.language == "spa"

    st_en = ConversationState(session_id="lang_sess_en")
    st_en.extract_and_update("I need a hotel in Goa")
    assert st_en.language == "eng"
    st_en.extract_and_update("Goa")
    assert st_en.language == "eng"


def test_fresh_session_hinglish_and_mid_session_switch():
    from backend.conversation_state import ConversationState, Session

    # (a) Fresh session (no history): margin >= 1 switches even on 1-2 Spanish hits
    fresh_sess = Session(session_id="fresh_es")
    assert len(fresh_sess.history) == 0
    assert detect_language_from_text("Quiero un taxi", default_language=fresh_sess.state.language, min_margin=1) == "spa"
    fresh_sess.state.extract_and_update("Quiero un taxi")
    assert fresh_sess.state.language == "spa"

    fresh_single = ConversationState(session_id="fresh_single_hit")
    fresh_single.extract_and_update("Hola")
    assert fresh_single.language == "spa"

    # (b) Hinglish -> hin
    assert detect_language_from_text("mujhe Goa mein hotel chahiye") == "hin"
    hi_sess = ConversationState(session_id="hinglish_sess")
    hi_sess.extract_and_update("mujhe Goa mein hotel chahiye")
    assert hi_sess.language == "hin"

    # (c) English session + full Spanish sentence with 3+ indicator hits -> switches to spa
    en_to_es = ConversationState(session_id="en_to_es")
    en_to_es.extract_and_update("I need a hotel in Goa")
    assert en_to_es.language == "eng"
    en_to_es.extract_and_update("Quiero reservar un hotel en Madrid")
    assert en_to_es.language == "spa"
