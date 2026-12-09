from datetime import datetime

from yumemi.data.processing.normalize import Normalize
from yumemi.data.records import ChatMessage, Document, Role


def doc(text: str) -> Document:
    return Document(id="d", text=text, source="test")


def test_preserves_user_style():
    record = doc("NGL soooo 😭 xd")
    assert Normalize()(record) is record


def test_cleans_whitespace_and_control_chars():
    result = Normalize()(doc("  Ab\r\ncd\x00e\x07\tF\r\n\r\n\r\n\n\nG\rh  "))
    assert result is not None
    assert result.text == "Ab\ncde\tF\n\nG\nh"


def test_applies_nfc():
    result = Normalize()(doc("caf" + "é"))
    assert result is not None
    assert result.text == "café"


def test_works_on_chat_messages():
    message = ChatMessage(id="m", session_id="s", timestamp=datetime(2026, 1, 1), author="me", role=Role.USER,
                          text=" hej\r\n", source="test")
    result = Normalize()(message)
    assert isinstance(result, ChatMessage)
    assert result.text == "hej"
    assert result.session_id == "s"


def test_drops_empty_text(counters):
    assert Normalize()(doc(" \x00\n\n ")) is None
    assert counters()["step.normalize.reason.empty"] == 1
