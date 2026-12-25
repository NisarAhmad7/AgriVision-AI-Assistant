import importlib
import sys
import types


class FakeResponse:
    content = "Mock plant disease explanation."


class FakeChatGroq:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def invoke(self, messages):
        self.messages = messages
        return FakeResponse()


def load_llm_module(monkeypatch):
    # Replace the provider class before importing the module so tests never call Groq.
    fake_provider = types.ModuleType("langchain_groq")
    fake_provider.ChatGroq = FakeChatGroq
    monkeypatch.setitem(sys.modules, "langchain_groq", fake_provider)

    sys.modules.pop("llm", None)
    module = importlib.import_module("llm")
    return module


def test_explain_disease_returns_llm_text(monkeypatch):
    module = load_llm_module(monkeypatch)

    result = module.explain_disease(
        prediction="Tomato___Early_blight",
        user_input="What should I do?",
    )

    assert result == "Mock plant disease explanation."


def test_explain_disease_sends_prediction_and_question(monkeypatch):
    module = load_llm_module(monkeypatch)
    captured = {}

    class CapturingLLM:
        def invoke(self, messages):
            captured["messages"] = messages
            return FakeResponse()

    module.llm = CapturingLLM()
    module.explain_disease("Apple___healthy", "Is my plant healthy?")

    message_text = str(captured["messages"])
    assert "Apple___healthy" in message_text
    assert "Is my plant healthy?" in message_text
