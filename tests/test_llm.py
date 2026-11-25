"""Provider routing for the search roles; no external API calls."""

from types import SimpleNamespace

from rrsi import llm


def test_openai_compatible_generate(monkeypatch):
    calls = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content='```json\n{"ok": true}\n```'))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    monkeypatch.setattr(llm, "_openai_client", lambda: client)
    monkeypatch.setenv("RRSI_SEARCH_MODEL", "openai/gpt-6.2-sol")

    result = llm.generate("task", system="instructions", model="claude-opus-4-8",
                          cache_prefix="stable", json_only=True)

    assert result == '{"ok": true}'
    assert calls == [{"model": "gpt-6.2-sol", "max_tokens": llm.MAX_TOKENS,
                      "messages": [
                          {"role": "system", "content": "instructions" + llm._JSON_SUFFIX},
                          {"role": "user", "content": "stable\n\ntask"},
                      ]}]
