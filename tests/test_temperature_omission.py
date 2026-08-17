from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.services import anthropic_llm_client


def test_omitting_temperature_preserves_anthropic_request_shape():
    client = MagicMock()
    client.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="ok")],
        usage=SimpleNamespace(input_tokens=1, output_tokens=1, cache_read_input_tokens=0),
        stop_reason="end_turn",
    )

    with patch.object(anthropic_llm_client, "_get_client", return_value=client), \
         patch.object(anthropic_llm_client, "resolve_model", return_value="model"):
        anthropic_llm_client.call_claude("system", "user", task="story_blueprint")

    assert client.messages.create.call_args.kwargs == {
        "model": "model",
        "max_tokens": 1024,
        "system": "system",
        "messages": [{"role": "user", "content": "user"}],
    }
