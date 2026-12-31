from harness.adapters.common import redact


def test_provider_exchange_redacts_secrets():
    assert redact({"Authorization": "secret", "x": "ok"}) == {
        "Authorization": "<redacted>", "x": "ok"
    }


def test_unstructured_key_header_is_redacted():
    assert redact({"unstructured-api-key": "secret", "Prefer": "wait=0"}) == {
        "unstructured-api-key": "<redacted>", "Prefer": "wait=0"
    }


def test_fable_load_bedrock_environment_has_no_external_import():
    from harness.adapters import fable

    fable._load_bedrock_environment()


def test_truemarkdown_sends_redline_opt_in(tmp_path, monkeypatch):
    import httpx

    from harness.adapters import truemarkdown

    sent = []

    def handler(request):
        sent.append(request.read())
        return httpx.Response(200, json={"markdown": "~~old~~ <u>new</u>"})

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client",
                        lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs))
    monkeypatch.setattr("harness.llm_client.load_environment", lambda: None)
    monkeypatch.setattr(truemarkdown, "page_count", lambda pdf: 1)
    monkeypatch.setenv("TRUEMARKDOWN_API_URL", "https://example.test")
    monkeypatch.setenv("TRUEMARKDOWN_API_KEY", "test")
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    truemarkdown.parse(pdf, {"mode": "fast", "redline": True})

    assert b'name="redline"\r\n\r\ntrue' in sent[0]


def test_truemarkdown_parse_requires_api_url_and_key(tmp_path, monkeypatch):
    from harness.adapters import truemarkdown

    # load_environment() would otherwise repopulate these from a local .env,
    # masking the missing-credentials error this test checks for.
    monkeypatch.setattr("harness.llm_client.load_environment", lambda: None)
    monkeypatch.delenv("TRUEMARKDOWN_API_URL", raising=False)
    monkeypatch.delenv("TRUEMARKDOWN_API_KEY", raising=False)
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    try:
        truemarkdown.parse(pdf, {"mode": "fast"})
    except RuntimeError as exc:
        assert "TRUEMARKDOWN_API_URL" in str(exc)
    else:
        raise AssertionError("expected RuntimeError without credentials")
