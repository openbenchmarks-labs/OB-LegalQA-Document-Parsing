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
