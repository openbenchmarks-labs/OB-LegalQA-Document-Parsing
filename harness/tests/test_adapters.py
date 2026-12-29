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


def test_pdfcraft_requires_api_key(tmp_path, monkeypatch):
    from harness.adapters import pdfcraft

    monkeypatch.setattr("harness.llm_client.load_environment", lambda: None)
    monkeypatch.delenv("PDF_CRAFT_API_KEY", raising=False)
    monkeypatch.delenv("PDFCRAFT_API_KEY", raising=False)
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    try:
        pdfcraft.parse(pdf, {"base_url": "https://api.pdfcraft.ai/v1/pcc-api", "refinement": "disabled"})
    except RuntimeError as exc:
        assert "PDF_CRAFT_API_KEY" in str(exc)
    else:
        raise AssertionError("expected RuntimeError without PDF_CRAFT_API_KEY")


def test_pdfcraft_parses_markdown_zip_and_redacts_auth(tmp_path, monkeypatch):
    import io
    import zipfile
    import httpx
    from harness.adapters import pdfcraft

    monkeypatch.setattr("harness.llm_client.load_environment", lambda: None)
    monkeypatch.setenv("PDF_CRAFT_API_KEY", "pc_test_secret")
    monkeypatch.setattr(pdfcraft.time, "sleep", lambda _: None)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("result.md", "# Clause 1\n\nSurviving ~~deleted~~ text.")
        zf.writestr("assets/img.png", b"png")
    zip_bytes = buf.getvalue()

    seen_storage_auth = []
    poll_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "POST" and url.endswith("/transforms"):
            assert request.headers["Authorization"] == "Bearer pc_test_secret"
            return httpx.Response(201, json={"uuid": "11111111-1111-1111-1111-111111111111", "status": "waiting_for_upload"})
        if request.method == "GET" and url.endswith("/upload-urls"):
            return httpx.Response(200, json={"put_url": "https://storage.example/upload.pdf", "headers": {"Content-Type": "application/pdf"}})
        if request.method == "PUT" and url == "https://storage.example/upload.pdf":
            seen_storage_auth.append(request.headers.get("Authorization"))
            return httpx.Response(200)
        if request.method == "POST" and url.endswith("/launch"):
            return httpx.Response(202, json={"uuid": "11111111-1111-1111-1111-111111111111", "status": "running"})
        if request.method == "GET" and url.endswith("/transforms/11111111-1111-1111-1111-111111111111"):
            poll_calls["n"] += 1
            if poll_calls["n"] == 1:
                return httpx.Response(200, json={"status": "running"})
            return httpx.Response(200, json={"status": "succeeded", "statistics": {"processed_pages": 12}})
        if request.method == "GET" and url.endswith("/download-urls"):
            return httpx.Response(200, json={"get_url": "https://storage.example/result.zip", "head_url": "https://storage.example/result.zip"})
        if request.method == "GET" and url == "https://storage.example/result.zip":
            seen_storage_auth.append(request.headers.get("Authorization"))
            return httpx.Response(200, content=zip_bytes)
        raise AssertionError(f"unexpected request: {request.method} {url}")

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(transport=transport, **kw))

    pdf = tmp_path / "contract.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    md, meta = pdfcraft.parse(
        pdf, {"base_url": "https://api.pdfcraft.ai/v1/pcc-api", "output_format": "markdown", "refinement": "disabled"},
    )
    assert "Surviving ~~deleted~~ text." in md
    assert meta["n_pages"] == 12
    assert meta["task_id"] == "11111111-1111-1111-1111-111111111111"
    assert seen_storage_auth == [None, None]
    assert meta["io"]["request"]["create"]["headers"]["Authorization"] == "<redacted>"
