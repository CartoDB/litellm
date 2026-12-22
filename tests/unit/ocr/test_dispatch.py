from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pytest

import litellm
from litellm.types.utils import CredentialItem

_VERTEX_OCR_REQUEST: Final = MappingProxyType(
    {
        "model": "vertex_ai/mistral-ocr-2505",
        "document": {"type": "document_url", "document_url": "https://example.invalid/doc.pdf"},
        "vertex_project": "sc-597314-project",
        "vertex_location": "us-central1",
        "api_base": "http://127.0.0.1:9",
    }
)
_EMPTY_VERTEX_CREDENTIALS: Final = (
    pytest.param({"vertex_credentials": {}}, "vertex_credentials", id="vertex_credentials_empty_object"),
    pytest.param({"vertex_credentials": ""}, "vertex_credentials", id="vertex_credentials_empty_string"),
    pytest.param({"vertex_ai_credentials": {}}, "vertex_ai_credentials", id="vertex_ai_credentials_empty_object"),
    pytest.param({"vertex_ai_credentials": ""}, "vertex_ai_credentials", id="vertex_ai_credentials_empty_string"),
    pytest.param({"vertex_credentials": " \n"}, "vertex_credentials", id="vertex_credentials_whitespace"),
)


@pytest.fixture
def ambient_google_credentials_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("VERTEXAI_CREDENTIALS", raising=False)
    monkeypatch.delenv("VERTEX_CREDENTIALS", raising=False)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "ambient-credentials.json"))


@pytest.mark.usefixtures("ambient_google_credentials_missing")
@pytest.mark.parametrize(("credentials", "empty_key"), _EMPTY_VERTEX_CREDENTIALS)
def test_vertex_ocr_with_explicitly_empty_credentials_fails_instead_of_using_ambient_credentials(
    credentials: Mapping[str, object], empty_key: str
) -> None:
    with pytest.raises(ValueError, match=f"The `{empty_key}` value is empty"):
        litellm.ocr(**_VERTEX_OCR_REQUEST, **credentials)


@pytest.mark.usefixtures("ambient_google_credentials_missing")
@pytest.mark.parametrize(("credentials", "empty_key"), _EMPTY_VERTEX_CREDENTIALS)
async def test_vertex_aocr_with_explicitly_empty_credentials_fails_instead_of_using_ambient_credentials(
    credentials: Mapping[str, object], empty_key: str
) -> None:
    with pytest.raises(ValueError, match=f"The `{empty_key}` value is empty"):
        await litellm.aocr(**_VERTEX_OCR_REQUEST, **credentials)


@pytest.mark.usefixtures("ambient_google_credentials_missing")
@pytest.mark.parametrize(("credentials", "empty_key"), _EMPTY_VERTEX_CREDENTIALS)
def test_vertex_ocr_with_empty_credentials_from_a_stored_credential_fails_instead_of_using_ambient_credentials(
    monkeypatch: pytest.MonkeyPatch, credentials: Mapping[str, object], empty_key: str
) -> None:
    stored: Final = CredentialItem(
        credential_name="stored-vertex", credential_values=dict(credentials), credential_info={}
    )
    monkeypatch.setattr(litellm, "credential_list", [stored])
    with pytest.raises(ValueError, match=f"The `{empty_key}` value is empty"):
        litellm.ocr(**_VERTEX_OCR_REQUEST, litellm_credential_name="stored-vertex")


@pytest.mark.usefixtures("ambient_google_credentials_missing")
def test_vertex_ocr_without_credentials_still_uses_ambient_credentials() -> None:
    with pytest.raises(litellm.APIConnectionError, match="Google credentials failed: No such file or directory"):
        litellm.ocr(**_VERTEX_OCR_REQUEST)
