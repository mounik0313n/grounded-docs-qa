"""FastAPI app: upload documents, ask questions, serve the single-page UI."""

from __future__ import annotations

from importlib.resources import files as resource_files
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from .config import Settings
from .ingest import SUPPORTED_EXTENSIONS, IngestError, chunk_document, extension_of
from .observability import RequestLog
from .providers import Provider, get_provider
from .qa import InvalidQuestion, QAService
from .store import DocumentStore

READ_BLOCK = 1024 * 1024
MAX_FILES_PER_REQUEST = 10


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=10)


def create_app(settings: Settings | None = None, provider: Provider | None = None) -> FastAPI:
    settings = settings or Settings()
    store = DocumentStore(Path(settings.data_dir))
    provider = provider or get_provider(settings)
    qa = QAService(store, provider, settings, RequestLog(settings.log_dir))

    app = FastAPI(
        title="grounded-docs-qa",
        version="0.1.0",
        description="Upload documents, ask questions, get answers with citations.",
    )
    app.state.settings = settings
    app.state.store = store
    app.state.qa = qa

    @app.middleware("http")
    async def reject_oversized_bodies(request: Request, call_next):
        # Cheap early check before the multipart parser spools the body. The per-file cap is
        # enforced again while reading each upload.
        limit = settings.max_upload_bytes * MAX_FILES_PER_REQUEST + READ_BLOCK
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > limit:
            return JSONResponse({"detail": "Request body too large."}, status_code=413)
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return (resource_files("grounded_qa") / "static" / "index.html").read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "provider": provider.name,
            "model": getattr(provider, "model", None),
            "documents": len(store.documents()),
            "chunks": store.chunk_count,
        }

    @app.get("/api/documents")
    def list_documents() -> dict:
        return {"documents": store.documents()}

    @app.post("/api/documents", status_code=201)
    async def upload_documents(files: list[UploadFile] = File(...)) -> dict:  # noqa: B008
        if len(files) > MAX_FILES_PER_REQUEST:
            raise HTTPException(413, f"Upload at most {MAX_FILES_PER_REQUEST} files at a time.")
        ingested, errors = [], []
        for upload in files:
            name = upload.filename or "upload"
            if extension_of(name) not in SUPPORTED_EXTENSIONS:
                errors.append({"file": name, "error": f"Unsupported type '{extension_of(name)}'."})
                continue
            content = await _read_capped(upload, settings.max_upload_bytes)
            if content is None:
                raise HTTPException(
                    status_code=413,
                    detail=f"'{name}' is larger than {settings.max_upload_mb:g} MB.",
                )
            try:
                chunks = chunk_document(name, content, settings.chunk_size, settings.chunk_overlap)
            except IngestError as exc:
                errors.append({"file": name, "error": str(exc)})
                continue
            store.add(chunks)
            ingested.append({"doc_id": chunks[0].doc_id, "source": name, "chunks": len(chunks)})
        if not ingested and errors:
            raise HTTPException(status_code=415, detail=errors)
        return {"ingested": ingested, "errors": errors}

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict:
        if not store.remove(doc_id):
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": doc_id}

    @app.post("/api/ask")
    def ask(request: AskRequest) -> dict:
        try:
            return qa.ask(request.question, request.top_k).to_dict()
        except InvalidQuestion as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


async def _read_capped(upload: UploadFile, limit: int) -> bytes | None:
    """Read an upload in blocks; return None as soon as it exceeds the limit."""
    buffer = bytearray()
    while block := await upload.read(READ_BLOCK):
        buffer.extend(block)
        if len(buffer) > limit:
            return None
    return bytes(buffer)
