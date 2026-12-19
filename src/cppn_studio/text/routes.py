"""The fonts over HTTP, for the UI: the list, each face's metrics, and its file to load with FontFace.

    GET /api/fonts                  [{id, family, style, weight, italic}], sorted by family
    GET /api/fonts/{id}/metrics     see text/metrics.py
    GET /api/fonts/{id}/file        the face as a font file (one face cut out of a collection)
"""

from __future__ import annotations

import asyncio
import io
import threading
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response

from .fonts import default_index
from .metrics import font_metrics

_TYPES = {".ttf": "font/ttf", ".otf": "font/otf"}


@lru_cache(maxsize=8)
def _single_face(path: str, index: int) -> bytes:
    from fontTools.ttLib import TTCollection

    out = io.BytesIO()
    TTCollection(path, lazy=False).fonts[index].save(out)
    return out.getvalue()


def add_font_routes(app: FastAPI) -> None:
    # the first scan opens every font file: start it now, so the list is ready when the UI asks
    threading.Thread(target=lambda: default_index().scan(), name="font-scan", daemon=True).start()

    def face(face_id: str):
        return default_index().by_id(face_id)

    @app.get("/api/fonts")
    async def fonts():
        faces = await asyncio.to_thread(lambda: default_index().faces())
        return [f.as_dict() for f in faces]

    @app.get("/api/fonts/{face_id}/metrics")
    async def metrics(face_id: str):
        found = await asyncio.to_thread(face, face_id)
        if found is None:
            return JSONResponse({"message": "no such font"}, status_code=404)
        return await asyncio.to_thread(font_metrics, found)

    @app.get("/api/fonts/{face_id}/file")
    async def file(face_id: str):
        found = await asyncio.to_thread(face, face_id)
        if found is None:
            return JSONResponse({"message": "no such font"}, status_code=404)
        headers = {"Cache-Control": "max-age=86400"}
        suffix = Path(found.path).suffix.lower()
        if suffix in _TYPES:
            return FileResponse(found.path, media_type=_TYPES[suffix], headers=headers)
        data = await asyncio.to_thread(_single_face, found.path, found.index)
        return Response(data, media_type="font/ttf", headers=headers)
