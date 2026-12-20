"""Minimal reader for VTK XML unstructured-grid files (``.vtu``) written by VTK with appended
data (raw or base64), optional zlib compression and UInt32/UInt64 headers.

Used to read external reference results (e.g. OpenGeoSys benchmark outputs) without a VTK
dependency. Only point/cell data arrays and points are returned; the connectivity is returned
as flat arrays.
"""

from __future__ import annotations

import base64
import re
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import Any

import numpy as np

_TYPES = {
    "Int8": np.int8,
    "UInt8": np.uint8,
    "Int16": np.int16,
    "UInt16": np.uint16,
    "Int32": np.int32,
    "UInt32": np.uint32,
    "Int64": np.int64,
    "UInt64": np.uint64,
    "Float32": np.float32,
    "Float64": np.float64,
}


def _decode(
    blob: bytes, offset: int, encoding: str, compressed: bool, header: Any, dtype: Any
) -> np.ndarray:
    hsize = np.dtype(header).itemsize
    if encoding == "raw":
        pos = offset
        if compressed:
            nb = int(np.frombuffer(blob, header, 1, pos)[0])
            hdr = np.frombuffer(blob, header, 3 + nb, pos)
            pos += hsize * (3 + nb)
            parts = []
            for size in hdr[3:]:
                parts.append(zlib.decompress(blob[pos : pos + int(size)]))
                pos += int(size)
            return np.frombuffer(b"".join(parts), dtype)
        n = int(np.frombuffer(blob, header, 1, pos)[0])
        return np.frombuffer(blob, dtype, n // np.dtype(dtype).itemsize, pos + hsize)
    # base64: the header and the data are encoded separately
    text = blob[offset:]
    if compressed:
        first = base64.b64decode(text[: 4 * ((3 * hsize + 2) // 3)])
        nb = int(np.frombuffer(first[:hsize], header)[0])
        hlen = hsize * (3 + nb)
        hchars = 4 * ((hlen + 2) // 3)
        hdr = np.frombuffer(base64.b64decode(text[:hchars])[:hlen], header)
        total = int(hdr[3:].sum())
        dchars = 4 * ((total + 2) // 3)
        data = base64.b64decode(text[hchars : hchars + dchars])
        parts, pos = [], 0
        for size in hdr[3:]:
            parts.append(zlib.decompress(data[pos : pos + int(size)]))
            pos += int(size)
        return np.frombuffer(b"".join(parts), dtype)
    first = base64.b64decode(text[: 4 * ((hsize + 2) // 3)])
    n = int(np.frombuffer(first[:hsize], header)[0])
    chars = 4 * ((hsize + n + 2) // 3)
    raw = base64.b64decode(text[:chars])
    return np.frombuffer(raw[hsize : hsize + n], dtype)


def read_vtu(path: Path | str) -> dict[str, Any]:
    """Read a ``.vtu`` file.

    Returns a dictionary with ``points`` (n × 3), ``point_data`` and ``cell_data``
    (name → array, reshaped to (n, components) when there is more than one component),
    ``connectivity``, ``offsets`` and ``types``.
    """
    raw = Path(path).read_bytes()
    marker = raw.find(b"<AppendedData")
    if marker < 0:
        raise ValueError("only appended-data VTU files are supported")
    start = raw.index(b"_", raw.index(b">", marker)) + 1
    end = raw.rfind(b"</AppendedData>")
    blob = raw[start:end].rstrip()
    head = raw[:marker].decode("latin-1") + "</VTKFile>"
    head = re.sub(r"<\?xml[^>]*\?>", "", head)
    root = ET.fromstring(head)
    compressed = root.get("compressor") is not None
    if compressed and "ZLib" not in str(root.get("compressor")):
        raise ValueError(f"unsupported compressor {root.get('compressor')}")
    header = np.uint64 if root.get("header_type", "UInt32") == "UInt64" else np.uint32
    if root.get("byte_order", "LittleEndian") != "LittleEndian":
        raise ValueError("big-endian files are not supported")
    encoding = raw[marker : raw.index(b">", marker)].decode()
    enc = "base64" if 'encoding="base64"' in encoding else "raw"

    def arrays(node: Any) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        if node is None:
            return out
        for da in node.findall("DataArray"):
            dtype = _TYPES[str(da.get("type"))]
            a = _decode(blob, int(str(da.get("offset"))), enc, compressed, header, dtype)
            nc = int(da.get("NumberOfComponents", "1"))
            out[str(da.get("Name"))] = a.reshape(-1, nc) if nc > 1 else a.copy()
        return out

    piece = root.find("UnstructuredGrid/Piece")
    if piece is None:
        raise ValueError("no Piece element")
    pts = arrays(piece.find("Points"))
    cells = arrays(piece.find("Cells"))
    return {
        "points": next(iter(pts.values())),
        "point_data": arrays(piece.find("PointData")),
        "cell_data": arrays(piece.find("CellData")),
        "connectivity": cells.get("connectivity"),
        "offsets": cells.get("offsets"),
        "types": cells.get("types"),
    }
