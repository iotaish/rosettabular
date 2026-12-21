"""MS-QDEFF DataMashup binary encoder/decoder and Excel customXml helpers.

Maintenance note (design policy 「格式は委譲、意味は自前」): this module is
deliberately self-maintained. As of 2026-12 no delegation target exposes a
clean library API for the MS-QDEFF container codec — pbix-mcp's mashup
handling lives in server-internal private functions tied to extracted work
directories, and pbi-tools is a Windows/C# tool. Should a library with a
stable encode/decode API appear, this module's public functions
(`decode_datamashup_bytes`, `encode_datamashup_bytes`, `extract_m_from_xlsx`,
`embed_m_into_xlsx`) are the seam to replace its internals with a delegation.
"""

from __future__ import annotations

import base64
import io
import re
import struct
import uuid
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path

from rosettabular.ir.diagnostics import ParseError, RosettabularError, make_diagnostic

_MASHUP_NS = "http://schemas.microsoft.com/DataMashup"
_CUSTOM_XML_NS = "http://schemas.openxmlformats.org/officeDocument/2006/customXml"
_REL_CUSTOM_XML = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/customXml"
_REL_CUSTOM_XML_PROPS = (
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/customXmlProps"
)
_CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
_RELS_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

_INNER_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="xml" ContentType="text/xml"/>'
    '<Default Extension="m" ContentType="application/x-ms-m"/>'
    "</Types>"
)
_INNER_PACKAGE_XML = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<Package xmlns:xsd="http://www.w3.org/2001/XMLSchema" '
    'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
    "<Version>2.120.0.0</Version>"
    "<MinVersion>2.21.0.0</MinVersion>"
    "<Culture>en-US</Culture>"
    "</Package>"
)
_PERMISSIONS_XML = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<PermissionList xmlns:xsd="http://www.w3.org/2001/XMLSchema" '
    'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
    "<CanEvaluateFuturePackages>false</CanEvaluateFuturePackages>"
    "<FirewallEnabled>true</FirewallEnabled>"
    "</PermissionList>"
)
_MINIMAL_METADATA_XML = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<LocalPackageMetadataFile xmlns:xsd="http://www.w3.org/2001/XMLSchema" '
    'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
    "<Items/>"
    "</LocalPackageMetadataFile>"
)


def encode_datamashup_bytes(m_code: str) -> bytes:
    """Encode Power Query M source code into an MS-QDEFF DataMashup binary stream."""
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as inner_z:
        inner_z.writestr("[Content_Types].xml", _INNER_CONTENT_TYPES.encode("utf-8"))
        inner_z.writestr("Config/Package.xml", _INNER_PACKAGE_XML.encode("utf-8"))
        inner_z.writestr("Formulas/Section1.m", m_code.encode("utf-8"))
    inner_zip_bytes = zip_buf.getvalue()

    perm_bytes = _PERMISSIONS_XML.encode("utf-8")
    meta_xml_bytes = _MINIMAL_METADATA_XML.encode("utf-8")
    # Metadata stream: version(4) + xml_len(4) + xml + bindings_len(4)
    meta_stream = struct.pack("<II", 0, len(meta_xml_bytes)) + meta_xml_bytes + struct.pack("<I", 0)

    return (
        struct.pack("<II", 0, len(inner_zip_bytes))
        + inner_zip_bytes
        + struct.pack("<I", len(perm_bytes))
        + perm_bytes
        + struct.pack("<I", len(meta_stream))
        + meta_stream
    )


def decode_datamashup_bytes(raw: bytes, *, source_name: str = "<datamashup>") -> str:
    """Decode an MS-QDEFF DataMashup binary stream and return ``Formulas/Section1.m``."""
    if len(raw) < 8:
        raise ParseError(
            make_diagnostic(
                "DATAMASHUP_INVALID_HEADER",
                f"DataMashup payload is too short ({len(raw)} bytes)",
                source=source_name,
                line=1,
                column=1,
            )
        )
    _version, pkg_len = struct.unpack("<II", raw[:8])
    if 8 + pkg_len > len(raw):
        raise ParseError(
            make_diagnostic(
                "DATAMASHUP_TRUNCATED",
                f"DataMashup inner package length {pkg_len} exceeds payload size {len(raw) - 8}",
                source=source_name,
                line=1,
                column=1,
            )
        )
    inner_bytes = raw[8 : 8 + pkg_len]
    try:
        with zipfile.ZipFile(io.BytesIO(inner_bytes), mode="r") as inner_z:
            if "Formulas/Section1.m" not in inner_z.namelist():
                raise ParseError(
                    make_diagnostic(
                        "DATAMASHUP_MISSING_SECTION",
                        "DataMashup archive does not contain Formulas/Section1.m",
                        source=source_name,
                        line=1,
                        column=1,
                    )
                )
            return inner_z.read("Formulas/Section1.m").decode("utf-8-sig")
    except zipfile.BadZipFile as exc:
        raise ParseError(
            make_diagnostic(
                "DATAMASHUP_BAD_ZIP",
                f"Invalid inner ZIP archive in DataMashup stream: {exc}",
                source=source_name,
                line=1,
                column=1,
            )
        ) from exc
    except (UnicodeDecodeError, zlib.error, KeyError) as exc:
        raise ParseError(
            make_diagnostic(
                "DATAMASHUP_DECODE_ERROR",
                f"Failed to decode DataMashup stream: {exc}",
                source=source_name,
                line=1,
                column=1,
            )
        ) from exc


def _find_mashup_item(zf: zipfile.ZipFile) -> tuple[str | None, str | None]:
    for name in sorted(zf.namelist()):
        if not (name.startswith("customXml/item") and name.endswith(".xml")):
            continue
        if name.startswith("customXml/itemProps"):
            continue
        try:
            root = ET.fromstring(zf.read(name))
        except ET.ParseError:
            continue
        for elem in root.iter():
            if (
                elem.tag in {f"{{{_MASHUP_NS}}}DataMashup", "DataMashup"}
                and elem.text
                and elem.text.strip()
            ):
                return (name, elem.text.strip())
    return (None, None)


def extract_m_from_xlsx(xlsx_path: Path | str) -> str | None:
    """Extract embedded Power Query M code from an Excel workbook, if present."""
    path = Path(xlsx_path)
    if not path.exists():
        raise RosettabularError(
            make_diagnostic(
                "IO_FILE_NOT_FOUND",
                f"Excel file not found: {path}",
                source=str(path),
                line=1,
                column=1,
            )
        )
    try:
        with zipfile.ZipFile(path, mode="r") as zf:
            item_name, b64_text = _find_mashup_item(zf)
    except (zipfile.BadZipFile, UnicodeDecodeError, zlib.error, KeyError, OSError) as exc:
        raise ParseError(
            make_diagnostic(
                "DATAMASHUP_BAD_ZIP",
                f"Failed to read DataMashup from '{path}': {exc}",
                source=str(path),
                line=1,
                column=1,
            )
        ) from exc
    if item_name is None or b64_text is None:
        return None
    try:
        raw = base64.b64decode(b64_text)
    except ValueError as exc:
        raise ParseError(
            make_diagnostic(
                "DATAMASHUP_INVALID_BASE64",
                f"Failed to decode Base64 DataMashup payload: {exc}",
                source=f"{path}:{item_name}",
                line=1,
                column=1,
            )
        ) from exc
    return decode_datamashup_bytes(raw, source_name=f"{path}:{item_name}")


def _build_mashup_xml(m_code: str) -> bytes:
    b64 = base64.b64encode(encode_datamashup_bytes(m_code)).decode("ascii")
    xml_text = (
        f'<?xml version="1.0" encoding="utf-8"?><DataMashup xmlns="{_MASHUP_NS}">{b64}</DataMashup>'
    )
    return xml_text.encode("utf-8")


def _build_item_props_xml() -> bytes:
    item_id = str(uuid.uuid4()).upper()
    xml_text = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<ds:datastoreItem ds:itemID="{{{item_id}}}" xmlns:ds="{_CUSTOM_XML_NS}">'
        "<ds:schemaRefs>"
        f'<ds:schemaRef ds:uri="{_MASHUP_NS}"/>'
        "</ds:schemaRefs>"
        "</ds:datastoreItem>"
    )
    return xml_text.encode("utf-8")


def _build_item_rels_xml(idx: int) -> bytes:
    xml_text = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{_RELS_NS}">'
        f'<Relationship Id="rId1" Type="{_REL_CUSTOM_XML_PROPS}" Target="itemProps{idx}.xml"/>'
        "</Relationships>"
    )
    return xml_text.encode("utf-8")


def _next_rid(rels_root: ET.Element) -> str:
    max_id = 0
    for child in rels_root:
        rid = child.attrib.get("Id", "")
        match = re.match(r"^rId(\d+)$", rid)
        if match is not None:
            max_id = max(max_id, int(match.group(1)))
    return f"rId{max_id + 1}"


def embed_m_into_xlsx(xlsx_path: Path | str, m_code: str) -> None:
    """Embed (or update) Power Query M code as a DataMashup customXml part in ``.xlsx``."""
    path = Path(xlsx_path)
    mashup_xml = _build_mashup_xml(m_code)

    try:
        with zipfile.ZipFile(path, mode="r") as src_z:
            entries = {name: src_z.read(name) for name in src_z.namelist()}
            existing_item, _ = _find_mashup_item(src_z)
    except (zipfile.BadZipFile, UnicodeDecodeError, zlib.error, KeyError, OSError) as exc:
        raise ParseError(
            make_diagnostic(
                "DATAMASHUP_BAD_ZIP",
                f"Failed to read Excel archive '{path}' for DataMashup embedding: {exc}",
                source=str(path),
                line=1,
                column=1,
            )
        ) from exc

    if existing_item is not None:
        entries[existing_item] = mashup_xml
    else:
        existing_indices: set[int] = set()
        for name in entries:
            m = re.match(r"^customXml/item(\d+)\.xml$", name)
            if m is not None:
                existing_indices.add(int(m.group(1)))
        idx = 1
        while idx in existing_indices:
            idx += 1

        item_path = f"customXml/item{idx}.xml"
        props_path = f"customXml/itemProps{idx}.xml"
        rels_path = f"customXml/_rels/item{idx}.xml.rels"

        entries[item_path] = mashup_xml
        entries[props_path] = _build_item_props_xml()
        entries[rels_path] = _build_item_rels_xml(idx)

        # Update xl/_rels/workbook.xml.rels
        wb_rels_key = "xl/_rels/workbook.xml.rels"
        ET.register_namespace("", _RELS_NS)
        if wb_rels_key in entries:
            wb_rels_root = ET.fromstring(entries[wb_rels_key])
        else:
            wb_rels_root = ET.Element(f"{{{_RELS_NS}}}Relationships")
        rel_elem = ET.SubElement(wb_rels_root, f"{{{_RELS_NS}}}Relationship")
        rel_elem.set("Id", _next_rid(wb_rels_root))
        rel_elem.set("Type", _REL_CUSTOM_XML)
        rel_elem.set("Target", f"../{item_path}")
        entries[wb_rels_key] = ET.tostring(wb_rels_root, encoding="utf-8", xml_declaration=True)

        # Update [Content_Types].xml
        ct_key = "[Content_Types].xml"
        ET.register_namespace("", _CT_NS)
        ct_root = ET.fromstring(entries[ct_key])
        existing_parts = {el.attrib.get("PartName") for el in ct_root}
        if f"/{item_path}" not in existing_parts:
            ov_item = ET.SubElement(ct_root, f"{{{_CT_NS}}}Override")
            ov_item.set("PartName", f"/{item_path}")
            ov_item.set("ContentType", "application/xml")
        if f"/{props_path}" not in existing_parts:
            ov_props = ET.SubElement(ct_root, f"{{{_CT_NS}}}Override")
            ov_props.set("PartName", f"/{props_path}")
            ov_props.set(
                "ContentType",
                "application/vnd.openxmlformats-officedocument.customXmlProperties+xml",
            )
        entries[ct_key] = ET.tostring(ct_root, encoding="utf-8", xml_declaration=True)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as out_z:
        for name, data in entries.items():
            out_z.writestr(name, data)
    path.write_bytes(buf.getvalue())
