"""Minimal XLSX reader without pandas/openpyxl dependencies."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
from zipfile import ZipFile
import xml.etree.ElementTree as ET


NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "rel": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "pkgrel": "http://schemas.openxmlformats.org/package/2006/relationships",
}


def _col_to_index(cell_ref: str) -> int:
    letters = []
    for ch in cell_ref:
        if ch.isalpha():
            letters.append(ch.upper())
        else:
            break
    index = 0
    for ch in letters:
        index = index * 26 + (ord(ch) - ord("A") + 1)
    return max(index - 1, 0)


def _shared_strings(zf: ZipFile) -> List[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []

    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    values: List[str] = []
    for item in root.findall("main:si", NS):
        text = "".join(node.text or "" for node in item.findall(".//main:t", NS))
        values.append(text)
    return values


def _sheet_targets(zf: ZipFile) -> Dict[str, str]:
    workbook = ET.fromstring(zf.read("xl/workbook.xml"))
    rel_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    rels = {
        rel.attrib["Id"]: rel.attrib["Target"]
        for rel in rel_root.findall("pkgrel:Relationship", NS)
    }
    sheets: Dict[str, str] = {}
    for sheet in workbook.find("main:sheets", NS):
        name = sheet.attrib["name"]
        rel_id = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        sheets[name] = rels[rel_id]
    return sheets


def read_xlsx_rows(path: str | Path, sheet_name: Optional[str] = None) -> List[List[str]]:
    """Read an xlsx sheet into a list of dense rows."""

    with ZipFile(Path(path)) as zf:
        shared = _shared_strings(zf)
        targets = _sheet_targets(zf)
        if not targets:
            return []

        selected_sheet = sheet_name or next(iter(targets))
        target = targets[selected_sheet]
        xml_path = target if target.startswith("xl/") else f"xl/{target}"
        root = ET.fromstring(zf.read(xml_path))

        rows: List[List[str]] = []
        for row in root.findall(".//main:sheetData/main:row", NS):
            parsed: Dict[int, str] = {}
            max_index = -1
            for cell in row.findall("main:c", NS):
                cell_ref = cell.attrib.get("r", "A1")
                col_index = _col_to_index(cell_ref)
                max_index = max(max_index, col_index)
                value = ""
                cell_type = cell.attrib.get("t")
                if cell_type == "inlineStr":
                    node = cell.find("main:is/main:t", NS)
                    value = node.text if node is not None and node.text is not None else ""
                else:
                    node = cell.find("main:v", NS)
                    raw = node.text if node is not None and node.text is not None else ""
                    if cell_type == "s" and raw:
                        try:
                            value = shared[int(raw)]
                        except (ValueError, IndexError):
                            value = raw
                    elif cell_type == "b":
                        value = "1" if raw == "1" else "0"
                    else:
                        value = raw
                parsed[col_index] = value

            if max_index < 0:
                rows.append([])
                continue

            dense = [""] * (max_index + 1)
            for index, value in parsed.items():
                dense[index] = value
            rows.append(dense)

    return rows
