from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .nmea_generator import nmea_checksum


@dataclass(frozen=True)
class RadioAltimeterRecord:
    timestamp_s: float
    radio_altitude_m: float
    raw: str


def parse_nmea_time(value: str) -> float:
    if not value:
        return 0.0
    hh = int(value[0:2])
    mm = int(value[2:4])
    ss = float(value[4:])
    return hh * 3600.0 + mm * 60.0 + ss


def checksum_valid(line: str) -> bool:
    text = line.strip()
    if not text.startswith("$") or "*" not in text:
        return False
    body, checksum = text[1:].split("*", 1)
    return nmea_checksum(body).upper() == checksum[:2].upper()


def parse_nmea_line(line: str, strict_checksum: bool = False) -> RadioAltimeterRecord | None:
    text = line.strip()
    if not text or not text.startswith("$") or "*" not in text:
        return None
    if strict_checksum and not checksum_valid(text):
        return None

    body = text[1:].split("*", 1)[0]
    fields = body.split(",")
    if not fields or not fields[0].endswith("GGA"):
        return None
    if len(fields) <= 9:
        return None

    try:
        timestamp_s = parse_nmea_time(fields[1])
        radio_altitude_m = float(fields[9])
    except ValueError:
        return None

    return RadioAltimeterRecord(timestamp_s, radio_altitude_m, text)


def parse_nmea_lines(lines: list[str], strict_checksum: bool = False) -> list[RadioAltimeterRecord]:
    records: list[RadioAltimeterRecord] = []
    for line in lines:
        record = parse_nmea_line(line, strict_checksum=strict_checksum)
        if record is not None:
            records.append(record)
    return records


def load_nmea_file(path: Path, strict_checksum: bool = False) -> list[RadioAltimeterRecord]:
    with path.open("r", encoding="utf-8-sig") as fh:
        return parse_nmea_lines(fh.readlines(), strict_checksum=strict_checksum)
