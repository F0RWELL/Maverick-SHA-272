from __future__ import annotations


def nmea_checksum(body: str) -> str:
    value = 0
    for char in body:
        value ^= ord(char)
    return f"{value:02X}"


def wrap_nmea(body: str) -> str:
    return f"${body}*{nmea_checksum(body)}"


def seconds_to_nmea_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    total = int(seconds)
    millis = int(round((seconds - total) * 1000))
    hh = (total // 3600) % 24
    mm = (total % 3600) // 60
    ss = total % 60
    return f"{hh:02d}{mm:02d}{ss:02d}.{millis:03d}"


def generate_gpgga_radio(timestamp_s: float, radio_altitude_m: float) -> str:
    fields = [
        "GPGGA",
        seconds_to_nmea_time(timestamp_s),
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        f"{radio_altitude_m:.1f}",
        "M",
        "46.9",
        "M",
        "",
        "",
    ]
    return wrap_nmea(",".join(fields))
