import os
import re


_META_RE = re.compile(
    r"lat([-+]?\d+(?:\.\d+)?)_"
    r"lon([-+]?\d+(?:\.\d+)?)_"
    r"angle([-+]?\d+(?:\.\d+)?)_"
    r"height([-+]?\d+(?:\.\d+)?)_"
    r"azimut([-+]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def parse_metadata_from_filename(path):

    name = os.path.basename(path)

    match = _META_RE.search(name)

    if not match:
        return None

    return {
        "lat": float(match.group(1)),
        "lon": float(match.group(2)),
        "angle": float(match.group(3)),
        "height": float(match.group(4)),
        "azimut": float(match.group(5)),
    }