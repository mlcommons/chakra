"""Print the lowest protobuf that the installed mlc-chakra allows: the ">=X.Y.Z" in its metadata."""

import re
import sys
from importlib.metadata import requires


def protobuf_floor(requirements: list[str]) -> str:
    """Return X.Y.Z from the protobuf requirement. A bound like ">=6.31" fails: pip would install 6.31.0."""
    for requirement in requirements:
        if re.match(r"protobuf(?![\w.-])", requirement):
            found = re.search(r">=\s*(\d+\.\d+\.\d+)(?![.\d])", requirement)
            if found:
                return found.group(1)
            raise ValueError(f"the protobuf requirement has no lower bound written as >=X.Y.Z: {requirement}")
    raise ValueError("mlc-chakra does not require protobuf")


if __name__ == "__main__":
    try:
        print(protobuf_floor(requires("mlc-chakra") or []))
    except ValueError as error:
        sys.exit(f"protobuf_floor: {error}")
