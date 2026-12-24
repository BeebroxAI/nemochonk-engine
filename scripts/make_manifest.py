#!/usr/bin/env python3
"""Write a tab-separated safetensors manifest for the native runtime."""

import json
from pathlib import Path
import struct
import sys

source = Path(sys.argv[1])
destination = Path(sys.argv[2])
with source.open("rb") as input_file:
    header_size = struct.unpack("<Q", input_file.read(8))[0]
    header = json.loads(input_file.read(header_size))
with destination.open("w") as output:
    for name, item in sorted(header.items()):
        if name == "__metadata__":
            continue
        start, end = item["data_offsets"]
        shape = "x".join(str(value) for value in item["shape"])
        output.write(f"{name}\t{8 + header_size + start}\t{end - start}\t{item['dtype']}\t{shape}\n")
