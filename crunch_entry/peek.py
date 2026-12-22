"""Describe the downloaded data files without printing their contents at length."""
import os
import sys

import pyarrow.parquet as pq

directory = sys.argv[1]
for name in sorted(os.listdir(directory)):
    path = os.path.join(directory, name)
    print(name, round(os.path.getsize(path) / 1e6, 1), "MB")
    if not name.endswith(".parquet"):
        continue
    file = pq.ParquetFile(path)
    names = file.schema_arrow.names
    print("  rows:", file.metadata.num_rows, "columns:", len(names), "row groups:", file.metadata.num_row_groups)
    print("  first columns:", names[:6], "last:", names[-3:])
    types = {}
    for field in file.schema_arrow:
        types[str(field.type)] = types.get(str(field.type), 0) + 1
    print("  types:", types)
    if "moon" in names:
        moons = file.read(columns=["moon"]).column("moon").to_pandas()
        counts = moons.value_counts().sort_index()
        print("  moons:", int(counts.index.min()), "to", int(counts.index.max()), "count", len(counts),
              "rows per moon: min", int(counts.min()), "median", int(counts.median()), "max", int(counts.max()))
