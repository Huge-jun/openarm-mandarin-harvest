"""Copy an RGB dataset and append the estimated target-to-TCP state features."""

import argparse
from pathlib import Path
import sys

# Support both direct execution and python -m from the repository root.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments.3d_position"

import json
import shutil
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets.compute_stats import get_feature_stats
from .rgb_3d import MAP_PATH, POSITION_NAMES, TargetPosition
from src.rgb_common import ROOT, STATE_FEATURES

STATE = "observation.state"


def new_stats(original, coordinates):
    added = get_feature_stats(coordinates, axis=0, keepdims=False)
    return {key: list(value) if key == "count" else list(value) + added[key].tolist()
            for key, value in original.items()}


def update_dataset(root, position):
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    schema = info["features"][STATE]
    if schema["names"] != STATE_FEATURES:
        raise ValueError("원본 상태 항목이 기존 RGB·박스 20차원 형식과 다릅니다.")
    schema["names"] += POSITION_NAMES
    schema["shape"] = [len(schema["names"])]
    width = schema["shape"][0]

    all_indices, all_coordinates = [], []
    for file in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(file)
        state = np.asarray(table[STATE].to_pylist(), dtype=np.float32)
        extended = position.extend(state)
        all_indices.append(np.asarray(table["episode_index"]))
        all_coordinates.append(extended[:, -6:])
        column = pa.FixedSizeListArray.from_arrays(pa.array(extended.ravel(), type=pa.float32()), width)
        table = table.set_column(table.schema.get_field_index(STATE), STATE, column)
        metadata = dict(table.schema.metadata)
        hf = json.loads(metadata[b"huggingface"])
        hf["info"]["features"][STATE]["length"] = width
        metadata[b"huggingface"] = json.dumps(hf).encode()
        pq.write_table(table.replace_schema_metadata(metadata), file)

    ids, coordinates = np.concatenate(all_indices), np.concatenate(all_coordinates)
    stats_path = root / "meta/stats.json"
    stats = json.loads(stats_path.read_text())
    stats[STATE] = new_stats(stats[STATE], coordinates)
    for file in sorted((root / "meta/episodes").rglob("*.parquet")):
        table = pq.read_table(file)
        fields = [field for field in table.schema if field.name.startswith(f"stats/{STATE}/")]
        existing = table.select([field.name for field in fields]).to_pylist()
        values = [new_stats({k.rsplit("/", 1)[1]: v for k, v in row.items()}, coordinates[ids == eid])
                  for eid, row in zip(table["episode_index"].to_pylist(), existing, strict=True)]
        for field in fields:
            key = field.name.rsplit("/", 1)[1]
            table = table.set_column(table.schema.get_field_index(field.name), field,
                                     pa.array([item[key] for item in values], type=field.type))
        pq.write_table(table, file)
    info_path.write_text(json.dumps(info, indent=2) + "\n")
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")
    print(f"{info['total_episodes']}개 에피소드, {len(ids)}프레임, 상태 {width}개")
    print(f"박스 미검출로 상대 좌표가 0인 프레임 {np.count_nonzero(np.all(coordinates == 0, axis=1))}개")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/mandarin_rgb_box_final")
    parser.add_argument("--output", type=Path, default=ROOT / "data/mandarin_rgb_box_3d")
    parser.add_argument("--position-map", type=Path, default=MAP_PATH)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.absolute()
    if output.exists() or output.is_symlink() or source in output.resolve().parents:
        parser.error("원본과 별도의 새 출력 경로를 지정하세요.")
    position = TargetPosition(args.position_map)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".rgb_3d_") as staging:
        copied = Path(staging) / "dataset"
        shutil.copytree(source, copied)
        update_dataset(copied, position)
        shutil.copy2(args.position_map, copied / "meta/box_position_map.json")
        copied.rename(output)
    print(output)


if __name__ == "__main__":
    main()
