"""Materialize the frozen CADBench rows from the pinned Hugging Face shards, and their published views."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq
import requests

from .sample import DATASET, DATASET_REV, FAMILIES, items


class RemoteParquet(io.RawIOBase):
    def __init__(self, session, path, size):
        self.session = session
        self.url = f"https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REV}/{path}"
        self.size = size
        self.offset = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, self.size)[whence] + offset
        return self.offset

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.offset)
        if not count:
            return 0
        span = f"{self.offset}-{self.offset + count - 1}"
        # The Xet redirect is signed for the exact requested range.
        with self.session.get(self.url, params={"range": span}, headers={"Range": f"bytes={span}"},
                              stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            if response.headers.get("Content-Range") != f"bytes {span}/{self.size}":
                raise IOError(f"Range ignored: {self.url} {span}")
            view = memoryview(buffer)[:count]
            while view:
                received = response.raw.readinto(view)
                if not received:
                    raise IOError(f"Truncated range: {self.url} {span}")
                view = view[received:]
        self.offset += count
        return count


def unpack_grid(raw, directory):
    with Image.open(io.BytesIO(raw)) as image:
        width, height = image.size
        assert (width - 10) % 2 == 0 and (height - 10) % 2 == 0
        w, h = (width - 10) // 2, (height - 10) // 2
        rgb = image.convert("RGB")
        assert rgb.crop((w, 0, w + 10, height)).getbbox() is None
        assert rgb.crop((0, h, width, h + 10)).getbbox() is None
        for i, (x, y) in enumerate(((0, 0), (w+10, 0), (0, h+10), (w+10, h+10)), 1):
            rgb.crop((x, y, x+w, y+h)).save(directory / f"view{i}.png")


def get_shard(entry, selected, out, with_images=True, split_views=True):
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=3))
    with session, io.BufferedReader(RemoteParquet(session, entry["path"], entry["size"])) as source:
        parquet = pq.ParquetFile(source)
        found = []
        for group in range(parquet.num_row_groups):
            keys = parquet.read_row_group(group, columns=["file_id", "label"], use_threads=False)
            positions = [i for i, key in enumerate(keys["file_id"].to_pylist()) if key in selected]
            if not positions:
                continue
            columns = ["stl", "singleview_image", "multiview_image"] if with_images else ["stl"]
            rows = parquet.read_row_group(group, columns=columns,
                                          use_threads=False).take(positions).to_pylist()
            for key, row in zip(keys.take(positions).to_pylist(), rows, strict=True):
                item = key["file_id"]
                assert (key["label"] or "all") == selected[item]
                directory = out / item
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "target.stl").write_bytes(row["stl"])
                if with_images:
                    (directory / "singleview.png").write_bytes(row["singleview_image"]["bytes"])
                    (directory / "multiview.png").write_bytes(row["multiview_image"]["bytes"])
                    if split_views:
                        unpack_grid(row["multiview_image"]["bytes"], directory)
                found.append(item)
        return found


def prepare(out, draw="final", *, families=None, with_images=True, split_views=True):
    families = items(draw) if families is None else families
    response = requests.get(f"https://huggingface.co/api/datasets/{DATASET}/tree/{DATASET_REV}/data",
                            timeout=30)
    response.raise_for_status()
    entries = response.json()
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = {}
        for family, prefix in FAMILIES.items():
            if family not in families:
                continue
            jobs[family] = [pool.submit(get_shard, entry, families[family], out / family, with_images, split_views) for entry in entries
                            if entry["path"].startswith(f"data/{prefix}-")]
        for family, tasks in jobs.items():
            found = [item for task in tasks for item in task.result()]
            assert sorted(found) == sorted(families[family]), family
            print(f"{family}: {len(found)} parts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.out)
