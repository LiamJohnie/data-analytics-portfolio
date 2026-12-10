"""Rebuild the two image-pair review queues and check the saved decisions.

The candidate enumeration follows the project's original archive audit. For
difference hashing, see Neal Krawetz, Kind of like that (21 January 2013):
https://www.hackerfactor.com/blog/index.php?/archives/529-Kind-of-Like-That.html
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter, ImageOps, __version__ as pillow_version
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
HASH_RADIUS = 4
TEXTURE_CUTOFF = 0.80


@dataclass(frozen=True)
class ContentGroup:
    paths: tuple[str, ...]
    dhash: int

    @property
    def representative(self):
        return self.paths[0]


@dataclass(frozen=True)
class Candidate:
    id: int
    left: ContentGroup
    right: ContentGroup
    distance: int
    mean_difference: float


class HammingTree:
    """The archive audit's BK tree skips hashes outside a Hamming radius."""

    def __init__(self):
        self.root = None

    def insert(self, value):
        if self.root is None:
            self.root = (value, {})
            return
        node = self.root
        while True:
            node_value, children = node
            distance = (value ^ node_value).bit_count()
            if distance not in children:
                children[distance] = (value, {})
                return
            node = children[distance]

    def query(self, value):
        pending = [self.root] if self.root is not None else []
        while pending:
            node_value, children = pending.pop()
            distance = (value ^ node_value).bit_count()
            if distance <= HASH_RADIUS:
                yield node_value, distance
            pending.extend(child for edge, child in children.items()
                           if abs(edge - distance) <= HASH_RADIUS)


def read_table(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def oriented_rgb(archive, path):
    with Image.open(BytesIO(archive.read(path))) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def group_contents(archive):
    groups = defaultdict(list)
    for entry in archive.infolist():
        if entry.filename.startswith("DATASET/") and not entry.is_dir():
            groups[hashlib.sha256(archive.read(entry)).digest()].append(entry.filename)

    contents = []
    for members in groups.values():
        paths = tuple(sorted(members))
        gray = oriented_rgb(archive, paths[0]).convert("L")
        pixels = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
        bits = pixels[:, 1:] > pixels[:, :-1]
        dhash = int.from_bytes(np.packbits(bits).tobytes(), "big")
        contents.append(ContentGroup(paths, dhash))
    return contents


def find_candidates(archive, contents):
    @lru_cache(maxsize=2048)
    def thumbnail(path):
        image = oriented_rgb(archive, path).resize((32, 32), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.float32)

    by_hash = defaultdict(list)
    for group in contents:
        by_hash[group.dhash].append(group)

    tree = HammingTree()
    candidates = []
    # Preserve the archive audit's order because it defines the saved pair IDs.
    for value in sorted(by_hash):
        earlier_matches = list(tree.query(value))
        for other, distance in earlier_matches + [(value, 0)]:
            if value == other:
                # Equal-hash pairs list each later archive member against earlier members.
                pairs = ((group, earlier) for index, group in enumerate(by_hash[value])
                         for earlier in by_hash[value][:index])
            else:
                pairs = product(by_hash[value], by_hash[other])
            for left, right in pairs:
                difference = np.abs(thumbnail(left.representative) - thumbnail(right.representative))
                candidates.append(Candidate(len(candidates), left, right, distance, float(difference.mean())))
        tree.insert(value)
    return candidates


def is_test(path):
    return path.startswith("DATASET/TEST/")


def image_label(path):
    return path.split("/")[2]


def initial_queue(candidates):
    best_by_test = {}
    for pair in candidates:
        for test_group, train_group in [(pair.left, pair.right), (pair.right, pair.left)]:
            if not all(is_test(path) for path in test_group.paths):
                continue
            train_path = next((path for path in train_group.paths if not is_test(path)), None)
            if train_path is None:
                continue
            rank = (pair.mean_difference, pair.distance, train_path, pair.id)
            for test_path in test_group.paths:
                if test_path not in best_by_test or rank < best_by_test[test_path]:
                    best_by_test[test_path] = rank

    ranked = sorted(best_by_test.items(), key=lambda entry: (*entry[1][:2], entry[0]))
    return [{"candidate_id": pair_id, "test_path": test_path, "train_path": train_path,
             "dhash_distance": distance, "thumbnail_mean_absolute_difference": difference}
            for test_path, (difference, distance, train_path, pair_id) in ranked]


def provisional_partitions(contents, initial_review):
    removed = {row["train_path"] for row in initial_review if row["visual_review"] != "visually distinct"}
    development = []
    partitions = {}
    for group in contents:
        test_paths = [path for path in group.paths if is_test(path)]
        if test_paths:
            partitions.update(dict.fromkeys(test_paths, "test"))
        elif len({image_label(path) for path in group.paths}) == 1 and removed.isdisjoint(group.paths):
            development.append(group.representative)
    development.sort()
    train, validation = train_test_split(development, test_size=0.20, random_state=42,
                                        stratify=[image_label(path) for path in development])
    partitions.update(dict.fromkeys(train, "train"))
    partitions.update(dict.fromkeys(validation, "validation"))
    return partitions


def cosine(left, right):
    a = left.ravel()
    b = right.ravel()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / norm) if norm else 0.0


def split_queue(archive, candidates, partitions):
    @lru_cache(maxsize=2048)
    def residual(path):
        gray = oriented_rgb(archive, path).convert("L").resize((64, 64), Image.Resampling.LANCZOS)
        blurred = gray.filter(ImageFilter.GaussianBlur(radius=2))
        return np.asarray(gray, dtype=np.float32) - np.asarray(blurred, dtype=np.float32)

    cross = []
    for pair in candidates:
        a, b = pair.left.representative, pair.right.representative
        split_a, split_b = partitions.get(a), partitions.get(b)
        if split_a and split_b and split_a != split_b:
            cross.append({"candidate_id": pair.id, "path_a": a, "partition_a": split_a,
                          "path_b": b, "partition_b": split_b, "dhash_distance": pair.distance,
                          "thumbnail_mean_absolute_difference": pair.mean_difference})

    cross.sort(key=lambda row: (row["thumbnail_mean_absolute_difference"], row["dhash_distance"],
                                row["candidate_id"]))
    involving_test = [row for row in cross if "test" in (row["partition_a"], row["partition_b"])]
    thumbnail_ids = {row["candidate_id"] for row in cross[:40] + involving_test[:20]}
    thumbnail_queue = []
    texture_queue = []
    for row in cross:
        if row["candidate_id"] in thumbnail_ids:
            thumbnail_queue.append(dict(row, screen="thumbnail difference",
                                        global_texture_cosine="", quartile_texture_cosine=""))
            continue
        left, right = residual(row["path_a"]), residual(row["path_b"])
        global_score = cosine(left, right)
        scores = [cosine(left[y:y + 32, x:x + 32], right[y:y + 32, x:x + 32])
                  for y, x in product((0, 32), repeat=2)]
        third_highest = sorted(scores)[1]
        if max(global_score, third_highest) >= TEXTURE_CUTOFF:
            texture_queue.append(dict(row, screen="texture similarity", global_texture_cosine=global_score,
                                      quartile_texture_cosine=third_highest))

    texture_queue.sort(key=lambda row: -max(row["global_texture_cosine"], row["quartile_texture_cosine"]))
    return len(cross), thumbnail_queue + texture_queue


def verify_queue(rebuilt, recorded, name):
    require(len(rebuilt) == len(recorded), f"{name} review: pair counts differ.")
    for computed, expected in zip(rebuilt, recorded):
        for field, value in computed.items():
            agrees = (math.isclose(value, float(expected[field]), abs_tol=1e-6)
                      if isinstance(value, float) else str(value) == expected[field])
            require(agrees, f"{name} review: pair {computed['candidate_id']} differs in {field}.")


def verify_final_membership(provisional, split_review):
    retained = dict(provisional)
    for row in split_review:
        if row["visual_review"] != "visually distinct":
            splits = (row["partition_a"], row["partition_b"])
            remove_split = "validation" if "validation" in splits else "train"
            path = row["path_a"] if row["partition_a"] == remove_split else row["path_b"]
            retained.pop(path, None)
    expected = {row["path"]: row["split"] for row in read_table("results/image_partitions.csv")}
    require(retained == expected, "The reconstructed membership differs from the saved partition table.")
    return Counter(retained.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show-candidates", choices=("initial", "split"),
                        help="Print the selected review queue as CSV to stdout.")
    args = parser.parse_args()
    require(pillow_version == "13.0.0", "Use Pillow 13.0.0 for this check. See the separate environment in README.md.")

    manifest = json.loads((ROOT / "datasets/source_manifest.json").read_text(encoding="utf-8"))
    archive_path = ROOT / "datasets" / manifest["archive"]
    with archive_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    require(digest == manifest["expected_archive_sha256"], "Use the original version 1 dataset archive.")

    with ZipFile(archive_path) as archive:
        contents = group_contents(archive)
        candidates = find_candidates(archive, contents)
        initial = initial_queue(candidates)
        initial_review = read_table("initial_duplicate_review.csv")
        verify_queue(initial, initial_review, "Initial")
        provisional = provisional_partitions(contents, initial_review)
        cross_count, split = split_queue(archive, candidates, provisional)
        split_review = read_table("reviewed_split_pairs.csv")
        verify_queue(split, split_review, "Cross-partition")

    counts = verify_final_membership(provisional, split_review)
    summary = sys.stderr if args.show_candidates else sys.stdout
    print(f"Matched {len(initial)} initial pairs and {len(split)} cross-partition pairs.", file=summary)
    print(f"Screened {len(candidates)} hash candidates and {cross_count} provisional cross-partition pairs.",
          file=summary)
    print(f"Matched final membership with {counts['train']} training, {counts['validation']} validation, "
          f"and {counts['test']} test images.", file=summary)
    if args.show_candidates:
        queue = initial if args.show_candidates == "initial" else split
        writer = csv.DictWriter(sys.stdout, fieldnames=list(queue[0]))
        writer.writeheader()
        writer.writerows(queue)


if __name__ == "__main__":
    main()
