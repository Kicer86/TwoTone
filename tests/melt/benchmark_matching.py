"""M1 and M2 CPU benchmark, run from a checkout with the video fixtures initialized.

    PYTHONPATH=tests python -m melt.benchmark_matching --output report.json

Each row and column queries all pictures in a batch. Only a unique correct
winner counts. A missing diagonal means unsupported. Threshold counts refer
to pairs, not queries. Calibration uses separate films and never sees the
evaluation scores. The experimental limits do not include the production
boundary floor. The edge control exercises that floor with supplied anchors.

CPU timings include descriptor construction, matching and geometry checks,
excluding fixture preparation. Cache sizes count array payloads in bytes.
Use /usr/bin/time -v for whole-run CPU and peak RSS including FFmpeg.
"""

import argparse
from collections import Counter
import json
import logging
from pathlib import Path
import subprocess
import tempfile
import time
from unittest.mock import patch

import cv2 as cv
import numpy as np

from twotone.tools.melt import frame_comparison, sample_retrieval
from twotone.tools.melt.pair_matcher import PairMatcher
from twotone.tools.melt.phash_cache import PhashCache, compute_phash
from twotone.tools.melt.picture_geometry import Evidence, compare, describe, overlap_distance
from twotone.tools.utils import files_utils, generic_utils, media_analysis

from .benchmark_geometry import calibrate, rank, sequence_scores


VIDEOS = Path(__file__).resolve().parents[1] / "media" / "videos"
FILMS = {
    "calibration": ("Grass - 66810.mp4", "Woman - 58142.mp4", "Atoms - 8579.mp4"),
    "evaluation": ("big_buck_bunny_720p_10mb.mp4", "sea-waves-crashing-on-beach-shore-4793288.mp4",
                   "10189155-hd_1920_1080_25fps.mp4"),
}
CASES = ("moving90", "central80", "open_matte", "letterbox", "anamorphic",
         "pan_scan", "reframe", "grading", "blur", "grain", "logo", "vhs")


def clips(names: tuple[str, ...], count: int, position: float) -> list[list[np.ndarray]]:
    """One consecutive run per film. Ground truth comes from transforming the same decoded image."""
    result = []
    for name in names:
        video = cv.VideoCapture(str(VIDEOS / name))
        try:
            if not video.isOpened():
                raise RuntimeError(f"Missing video fixture {name}. Initialize tests/media/videos.")
            video.set(cv.CAP_PROP_POS_FRAMES, int(video.get(cv.CAP_PROP_FRAME_COUNT) * position))
            images = []
            for _ in range(count):
                ok, frame = video.read()
                if not ok:
                    raise RuntimeError(f"Too few pictures in {name}")
                images.append(cv.resize(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), (960, 540),
                                        interpolation=cv.INTER_AREA))
            result.append(images)
        finally:
            video.release()
    return result


def variant(image: np.ndarray, case: str, position: float, rng: np.random.Generator):
    lhs, rhs = image, image
    if case == "moving90":
        x, y = round(96 * position), round(54 * position)
        rhs = image[y:y + 486, x:x + 864]
    elif case == "central80":
        rhs = image[54:-54, 96:-96]
    elif case == "open_matte":
        rhs = image[66:-66]
    elif case == "letterbox":
        rhs = cv.copyMakeBorder(image[66:-66], 66, 66, 0, 0, cv.BORDER_CONSTANT)
    elif case == "anamorphic":
        return lhs, cv.resize(image, (720, 540)), 16 / 9
    elif case in ("pan_scan", "reframe"):
        lhs = image[106:-106]  # 960/328 = 2.93, 451/328 = 1.375
        x = round(509 * (position if case == "pan_scan" else float(position >= 0.5)))
        rhs = lhs[:, x:x + 451]
    elif case == "grading":
        rhs = (220 * (image / 255) ** 1.5 + 15).astype(np.uint8)
    elif case == "blur":
        rhs = cv.GaussianBlur(image, (15, 15), 4)
    elif case == "grain":
        rhs = np.clip(image + rng.normal(0, 20, image.shape), 0, 255).astype(np.uint8)
    elif case == "logo":
        lhs, rhs = image.copy(), image.copy()
        for picture in (lhs, rhs):
            cv.putText(picture, "TV", (715, 143), cv.FONT_HERSHEY_DUPLEX, 3, 255, 7)
    else:
        raise ValueError(case)
    return lhs, rhs, rhs.shape[1] / rhs.shape[0]


def vhs(clip):
    """Use the VHS fixture's moving crop, blur, anamorphic resize and H.264 degradation.

    Keep the sample cadence fixed so every pair still has exact ordinal ground truth.
    """
    crop = f"crop=864:486:96*n/{len(clip) - 1}:54*n/{len(clip) - 1}"
    encoded = subprocess.check_output([
        "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "960x540", "-i", "-",
        "-vf", f"boxblur=2,{crop},scale=960:720", "-c:v", "libx264", "-threads", "1",
        "-crf", "40", "-preset", "slow", "-pix_fmt", "yuv420p", "-f", "h264", "-",
    ], input=np.stack(clip).tobytes())
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-f", "h264", "-i", "-", "-fps_mode", "passthrough",
        "-pix_fmt", "gray", "-f", "rawvideo", "-",
    ], input=encoded)
    return np.frombuffer(raw, np.uint8).reshape(len(clip), 720, 960)


def normalized(clips_by_film, case, directory):
    rng = np.random.default_rng(42)
    paths = [[], []]
    aspects = []
    for clip in clips_by_film:
        degraded = vhs(clip) if case == "vhs" else None
        for i, image in enumerate(clip):
            if degraded is not None:
                lhs, rhs, aspect = image, degraded[i], 16 / 9
            else:
                lhs, rhs, aspect = variant(image, case, i / (len(clip) - 1), rng)
            aspects = [lhs.shape[1] / lhs.shape[0], aspect]
            for side, picture in enumerate((lhs, rhs)):
                path = str(directory / f"{side}-{len(paths[side])}.png")
                if not cv.imwrite(path, picture):
                    raise OSError(path)
                frame_comparison.normalize_image(path, path, aspects[side])
                paths[side].append(path)
    return paths, tuple(dict.fromkeys(aspects))


def summarize(matrix, count, limits):
    """Use a strict winner. Never break ties by candidate order."""
    rows = len(matrix)

    def rankings(table, clip_size):
        return {
            name: dict(Counter(rank(list(row), i, clip_size) for i, row in enumerate(scores)))
            for name, scores in (("forward", table), ("reverse", zip(*table)))
        }

    negatives = [v for i, row in enumerate(matrix) for j, v in enumerate(row) if i // count != j // count]
    adjacent = [v for i, row in enumerate(matrix) for j, v in enumerate(row)
                if i // count == j // count and abs(i - j) == 1]
    positives = [matrix[i][i] for i in range(rows)]
    result = {"ranks": rankings(matrix, count), "queries_per_direction": rows,
              "unrelated": len(negatives), "adjacent": len(adjacent),
              "best_unrelated": min((v for v in negatives if v is not None), default=None)}
    if count > 2:
        result["sequence_ranks"] = rankings(sequence_scores(matrix, count), count - 2)
    for label, limit in (limits or {}).items():
        if label == "negative_limit":
            continue
        result[label] = {key: sum(v is not None and v <= limit for v in values)
                         for key, values in (("aligned", positives), ("adjacent", adjacent), ("unrelated", negatives))}
    return result


def geometry_scores(images, count, method):
    features = [[describe(image, method) for image in side] for side in images]
    left, right = features
    matrix = [[None] * len(right) for _ in left]
    supported: list[Evidence] = []
    negatives = []
    reused = 0
    prediction = None
    for i, a in enumerate(left):
        # Known fixture cuts reset the prediction. Reuse is tested separately
        # on aligned pairs so candidate rankings never get ground-truth hints.
        if i % count == 0:
            prediction = None
        for j, b in enumerate(right):
            evidence = compare(a, b)
            if evidence:
                matrix[i][j] = evidence.distance
            if i == j and evidence:
                supported.append(evidence)
                # Hard negative: replay the same geometry on a different film.
                wrong = right[(i + count) % len(right)]
                negative = overlap_distance(a.image, wrong.image, evidence.transform)
                if negative:
                    negatives.append(negative[1])
        predicted = compare(a, right[i], prediction)
        prediction = predicted.transform if predicted else None
        reused += int(predicted is not None and predicted.reused)
    stats = {"supported": len(supported), "predictions_reused": reused,
             "feature_bytes": sum(f.size for side in features for f in side)}
    for field in ("inliers", "spread", "error", "overlap"):
        stats[field] = float(np.median([getattr(e, field) for e in supported])) if supported else None
    return matrix, negatives, stats


def shortlist_scores(paths, aspects, count):
    """Measure directional recall before verification and strict rank after it."""
    stats = Counter()
    for source, target in (paths, reversed(paths)):
        left, right = dict(enumerate(source)), dict(enumerate(target))
        hashes = sample_retrieval.hash_candidates(left, right, PhashCache(aspects=aspects))
        indexed = sample_retrieval.orb_candidates(left, right)
        union = {(c.left, c.right) for c in hashes} | indexed
        stats["queries"] += len(left)
        stats["hash_hits"] += sum(c.left == c.right for c in hashes)
        stats["orb_hits"] += sum(i == j for i, j in indexed)
        stats["union_hits"] += sum(i == j for i, j in union)
        stats["comparisons"] += len(union)
        checked = {}
        sample_retrieval.verify_samples(left, right, hashes, checked, logging.getLogger(__name__))
        for i in left:
            stats[rank([checked.get((i, j)) for j in right], i, count)] += 1
    return dict(stats)


def benchmark_case(clips_by_film, case, directory, calibration=None):
    count = len(clips_by_film[0])
    # Each invocation owns exactly one normalized geometry. Never share
    # descriptors, hash windows or predictions across variants or folds.
    paths, aspects = normalized(clips_by_film, case, directory)
    images = [[cv.imread(path, cv.IMREAD_GRAYSCALE) for path in side] for side in paths]
    rich = [frame_comparison.is_rich(a) and frame_comparison.is_rich(b) for a, b in zip(*paths)]
    output = {"normalized_bytes": sum(image.nbytes for side in images for image in side)}
    limits = {}
    for method in ("full", "window", "orb", "sift"):
        start = time.process_time()
        if method in ("full", "window"):
            left, right = [[compute_phash(path, aspects=aspects if method == "window" else ())
                            for path in side] for side in paths]
            matrix = [[a - b for b in right] for a in left]
            stats = {"feature_bytes": sum(f.full.nbytes + f.windows.nbytes for f in left + right),
                     "max_windows": max(len(f.windows) for f in left + right)}
            negatives = []
        else:
            matrix, negatives, stats = geometry_scores(images, count, method)
        stats["cpu_seconds"] = round(time.process_time() - start, 4)
        aligned = [row[i] for i, row in enumerate(matrix) if row[i] is not None and rich[i]]
        negatives.extend(v for i, row in enumerate(matrix) for j, v in enumerate(row)
                         if i // count != j // count and v is not None)
        stats["calibration_support" if calibration is None else "evaluation_support"] = len(aligned)
        if calibration is None:
            limits[method] = calibrate(aligned, negatives)
        else:
            limits[method] = calibration[method]
        output[method] = {**stats, **summarize(matrix, count, limits[method])}
    output["shortlist"] = shortlist_scores(paths, aspects, count)
    return limits, output


def edge_control(reverse: bool, seed: int = 42):
    """Supply central anchors, leaving scan, certification and both boundary walks intact."""
    rng = np.random.default_rng(seed)
    anchors = [i * 40 for i in range(60, 361, 15)]
    edges = [i * 40 for i in (*range(0, 60, 12), *range(372, 421, 12))]
    with files_utils.Workspace.temporary() as workspace:
        paths = [str(Path(workspace.root) / f"{side}.avi") for side in ("wide", "crop")]
        writers = [cv.VideoWriter(p, cv.VideoWriter.fourcc(*"FFV1"), 25, (320, 180), False) for p in paths]
        try:
            if not all(w.isOpened() for w in writers):
                raise RuntimeError("FFV1 writer unavailable")
            for i in range(421):
                def texture():
                    return cv.resize(rng.integers(0, 256, (45, 80), dtype=np.uint8),
                                     (320, 180), interpolation=cv.INTER_NEAREST)

                image = texture()
                crop = cv.resize(image[18:-18, 32:-32], (320, 180)) if 60 <= i <= 360 else texture()
                writers[0].write(image)
                writers[1].write(crop)
        finally:
            for writer in writers:
                writer.release()
        if reverse:
            paths.reverse()
        stop = generic_utils.InterruptibleProcess()
        logger = logging.getLogger("benchmark")
        session = media_analysis.MediaAnalysisSession(workspace, stop, logger)
        matcher = PairMatcher(stop, workspace.root, paths[0], paths[1], logger, media_analysis_session=session)
        pairs = [(t, t) for t in anchors]
        started = time.perf_counter()
        with patch.object(matcher, "_detect_scenes", return_value=(anchors, anchors)), \
             patch.object(matcher, "_make_pairs", return_value=pairs):
            mapping = matcher.create_segments_mapping()
        elapsed = time.perf_counter() - started
        comparison = matcher.frame_comparison
        context = comparison.build_boundary_verify_context(pairs)
        for side in (matcher.lhs, matcher.rhs):
            comparison.prefetch(side, edges)
        accepted = sum(int(comparison.boundary_content_matches(context, t, t)) for t in edges)
        local = {}
        for method in ("orb", "sift"):
            distances = {}
            for t in anchors + edges:
                features = []
                for verify_side in (context.lhs, context.rhs):
                    path = comparison.comparison_image(verify_side, t)
                    image = cv.imread(path, cv.IMREAD_GRAYSCALE) if path else None
                    if image is None:
                        raise RuntimeError(f"Missing control picture at {t} ms")
                    features.append(describe(image, method))
                evidence = compare(features[0], features[1])
                if evidence:
                    distances[t] = evidence.distance
            local[method] = {"supported_anchors": sum(t in distances for t in anchors),
                             "supported_edges": sum(t in distances for t in edges)}
        return {"seed": seed, "reverse": reverse, "geometry": local, "cutoff": context.cutoff,
                "accepted_unrelated": accepted, "tested": len(edges),
                "expected_ms": [anchors[0], anchors[-1]], "relation": mapping.relation.name,
                "observed_ms": [mapping.mapping[0][0], mapping.mapping[-1][0]], "wall_seconds": elapsed}


def film_baseline():
    """End-to-end production matcher on the full evaluation film. No injected matches."""
    original = VIDEOS / FILMS["evaluation"][0]
    with tempfile.TemporaryDirectory() as work:
        crop = Path(work) / "moving.mp4"
        # The 10 MB fixture has 1557 decoded frames. Sweep the entire available margin.
        subprocess.run([
            "ffmpeg", "-v", "error", "-i", str(original), "-an",
            "-vf", "crop=iw*0.9:ih*0.9:(iw-ow)*n/1556:(ih-oh)*n/1556,scale=1280:720,setsar=1",
            "-fps_mode", "passthrough", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", str(crop),
        ], check=True)
        results = []
        for left, right in ((original, crop), (crop, original)):
            with files_utils.Workspace.temporary() as workspace:
                stop = generic_utils.InterruptibleProcess()
                logger = logging.getLogger("film")
                started = time.perf_counter()
                session = media_analysis.MediaAnalysisSession(workspace, stop, logger)
                matcher = PairMatcher(stop, workspace.root, str(left), str(right), logger,
                                      media_analysis_session=session)
                try:
                    result = matcher.create_segments_mapping()
                    outcome = {"relation": result.relation.name, "pairs": len(result.mapping),
                               "edges": result.mapping[:1] + result.mapping[-1:], "reason": result.unresolved_reason}
                except RuntimeError as error:
                    if "No matching pairs" not in str(error):
                        raise
                    outcome = {"pairs": 0, "reason": str(error)}
                results.append({"lhs": left.name, "wall_seconds": time.perf_counter() - started, **outcome})
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=6, help="Consecutive pictures per film")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report")
    args = parser.parse_args()
    if args.frames < 4:
        parser.error("--frames must allow at least two overlapping triples per film")
    if args.output.exists():
        parser.error("Choose a new report path")
    cv.setNumThreads(1)
    cv.setRNGSeed(42)
    started = time.perf_counter()
    cpu_start = time.process_time()
    report = {"opencv": cv.__version__, "films": FILMS, "frames_per_film": args.frames, "cases": {}}
    report["calibration_position"] = 0.41
    calibration = clips(FILMS["calibration"], args.frames, 0.41)
    evaluation = {position: clips(FILMS["evaluation"], args.frames, position) for position in (0.18, 0.41, 0.73)}
    for case in CASES:
        with tempfile.TemporaryDirectory() as work:
            limits, training = benchmark_case(calibration, case, Path(work))
            held_out = {position: benchmark_case(batch, case, Path(work), limits)[1]
                        for position, batch in evaluation.items()}
            report["cases"][case] = {"limits": limits, "calibration": training, "evaluation": held_out}
    report["edge_control"] = [edge_control(reverse, seed) for seed in (0, 1, 2, 42) for reverse in (False, True)]
    report["film_baseline"] = film_baseline()
    report["wall_seconds"] = time.perf_counter() - started
    report["cpu_seconds_excluding_children"] = time.process_time() - cpu_start
    payload = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x") as output:
        output.write(payload + "\n")


if __name__ == "__main__":
    main()
