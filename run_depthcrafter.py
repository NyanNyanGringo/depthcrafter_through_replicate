from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import OpenEXR
import replicate
from dotenv import load_dotenv
from replicate.exceptions import ReplicateError


MODEL_VERSION = (
    "chenxwh/depthcrafter:"
    "1c9bfc62fd0750ddadeccf1af4cdef4d74a8a064debd8152ade87f3c9dc30d2b"
)
MAX_PROCESS_LENGTH = 280


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run DepthCrafter on Replicate for a single clip."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Local video path or HTTPS URL.",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory for downloaded results.",
    )
    parser.add_argument(
        "--target-fps",
        type=int,
        required=True,
        help="Output FPS on Replicate. Use the input clip FPS for frame matching.",
    )
    parser.add_argument(
        "--process-length",
        type=int,
        default=None,
        help="Frames to process. Max 280 on the pinned Replicate version.",
    )
    parser.add_argument(
        "--max-res",
        type=int,
        default=1024,
        help="Maximum image side passed to the model.",
    )
    parser.add_argument(
        "--num-denoising-steps",
        type=int,
        default=10,
        help="Replicate input: num_denoising_steps.",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=1.2,
        help="Replicate input: guidance_scale.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=110,
        help="Replicate input: window_size.",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=15,
        help="Replicate input: overlap.",
    )
    parser.add_argument(
        "--dataset",
        default="open",
        help="Replicate input: dataset/datast value. Keep 'open' unless needed.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed.",
    )
    parser.add_argument(
        "--save-npz",
        action="store_true",
        help="Request NPZ output in addition to depth_video.",
    )
    parser.add_argument(
        "--save-exr",
        action="store_true",
        help="Download NPZ and convert it to an EXR sequence with a float Z channel.",
    )
    parser.add_argument(
        "--no-conform-output",
        action="store_true",
        help="Skip ffmpeg conform step to input width/height/fps/frame-count.",
    )
    return parser.parse_args()


def eprint(message: str) -> None:
    print(message, file=sys.stderr)


def require_token() -> str:
    load_dotenv()
    token = os.getenv("REPLICATE_API_TOKEN")
    if not token:
        raise SystemExit(
            "REPLICATE_API_TOKEN is missing. Create .env from .env.example first."
        )
    return token


def is_https_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme == "https" and bool(parsed.netloc)


def local_input_path(value: str) -> Path | None:
    if is_https_url(value):
        return None
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"Input file does not exist: {path}")
    if not path.is_file():
        raise SystemExit(f"Input path is not a file: {path}")
    return path


def tool_exists(name: str) -> bool:
    return shutil.which(name) is not None


def run_subprocess(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        check=True,
        capture_output=True,
        text=True,
    )


def probe_video(path: Path) -> dict[str, Any] | None:
    if not tool_exists("ffprobe"):
        return None

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration,codec_name,pix_fmt",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = run_subprocess(cmd)
    except subprocess.CalledProcessError as exc:
        eprint(f"ffprobe failed, continuing without metadata probe: {exc.stderr.strip()}")
        return None

    data = json.loads(result.stdout)
    streams = data.get("streams") or []
    if not streams:
        return None

    stream = streams[0]
    avg_fps = parse_fraction(stream.get("avg_frame_rate"))
    real_fps = parse_fraction(stream.get("r_frame_rate"))
    nb_frames = safe_int(stream.get("nb_frames"))
    duration = safe_float(stream.get("duration"))

    if nb_frames is None and duration and avg_fps:
        nb_frames = int(round(duration * avg_fps))

    return {
        "width": safe_int(stream.get("width")),
        "height": safe_int(stream.get("height")),
        "avg_fps": avg_fps,
        "real_fps": real_fps,
        "nb_frames": nb_frames,
        "duration": duration,
        "codec_name": stream.get("codec_name"),
        "pix_fmt": stream.get("pix_fmt"),
    }


def parse_fraction(value: Any) -> float | None:
    if value in (None, "", "0/0"):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and "/" in value:
        numerator, denominator = value.split("/", 1)
        try:
            numerator_f = float(numerator)
            denominator_f = float(denominator)
        except ValueError:
            return None
        if denominator_f == 0:
            return None
        return numerator_f / denominator_f
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_int(value: Any) -> int | None:
    try:
        if value in (None, ""):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def safe_float(value: Any) -> float | None:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def warn_about_limits(metadata: dict[str, Any] | None, target_fps: int) -> None:
    if metadata is None:
        eprint("ffprobe not available or metadata probe failed. Skipping input validation.")
        return

    width = metadata.get("width")
    height = metadata.get("height")
    avg_fps = metadata.get("avg_fps")
    nb_frames = metadata.get("nb_frames")

    print("Input video metadata:")
    print(f"  resolution: {width}x{height}")
    if avg_fps is not None:
        print(f"  avg fps: {avg_fps:.6f}")
    if nb_frames is not None:
        print(f"  frames: {nb_frames}")

    if avg_fps is not None and not is_effectively_integer(avg_fps):
        eprint(
            "Warning: input FPS is not an integer. Replicate target_fps is integer-only, "
            "so exact FPS matching may require a re-rendered CFR intermediate."
        )

    if nb_frames is not None and nb_frames > MAX_PROCESS_LENGTH:
        eprint(
            "Warning: input clip exceeds the pinned model limit of "
            f"{MAX_PROCESS_LENGTH} frames. Trim it or lower the working FPS."
        )

    if nb_frames is not None and target_fps > 0 and nb_frames > MAX_PROCESS_LENGTH:
        max_duration = MAX_PROCESS_LENGTH / float(target_fps)
        eprint(
            f"At target_fps={target_fps}, the safe max clip duration is about "
            f"{max_duration:.4f} seconds."
        )


def is_effectively_integer(value: float, tolerance: float = 1e-6) -> bool:
    return abs(value - round(value)) <= tolerance


def infer_process_length(metadata: dict[str, Any] | None, requested: int | None) -> int:
    if requested is not None:
        if requested < 1 or requested > MAX_PROCESS_LENGTH:
            raise SystemExit(f"--process-length must be between 1 and {MAX_PROCESS_LENGTH}.")
        return requested

    if metadata and metadata.get("nb_frames") is not None:
        frame_count = int(metadata["nb_frames"])
        if frame_count < 1:
            raise SystemExit("Input frame count is invalid.")
        if frame_count > MAX_PROCESS_LENGTH:
            raise SystemExit(
                "Input clip has more than 280 frames. Pass a trimmed/lower-fps clip or "
                "set --process-length explicitly after preparing a shorter clip."
            )
        return frame_count

    raise SystemExit(
        "Could not infer frame count. Install ffprobe or pass --process-length explicitly."
    )


def build_input_payload(
    input_value: str,
    process_length: int,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], Any | None]:
    payload: dict[str, Any] = {
        "video": input_value,
        "num_denoising_steps": args.num_denoising_steps,
        "guidance_scale": args.guidance_scale,
        "max_res": args.max_res,
        "process_length": process_length,
        "target_fps": args.target_fps,
        "window_size": args.window_size,
        "overlap": args.overlap,
        "save_npz": args.save_npz or args.save_exr,
        "datast": args.dataset,
    }
    if args.seed is not None:
        payload["seed"] = args.seed

    file_handle = None
    local_path = local_input_path(input_value)
    if local_path is not None:
        size_bytes = local_path.stat().st_size
        if size_bytes > 100 * 1024 * 1024:
            eprint(
                "Warning: local file is larger than 100 MB. Replicate docs recommend using "
                "a hosted HTTPS URL for larger uploads."
            )
        file_handle = local_path.open("rb")
        payload["video"] = file_handle

    return payload, file_handle


def slugify_stem(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme:
        stem = Path(parsed.path).stem or "remote_input"
    else:
        stem = Path(value).stem
    return stem or "depthcrafter_job"


def save_file_output(file_output: Any, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = read_output_bytes(file_output)
    destination.write_bytes(data)
    return destination


def read_output_bytes(file_output: Any) -> bytes:
    if hasattr(file_output, "read"):
        return file_output.read()
    if isinstance(file_output, bytes):
        return file_output
    if isinstance(file_output, str) and is_https_url(file_output):
        import urllib.request

        with urllib.request.urlopen(file_output) as response:
            return response.read()
    raise TypeError(f"Unsupported file output type: {type(file_output)!r}")


def output_url(file_output: Any) -> str | None:
    if isinstance(file_output, str) and is_https_url(file_output):
        return file_output
    url_attr = getattr(file_output, "url", None)
    if isinstance(url_attr, str):
        return url_attr
    if callable(url_attr):
        try:
            value = url_attr()
        except TypeError:
            return None
        if isinstance(value, str):
            return value
    return None


def export_npz_to_exr_sequence(npz_path: Path, exr_dir: Path) -> Path:
    with np.load(npz_path) as data:
        if "depth" not in data:
            raise SystemExit(f"NPZ file does not contain a 'depth' array: {npz_path}")
        depth = data["depth"]

    if depth.ndim != 3:
        raise SystemExit(
            f"Expected depth array with shape [frames, height, width], got {depth.shape!r}"
        )

    exr_dir.mkdir(parents=True, exist_ok=True)

    for frame_index, frame in enumerate(depth):
        frame32 = np.ascontiguousarray(frame.astype(np.float32))
        header = {
            "compression": OpenEXR.ZIP_COMPRESSION,
            "type": OpenEXR.scanlineimage,
        }
        output_path = exr_dir / f"frame_{frame_index:04d}.exr"
        with OpenEXR.File(header, {"Z": frame32}) as exr:
            exr.write(str(output_path))

    return exr_dir


def conform_output(
    input_path: Path,
    raw_depth_path: Path,
    conformed_path: Path,
    metadata: dict[str, Any] | None,
    processed_frames: int,
) -> Path | None:
    if metadata is None:
        eprint("Skipping conform step because input metadata is unavailable.")
        return None
    if not tool_exists("ffmpeg"):
        eprint("Skipping conform step because ffmpeg is not installed.")
        return None

    width = metadata.get("width")
    height = metadata.get("height")
    avg_fps = metadata.get("avg_fps")
    nb_frames = metadata.get("nb_frames")
    if not width or not height or not avg_fps:
        eprint("Skipping conform step because input metadata is incomplete.")
        return None

    fps_value = format_fps(avg_fps)
    vf = f"scale={width}:{height}:flags=lanczos,fps={fps_value}"

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(raw_depth_path),
        "-an",
        "-vf",
        vf,
    ]
    target_frames = processed_frames
    if nb_frames is not None:
        target_frames = min(nb_frames, processed_frames)
    if target_frames > 0:
        cmd.extend(["-frames:v", str(target_frames)])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(conformed_path),
        ]
    )

    try:
        run_subprocess(cmd)
    except subprocess.CalledProcessError as exc:
        eprint(f"ffmpeg conform step failed: {exc.stderr.strip()}")
        return None

    return conformed_path


def format_fps(value: float) -> str:
    if is_effectively_integer(value):
        return str(int(round(value)))
    rounded = round(value, 6)
    return f"{rounded:.6f}".rstrip("0").rstrip(".")


def print_summary(paths: dict[str, Path], metadata: dict[str, Any] | None) -> None:
    print("\nSaved files:")
    for label, path in paths.items():
        print(f"  {label}: {path}")
    if metadata and metadata.get("nb_frames") is not None:
        print(f"  expected input frames: {metadata['nb_frames']}")


def main() -> int:
    args = parse_args()
    require_token()

    input_path = local_input_path(args.input)
    metadata = probe_video(input_path) if input_path is not None else None
    warn_about_limits(metadata, args.target_fps)
    process_length = infer_process_length(metadata, args.process_length)

    if metadata and metadata.get("nb_frames") is not None and metadata["nb_frames"] != process_length:
        eprint(
            "Warning: process_length does not match the input frame count. "
            "The output will only correspond to the processed frame range, not the full source clip."
        )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    job_name = slugify_stem(args.input)
    job_dir = output_dir / job_name
    job_dir.mkdir(parents=True, exist_ok=True)

    payload, file_handle = build_input_payload(args.input, process_length, args)
    try:
        print("\nSubmitting job to Replicate...")
        try:
            output = replicate.run(MODEL_VERSION, input=payload)
        except ReplicateError as exc:
            message = str(exc)
            if "Insufficient credit" in message or "status: 402" in message:
                raise SystemExit(
                    "Replicate rejected the request with 402 Insufficient credit. "
                    "Add billing credit at https://replicate.com/account/billing#billing "
                    "and retry in a few minutes."
                ) from exc
            raise SystemExit(f"Replicate request failed:\n{message}") from exc
    finally:
        if file_handle is not None:
            file_handle.close()

    if not isinstance(output, dict):
        raise SystemExit(f"Unexpected Replicate output type: {type(output)!r}")

    saved_paths: dict[str, Path] = {}

    depth_output = output.get("depth_video")
    if depth_output is None:
        raise SystemExit("Replicate output did not include depth_video.")

    raw_depth_path = job_dir / f"{job_name}_depth_raw.mp4"
    save_file_output(depth_output, raw_depth_path)
    saved_paths["depth_raw"] = raw_depth_path

    depth_url = output_url(depth_output)
    if depth_url:
        print(f"Depth URL: {depth_url}")

    if (args.save_npz or args.save_exr) and output.get("npz") is not None:
        npz_path = job_dir / f"{job_name}.npz"
        save_file_output(output["npz"], npz_path)
        saved_paths["npz"] = npz_path

        if args.save_exr:
            exr_dir = job_dir / f"{job_name}_exr"
            export_npz_to_exr_sequence(npz_path, exr_dir)
            saved_paths["exr_dir"] = exr_dir

    if input_path is not None and not args.no_conform_output:
        conformed_path = job_dir / f"{job_name}_depth_conformed.mp4"
        conformed = conform_output(
            input_path,
            raw_depth_path,
            conformed_path,
            metadata,
            process_length,
        )
        if conformed is not None:
            saved_paths["depth_conformed"] = conformed

    summary_path = job_dir / f"{job_name}_run.json"
    summary = {
        "model_version": MODEL_VERSION,
        "input": args.input,
        "replicate_input": {
            "target_fps": args.target_fps,
            "process_length": process_length,
            "max_res": args.max_res,
            "num_denoising_steps": args.num_denoising_steps,
            "guidance_scale": args.guidance_scale,
            "window_size": args.window_size,
            "overlap": args.overlap,
            "save_npz": args.save_npz or args.save_exr,
            "datast": args.dataset,
            "seed": args.seed,
        },
        "input_metadata": metadata,
        "saved_files": {key: str(value) for key, value in saved_paths.items()},
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    saved_paths["summary"] = summary_path

    print_summary(saved_paths, metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
