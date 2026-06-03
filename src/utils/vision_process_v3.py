from __future__ import annotations

import base64
import logging
import math
import os
import sys
import time
import warnings
from functools import lru_cache
from io import BytesIO
from typing import Optional

import requests
import torch
import torchvision
from packaging import version
from PIL import Image
from torchvision import io, transforms
from torchvision.transforms import InterpolationMode

logger = logging.getLogger(__name__)

IMAGE_FACTOR = 28
MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28
MAX_RATIO = 200

VIDEO_MIN_PIXELS = 128 * 28 * 28
VIDEO_MAX_PIXELS = 768 * 28 * 28
FRAME_FACTOR = 2
FPS = 2.0
FPS_MIN_FRAMES = 4
FPS_MAX_FRAMES = 768

# Set the maximum number of video token inputs.
# Here, 128K represents the maximum number of input tokens for the VLLM model.
# Remember to adjust it according to your own configuration.
VIDEO_TOTAL_PIXELS = int(
    float(os.environ.get("VIDEO_MAX_PIXELS", 128000 * 28 * 28 * 0.9))
)
logger.info(f"set VIDEO_TOTAL_PIXELS: {VIDEO_TOTAL_PIXELS}")


def round_by_factor(number: int, factor: int) -> int:
    """Returns the closest integer to 'number' that is divisible by 'factor'."""
    return round(number / factor) * factor


def ceil_by_factor(number: int, factor: int) -> int:
    """Returns the smallest integer greater than or equal to 'number' that is divisible by 'factor'."""
    return math.ceil(number / factor) * factor


def floor_by_factor(number: int, factor: int) -> int:
    """Returns the largest integer less than or equal to 'number' that is divisible by 'factor'."""
    return math.floor(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    factor: int = IMAGE_FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
    """
    Rescales the image so that the following conditions are met:

    1. Both dimensions (height and width) are divisible by 'factor'.

    2. The total number of pixels is within the range ['min_pixels', 'max_pixels'].

    3. The aspect ratio of the image is maintained as closely as possible.
    """
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be smaller than {MAX_RATIO}, got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    # 不用这个限制
    # if h_bar * w_bar > max_pixels:
    #     beta = math.sqrt((height * width) / max_pixels)
    #     h_bar = floor_by_factor(height / beta, factor)
    #     w_bar = floor_by_factor(width / beta, factor)
    # elif h_bar * w_bar < min_pixels:
    #     beta = math.sqrt(min_pixels / (height * width))
    #     h_bar = ceil_by_factor(height * beta, factor)
    #     w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def to_rgb(pil_image: Image.Image) -> Image.Image:
    if pil_image.mode == "RGBA":
        white_background = Image.new("RGB", pil_image.size, (255, 255, 255))
        white_background.paste(
            pil_image, mask=pil_image.split()[3]
        )  # Use alpha channel as mask
        return white_background
    else:
        return pil_image.convert("RGB")


def fetch_image(
    ele: dict[str, str | Image.Image], size_factor: int = IMAGE_FACTOR
) -> Image.Image:
    if "image" in ele:
        image = ele["image"]
    else:
        image = ele["image_url"]
    image_obj = None
    if isinstance(image, Image.Image):
        image_obj = image
    elif image.startswith("http://") or image.startswith("https://"):
        response = requests.get(image, stream=True)
        image_obj = Image.open(BytesIO(response.content))
    elif image.startswith("file://"):
        image_obj = Image.open(image[7:])
    elif image.startswith("data:image"):
        if "base64," in image:
            _, base64_data = image.split("base64,", 1)
            data = base64.b64decode(base64_data)
            image_obj = Image.open(BytesIO(data))
    else:
        image_obj = Image.open(image)
    if image_obj is None:
        raise ValueError(
            f"Unrecognized image input, support local path, http url, base64 and PIL.Image, got {image}"
        )
    image = to_rgb(image_obj)
    ## resize
    if "resized_height" in ele and "resized_width" in ele:
        resized_height, resized_width = smart_resize(
            ele["resized_height"],
            ele["resized_width"],
            factor=size_factor,
        )
    else:
        width, height = image.size
        min_pixels = ele.get("min_pixels", MIN_PIXELS)
        max_pixels = ele.get("max_pixels", MAX_PIXELS)
        resized_height, resized_width = smart_resize(
            height,
            width,
            factor=size_factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
    image = image.resize((resized_width, resized_height))

    return image


def smart_nframes(
    ele: dict,
    total_frames: int,
    video_fps: int | float,
) -> int:
    """calculate the number of frames for video used for model inputs.

    Args:
        ele (dict): a dict contains the configuration of video.
            support either `fps` or `nframes`:
                - nframes: the number of frames to extract for model inputs.
                - fps: the fps to extract frames for model inputs.
                    - min_frames: the minimum number of frames of the video, only used when fps is provided.
                    - max_frames: the maximum number of frames of the video, only used when fps is provided.
        total_frames (int): the original total number of frames of the video.
        video_fps (int | float): the original fps of the video.

    Raises:
        ValueError: nframes should in interval [FRAME_FACTOR, total_frames].

    Returns:
        int: the number of frames for video used for model inputs.
    """
    assert not (
        "fps" in ele and "nframes" in ele
    ), "Only accept either `fps` or `nframes`"
    if "nframes" in ele:
        nframes = round_by_factor(ele["nframes"], FRAME_FACTOR)
    else:
        fps = ele.get("fps", FPS)
        min_frames = ceil_by_factor(ele.get("min_frames", FPS_MIN_FRAMES), FRAME_FACTOR)
        max_frames = floor_by_factor(
            ele.get("max_frames", total_frames), FRAME_FACTOR
        )
        nframes = total_frames / video_fps * fps
        if nframes > total_frames:
            logger.warning(
                f"smart_nframes: nframes[{nframes}] > total_frames[{total_frames}]"
            )
        nframes = min(min(max(nframes, min_frames), max_frames), total_frames)
        nframes = floor_by_factor(nframes, FRAME_FACTOR)
    if not (FRAME_FACTOR <= nframes and nframes <= total_frames):
        raise ValueError(
            f"nframes should in interval [{FRAME_FACTOR}, {total_frames}], but got {nframes}."
        )
    return nframes


def _read_video_torchvision(
    ele: dict,
) -> (torch.Tensor, float):
    """read video using torchvision.io.read_video

    Args:
        ele (dict): a dict contains the configuration of video.
        support keys:
            - video: the path of video. support "file://", "http://", "https://" and local path.
            - video_start: the start time of video.
            - video_end: the end time of video.
    Returns:
        torch.Tensor: the video tensor with shape (T, C, H, W).
    """
    video_path = ele["video"]
    if version.parse(torchvision.__version__) < version.parse("0.19.0"):
        if "http://" in video_path or "https://" in video_path:
            warnings.warn(
                "torchvision < 0.19.0 does not support http/https video path, please upgrade to 0.19.0."
            )
        if "file://" in video_path:
            video_path = video_path[7:]
    st = time.time()
    video, audio, info = io.read_video(
        video_path,
        start_pts=ele.get("video_start", 0.0),
        end_pts=ele.get("video_end", None),
        pts_unit="sec",
        output_format="TCHW",
    )
    total_frames, video_fps = video.size(0), info["video_fps"]
    logger.info(
        f"torchvision:  {video_path=}, {total_frames=}, {video_fps=}, time={time.time() - st:.3f}s"
    )
    nframes = smart_nframes(ele, total_frames=total_frames, video_fps=video_fps)
    idx = torch.linspace(0, total_frames - 1, nframes).round().long()
    sample_fps = nframes / max(total_frames, 1e-6) * video_fps
    video = video[idx]
    return video, sample_fps


def is_pyav_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("av") is not None


def _read_video_pyav(
    ele: dict,
) -> (torch.Tensor, float):
    """Read video using PyAV with seek-based frame extraction.

    Only decodes the frames we actually need (determined by smart_nframes),
    instead of decoding the entire video. For long videos with low target fps
    (e.g., Ego4D at 30fps -> 2fps), this is 10-50x faster than torchvision.

    Supports time-range extraction via ``video_start`` / ``video_end`` keys
    (in seconds). When provided, only the frames within [video_start, video_end)
    are considered; ``smart_nframes`` and target indices are computed on that
    sub-range so the resulting sample_fps reflects the clip duration, not the
    full video duration.

    Args:
        ele (dict): a dict contains the configuration of video.
        support keys:
            - video: the path of video.
            - video_start: the start time of video (seconds). Default 0.
            - video_end: the end time of video (seconds). Default None (=full video).
    Returns:
        (torch.Tensor, float): video tensor (T, C, H, W) and sample_fps.
    """
    import av
    import numpy as np

    video_path = ele["video"]
    if video_path.startswith("file://"):
        video_path = video_path[7:]

    st = time.time()
    container = av.open(video_path)
    stream = container.streams.video[0]
    # Enable multi-threaded decoding for faster frame extraction
    stream.thread_type = "AUTO"

    video_fps = float(stream.average_rate) if stream.average_rate else float(stream.guessed_rate)
    total_frames_full = stream.frames
    # Some containers don't report frame count; fall back to duration-based estimate
    if total_frames_full == 0 and stream.duration is not None:
        total_frames_full = int(float(stream.duration * stream.time_base) * video_fps)
    if total_frames_full == 0:
        # last resort: decode and count (shouldn't happen for local files)
        container.seek(0)
        total_frames_full = sum(1 for _ in container.decode(video=0))
        container.seek(0)

    # --- Time-range support: compute frame range for the clip ---
    clip_start_sec = float(ele.get("video_start", 0.0))
    clip_end_sec = ele.get("video_end", None)
    if clip_end_sec is not None:
        clip_end_sec = float(clip_end_sec)

    if clip_end_sec is not None and clip_end_sec > clip_start_sec:
        # Frame indices in the full video that correspond to the clip
        frame_start = max(0, int(round(clip_start_sec * video_fps)))
        frame_end = min(total_frames_full, int(round(clip_end_sec * video_fps)))
        clip_total_frames = max(frame_end - frame_start, 1)
    else:
        frame_start = 0
        frame_end = total_frames_full
        clip_total_frames = total_frames_full

    # smart_nframes operates on the clip's frame count
    nframes = smart_nframes(ele, total_frames=clip_total_frames, video_fps=video_fps)
    # Target indices are *within the clip* (0-based relative to frame_start)
    target_indices = torch.linspace(0, clip_total_frames - 1, nframes).round().long().tolist()
    sample_fps = nframes / max(clip_total_frames, 1e-6) * video_fps

    # Convert to absolute frame indices in the full video
    abs_target_indices = [idx + frame_start for idx in target_indices]

    # Build a set for O(1) lookup and decode sequentially
    target_set = set(abs_target_indices)
    # We need them in order for the output tensor
    index_to_pos = {}
    for pos, idx in enumerate(abs_target_indices):
        if idx not in index_to_pos:
            index_to_pos[idx] = []
        index_to_pos[idx].append(pos)

    frames = [None] * nframes

    # If clip starts late in the video, seek closer to avoid decoding from frame 0
    if frame_start > 0:
        # Seek to a position slightly before frame_start (pyav seek is keyframe-based)
        seek_pts = int(clip_start_sec / stream.time_base) if stream.time_base else 0
        try:
            container.seek(max(0, seek_pts - int(1.0 / stream.time_base)), stream=stream)
        except Exception:
            container.seek(0)
    else:
        container.seek(0)

    frame_idx = 0
    # After seek, pyav may start at a keyframe before our target; track absolute index
    # We use pts-based frame index calculation for accuracy after seek
    started = False
    for frame in container.decode(video=0):
        # Calculate absolute frame index from pts
        if frame.pts is not None and stream.time_base:
            frame_time = float(frame.pts * stream.time_base)
            frame_idx = int(round(frame_time * video_fps))
        elif not started:
            # If we can't use pts, fall back to sequential counting from seek position
            frame_idx = 0
        
        started = True

        if frame_idx > frame_end:
            break  # Past clip end, stop decoding

        if frame_idx in target_set:
            arr = frame.to_ndarray(format="rgb24")  # H, W, 3
            t = torch.from_numpy(arr).permute(2, 0, 1)  # C, H, W
            for pos in index_to_pos[frame_idx]:
                frames[pos] = t
            target_set.discard(frame_idx)
            if len(target_set) == 0:
                break

        frame_idx += 1

    container.close()

    # Fill any missing frames (e.g., if video is shorter than expected)
    last_valid = None
    for i in range(nframes):
        if frames[i] is not None:
            last_valid = frames[i]
        elif last_valid is not None:
            frames[i] = last_valid
    if frames[0] is None:
        # edge case: fill forward from first valid
        for i in range(nframes):
            if frames[i] is not None:
                for j in range(i):
                    frames[j] = frames[i]
                break

    video = torch.stack(frames)  # T, C, H, W
    logger.info(
        f"pyav:  {video_path=}, clip=[{clip_start_sec:.1f}s, {clip_end_sec}s], "
        f"full_frames={total_frames_full}, clip_frames={clip_total_frames}, "
        f"{video_fps=}, {nframes=}, time={time.time() - st:.3f}s"
    )
    return video, sample_fps


def is_decord_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("decord") is not None


def _read_video_decord(
    ele: dict,
) -> (torch.Tensor, float):
    """read video using decord.VideoReader

    Args:
        ele (dict): a dict contains the configuration of video.
        support keys:
            - video: the path of video. support "file://", "http://", "https://" and local path.
            - video_start: the start time of video.
            - video_end: the end time of video.
    Returns:
        torch.Tensor: the video tensor with shape (T, C, H, W).
    """
    import decord

    video_path = ele["video"]
    st = time.time()
    vr = decord.VideoReader(video_path)
    # TODO: support start_pts and end_pts
    if "video_start" in ele or "video_end" in ele:
        raise NotImplementedError(
            "not support start_pts and end_pts in decord for now."
        )
    total_frames, video_fps = len(vr), vr.get_avg_fps()
    logger.info(
        f"decord:  {video_path=}, {total_frames=}, {video_fps=}, time={time.time() - st:.3f}s"
    )
    nframes = smart_nframes(ele, total_frames=total_frames, video_fps=video_fps)
    idx = torch.linspace(0, total_frames - 1, nframes).round().long().tolist()
    video = vr.get_batch(idx).asnumpy()
    video = torch.tensor(video).permute(0, 3, 1, 2)  # Convert to TCHW format
    sample_fps = nframes / max(total_frames, 1e-6) * video_fps
    return video, sample_fps


VIDEO_READER_BACKENDS = {
    "pyav": _read_video_pyav,
    "decord": _read_video_decord,
    "torchvision": _read_video_torchvision,
}

FORCE_QWENVL_VIDEO_READER = os.getenv("FORCE_QWENVL_VIDEO_READER", None)


@lru_cache(maxsize=1)
def get_video_reader_backend() -> str:
    if FORCE_QWENVL_VIDEO_READER is not None:
        video_reader_backend = FORCE_QWENVL_VIDEO_READER
    elif is_pyav_available():
        video_reader_backend = "pyav"
    elif is_decord_available():
        video_reader_backend = "decord"
    else:
        video_reader_backend = "torchvision"
    print(f"qwen-vl-utils using {video_reader_backend} to read video.", file=sys.stderr)
    return video_reader_backend


def fetch_video(
    ele: dict, image_factor: int = IMAGE_FACTOR, return_video_sample_fps: bool = False
) -> torch.Tensor | list[Image.Image]:
    if isinstance(ele["video"], str):
        video_reader_backend = get_video_reader_backend()
        video, sample_fps = None, None
        try:
            video, sample_fps = VIDEO_READER_BACKENDS[video_reader_backend](ele)
        except Exception as e:
            logger.warning(
                f"video_reader_backend {video_reader_backend} error, "
                f"fallback to torchvision, msg: {e}"
            )
        if video is None and video_reader_backend != "torchvision":
            video, sample_fps = VIDEO_READER_BACKENDS["torchvision"](ele)

        nframes, _, height, width = video.shape

        ## resize
        min_resize_edge = 8 * 28
        min_edge = min(height, width)
        if min_edge == height:
            resized_height = min_resize_edge
            resized_width = resized_height * min(width / height, 2)
        else:
            resized_width = min_resize_edge
            resized_height = resized_width * min(height / width, 2)
        resized_height, resized_width = smart_resize(
            resized_height,
            resized_width,
            factor=image_factor,
        )
        video = transforms.functional.resize(
            video,
            [resized_height, resized_width],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        ).float()
        if return_video_sample_fps:
            return video, sample_fps
        return video
    else:
        assert isinstance(ele["video"], (list, tuple))
        process_info = ele.copy()
        process_info.pop("type", None)
        process_info.pop("video", None)
        images = [
            fetch_image(
                {"image": video_element, **process_info}, size_factor=image_factor
            )
            for video_element in ele["video"]
        ]
        nframes = ceil_by_factor(len(images), FRAME_FACTOR)
        if len(images) < nframes:
            images.extend([images[-1]] * (nframes - len(images)))
        if return_video_sample_fps:
            return images, process_info.pop("fps", 2.0)
        return images


def extract_vision_info(conversations: list[dict] | list[list[dict]]) -> list[dict]:
    vision_infos = []
    if isinstance(conversations[0], dict):
        conversations = [conversations]
    for conversation in conversations:
        for message in conversation:
            if isinstance(message["content"], list):
                for ele in message["content"]:
                    if (
                        "image" in ele
                        or "image_url" in ele
                        or "video" in ele
                        or ele["type"] in ("image", "image_url", "video")
                    ):
                        vision_infos.append(ele)
    return vision_infos


def process_vision_info(
    conversations: list[dict] | list[list[dict]],
    return_video_kwargs: bool = False,
) -> tuple[
    list[Image.Image] | None,
    list[torch.Tensor | list[Image.Image]] | None,
    Optional[dict],
]:

    vision_infos = extract_vision_info(conversations)
    # Read images or videos
    image_inputs = []
    video_inputs = []
    video_sample_fps_list = []
    for vision_info in vision_infos:
        if "image" in vision_info or "image_url" in vision_info:
            image_inputs.append(fetch_image(vision_info))
        elif "video" in vision_info:
            video_input, video_sample_fps = fetch_video(
                vision_info, return_video_sample_fps=True
            )
            video_sample_fps_list.append(video_sample_fps)
            video_inputs.append(video_input)
        else:
            raise ValueError("image, image_url or video should in content.")
    if len(image_inputs) == 0:
        image_inputs = None
    if len(video_inputs) == 0:
        video_inputs = None
    if return_video_kwargs:
        return image_inputs, video_inputs, {"fps": video_sample_fps_list}
    return image_inputs, video_inputs

