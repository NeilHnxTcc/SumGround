"""Preprocess video datasets into cached Qwen2.5-VL model inputs."""
import os
import json
import torch
import argparse
import pickle
from pathlib import Path
from datasets import Dataset, DatasetDict
import numpy as np
# from qwen_vl_utils import process_vision_info
from src.utils.vision_process_v4 import process_vision_info
from transformers import AutoProcessor
from tqdm import tqdm
import multiprocessing as mp

def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess video dataset for Qwen-VL model")
    parser.add_argument("--model_name", type=str, default=os.environ.get("MODEL_NAME_OR_PATH", "Qwen/Qwen2.5-VL-7B-Instruct"),
                        help="Path to the pretrained model")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Dataset name to be preprocessed")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="Number of worker processes for multiprocessing")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Custom output directory. Defaults to ./{dataset}_preprocessed_data")
    parser.add_argument("--reverse", action="store_true",
                        help="Process videos in reverse order (useful for running two parallel processes)")
    parser.add_argument("--split", type=str, default="train",
                        help="Data split to preprocess: train, val, or test (default: train)")
    return parser.parse_args()

# Global worker state (initialized once per worker process via pool initializer)
_worker_processor = None
_worker_model_name = None

def _worker_init(model_name: str):
    """Called once when each worker process starts. Load processor into global."""
    global _worker_processor, _worker_model_name
    _worker_model_name = model_name
    # Force pyav backend in spawned workers to avoid decord crash under multiprocessing
    os.environ["FORCE_QWENVL_VIDEO_READER"] = "pyav"
    _worker_processor = AutoProcessor.from_pretrained(model_name)


def preprocess_single_video(task_args): # Accept task arguments as a single tuple/list
    video_key, video_path, example_output_dir, target_fps, video_start, video_end = task_args # Unpack task args
    processor = _worker_processor  # use the per-worker cached processor
    try:
        video_pt = os.path.join(example_output_dir, "video_inputs.pt")
        video_kwargs_json = os.path.join(example_output_dir, "video_kwargs.json")

        #---------------------------------hnx-start---------------------------------
        if os.path.exists(video_pt) and os.path.exists(video_kwargs_json):
            # If target fps is specified (e.g., ego4d_nlq/naq), cache must match it.
            fps_matched = True
            if target_fps is not None:
                try:
                    with open(video_kwargs_json, "r", encoding="utf-8") as f:
                        vk = json.load(f)
                    cached_fps = vk.get("fps", None)
                    if isinstance(cached_fps, list):
                        cached_fps = cached_fps[0] if len(cached_fps) > 0 else None
                    fps_matched = (cached_fps is not None and abs(float(cached_fps) - float(target_fps)) < 0.01)
                except (TypeError, ValueError, Exception):
                    fps_matched = False

            if fps_matched:
                # Cache hit: skip reprocessing
                return {
                    "video_key": video_key,
                    "preprocessed_path": example_output_dir,
                    "status": "success"
                }
        #---------------------------------hnx-end---------------------------------
        image_inputs, video_inputs, video_kwargs, fps_inputs = preprocess_video_inner(
            video_path, processor, fps=target_fps,
            video_start=video_start, video_end=video_end,
        )

        os.makedirs(example_output_dir, exist_ok=True)

        # torch.save(image_inputs, os.path.join(example_output_dir, "image_inputs.pt"))
        torch.save(video_inputs, video_pt)
        with open(video_kwargs_json, 'w') as f:
            json.dump(video_kwargs, f)

        return {
            "video_key": video_key,
            "preprocessed_path": example_output_dir,
            "status": "success"
        }
    except Exception as e:
        print(f"Warning: Preprocessing failed for video {video_path}, skipping. Error: {e}")
        return {
            "video_key": video_key,
            "video_path": video_path,
            "status": "failed",
            "error": str(e)
        }


def preprocess_video_inner(video_path, processor, fps=None, video_start=None, video_end=None):
    video_ele = {"type": "video", "video": video_path}
    if fps is not None:
        video_ele["fps"] = float(fps)
    if video_start is not None:
        video_ele["video_start"] = float(video_start)
    if video_end is not None:
        video_ele["video_end"] = float(video_end)
    messages = [
        {"role": "user", "content": [
                video_ele,
            ]
        },
    ]
    #---------------------------------hnx-start---------------------------------
    # image_inputs, video_inputs, video_kwargs = process_vision_info([messages], return_video_kwargs=True)
    # fps_inputs = video_kwargs['fps']
    
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        [messages], return_video_kwargs=True
    )
    fps_inputs = video_kwargs['fps']
    #---------------------------------hnx-end---------------------------------
    return image_inputs, video_inputs, video_kwargs, fps_inputs


def load_data_compatible(file_path, dataset_name=None, video_folder=None):
    """
    Return a unified dict:
    {
      video_id: {
        "timestamps": [[s, e], ...],
        "sentences": [str, ...],
        "duration": float,
        # optional: "video_path": ...
      },
      ...
    }
    """
    p = Path(file_path)
    dataset_name = (dataset_name or "").lower()

    # 0) Dataset-specific parsers used by videomind sub_classes.

    # ---------- charades_sta ----------
    # Annotation: .txt, each line  "<vid> <start> <end>##<sentence>"
    # Duration:   durations.json in same directory
    if dataset_name == "charades_sta":
        duration_path = p.parent / "durations.json"
        if not duration_path.exists():
            raise FileNotFoundError(f"charades_sta durations.json not found: {duration_path}")
        with duration_path.open("r", encoding="utf-8") as f:
            durations = json.load(f)

        out = {}
        with p.open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or "##" not in line:
                    continue
                info, sentence = line.split("##", 1)
                parts = info.split()
                if len(parts) != 3:
                    continue
                vid, s, e = parts
                if vid not in durations:
                    continue
                sentence = sentence.strip().lower()
                if sentence.endswith("."):
                    sentence = sentence[:-1]
                if not sentence:
                    continue
                try:
                    ts = [float(s), float(e)]
                    duration = float(durations[vid])
                except (TypeError, ValueError):
                    continue
                if vid not in out:
                    out[vid] = {"timestamps": [], "sentences": [], "duration": duration}
                out[vid]["timestamps"].append(ts)
                out[vid]["sentences"].append(sentence)
        return out

    # ---------- qvhighlights ----------
    # Annotation: .jsonl, keys: vid, qid, duration, query, relevant_windows (multi-span)
    if dataset_name == "qvhighlights":
        out = {}
        with p.open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                item = json.loads(line)
                vid = str(item.get("vid", ""))
                duration = item.get("duration", None)
                query = str(item.get("query", "")).strip().lower()
                if query.endswith("."):
                    query = query[:-1]
                if not vid or duration is None or not query:
                    continue
                windows = item.get("relevant_windows", [])
                if not isinstance(windows, list) or len(windows) == 0:
                    continue
                for span in windows:
                    if not isinstance(span, (list, tuple)) or len(span) != 2:
                        continue
                    try:
                        s, e = float(span[0]), float(span[1])
                        if e <= s:
                            continue
                    except (TypeError, ValueError):
                        continue
                    if vid not in out:
                        out[vid] = {"timestamps": [], "sentences": [], "duration": float(duration)}
                    out[vid]["timestamps"].append([s, e])
                    out[vid]["sentences"].append(query)
        return out

    # ---------- activitynet_captions ----------
    # Annotation: .json  { vid: { sentences: [...], timestamps: [[s,e], ...] } }
    # Duration:   data/activitynet/durations.json
    if dataset_name == "activitynet_captions":
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        # Try to load external durations file
        duration_path = p.parent.parent / "activitynet" / "durations.json"
        durations = {}
        if duration_path.exists():
            with duration_path.open("r", encoding="utf-8") as f:
                durations = json.load(f)

        out = {}
        for vid, meta in raw.items():
            if not isinstance(meta, dict):
                continue
            sentences = meta.get("sentences", [])
            timestamps = meta.get("timestamps", [])
            # Duration: prefer external durations, fallback to annotation
            dur = durations.get(vid, meta.get("duration", None))
            if dur is None:
                continue

            ts_list, sent_list = [], []
            for sent, span in zip(sentences, timestamps):
                if not isinstance(span, (list, tuple)) or len(span) != 2:
                    continue
                try:
                    s, e = float(span[0]), float(span[1])
                    if e <= s:
                        continue
                except (TypeError, ValueError):
                    continue
                sent = str(sent).strip().lower()
                if sent.endswith("."):
                    sent = sent[:-1]
                if not sent:
                    continue
                ts_list.append([s, e])
                sent_list.append(sent)
            if not ts_list:
                continue
            out[vid] = {"timestamps": ts_list, "sentences": sent_list, "duration": float(dur)}
        return out

    # ---------- ego4d_nlq ----------
    # Annotation: .jsonl, keys: vid (clip_uid), video_uid, duration, query, relevant_windows
    # Key by clip_uid (vid) and store video_uid + clip offset so process_split can
    # seek to the clip time range in the full video and preprocess only the clip.
    if dataset_name == "ego4d_nlq":
        # Load clip offsets from NLQ original annotation
        _nlq_ori_dir = Path(os.environ.get("EGO4D_NLQ_ORI_DIR", "data/ego4d_nlq/ego4d_ori_data"))
        _split_name = "val" if "val" in str(p) else "train"
        _nlq_ori_path = _nlq_ori_dir / f"nlq_{_split_name}.json"
        _clip_offsets = {}
        if _nlq_ori_path.exists():
            with _nlq_ori_path.open("r", encoding="utf-8") as _f:
                _nlq_ori = json.load(_f)
            for _v in _nlq_ori.get("videos", []):
                _vuid = _v["video_uid"]
                for _c in _v.get("clips", []):
                    _clip_offsets[_c["clip_uid"]] = {
                        "video_uid": _vuid,
                        "video_start_sec": float(_c.get("video_start_sec", 0)),
                        "video_end_sec": float(_c.get("video_end_sec", 0)),
                    }
            print(f"[ego4d_nlq] Loaded {len(_clip_offsets)} clip offsets from {_nlq_ori_path}")
        else:
            print(f"[ego4d_nlq] WARNING: {_nlq_ori_path} not found, cannot load clip offsets")

        out = {}
        with p.open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                item = json.loads(line)
                # Use clip_uid (vid) as the key — preprocess per clip, not per video
                clip_uid = str(item.get("vid", ""))
                video_uid = str(item.get("video_uid", "") or clip_uid)
                duration = item.get("duration", None)
                query = str(item.get("query", "")).strip().lower()
                if query.endswith("."):
                    query = query[:-1]
                if not clip_uid or duration is None or not query:
                    continue
                windows = item.get("relevant_windows", [])
                if not isinstance(windows, list) or len(windows) == 0:
                    continue
                span = windows[0]
                if not isinstance(span, (list, tuple)) or len(span) != 2:
                    continue
                try:
                    s, e = float(span[0]), float(span[1])
                    if e <= s:
                        continue
                except (TypeError, ValueError):
                    continue
                if clip_uid not in out:
                    clip_off = _clip_offsets.get(clip_uid, {})
                    out[clip_uid] = {
                        "timestamps": [],
                        "sentences": [],
                        "duration": float(duration),
                        # video_uid is needed to find the actual video file in v2_packed
                        "video_uid": clip_off.get("video_uid", video_uid),
                        # clip time range within the full video (for seek-based extraction)
                        "video_start_sec": clip_off.get("video_start_sec", None),
                        "video_end_sec": clip_off.get("video_end_sec", None),
                    }
                out[clip_uid]["timestamps"].append([s, e])
                out[clip_uid]["sentences"].append(query)
        return out

    # ---------- tacos ----------
    # Annotation: .jsonl, keys: vid, duration, query, relevant_windows (single-span)
    # Video:      {vid}-cam-002.avi
    if dataset_name == "tacos":
        out = {}
        with p.open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                item = json.loads(line)
                vid = str(item.get("vid", ""))
                duration = item.get("duration", None)
                query = str(item.get("query", "")).strip().lower()
                if query.endswith("."):
                    query = query[:-1]
                if not vid or duration is None or not query:
                    continue
                windows = item.get("relevant_windows", [])
                if not isinstance(windows, list) or len(windows) == 0:
                    continue
                span = windows[0]
                if not isinstance(span, (list, tuple)) or len(span) != 2:
                    continue
                try:
                    s, e = float(span[0]), float(span[1])
                    if e <= s:
                        continue
                except (TypeError, ValueError):
                    continue
                if vid not in out:
                    out[vid] = {"timestamps": [], "sentences": [], "duration": float(duration)}
                out[vid]["timestamps"].append([s, e])
                out[vid]["sentences"].append(query)
        return out

    if dataset_name == "coin":
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        db = raw.get("database", {}) if isinstance(raw, dict) else {}
        out = {}
        for vid, meta in db.items():
            if not isinstance(meta, dict):
                continue
            if meta.get("subset") != "training":
                continue
            duration = meta.get("duration", None)
            if duration is None:
                continue

            ts_list, sent_list = [], []
            for item in meta.get("annotation", []):
                if not isinstance(item, dict):
                    continue
                seg = item.get("segment", None)
                label = item.get("label", "")
                if not isinstance(seg, (list, tuple)) or len(seg) != 2:
                    continue
                try:
                    s, e = float(seg[0]), float(seg[1])
                    if e <= s:
                        continue
                except (TypeError, ValueError):
                    continue
                sent = str(label).strip().lower()
                if sent.endswith("."):
                    sent = sent[:-1]
                if not sent:
                    continue
                ts_list.append([s, e])
                sent_list.append(sent)

            if not ts_list:
                continue
            out[vid] = {
                "timestamps": ts_list,
                "sentences": sent_list,
                "duration": float(duration),
            }
        return out

    if dataset_name == "didemo":
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        duration_path = p.parent / "durations.json"
        if not duration_path.exists():
            raise FileNotFoundError(f"didemo durations.json not found: {duration_path}")
        with duration_path.open("r", encoding="utf-8") as f:
            durations = json.load(f)

        out = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            vid = str(item.get("video", "")).split(".")[0]
            if not vid or vid not in durations:
                continue

            times = item.get("times", None)
            if not isinstance(times, list) or len(times) == 0:
                continue
            try:
                # Align with videomind/dataset/sub_classes/didemo.py
                span = np.array(times).mean(axis=0).tolist()
                span = [round(float(span[0]) * 5), round((float(span[1]) + 1) * 5)]
                if span[1] <= span[0]:
                    continue
            except Exception:
                continue

            sent = str(item.get("description", "")).strip().lower()
            if sent.endswith("."):
                sent = sent[:-1]
            if not sent:
                continue

            if vid not in out:
                out[vid] = {
                    "timestamps": [],
                    "sentences": [],
                    "duration": float(durations[vid]),
                }
            out[vid]["timestamps"].append(span)
            out[vid]["sentences"].append(sent)
        return out

    if dataset_name == "hirest":
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        out = {}
        for query, videos in raw.items():
            if not isinstance(videos, dict):
                continue
            for video_name, meta in videos.items():
                if not isinstance(meta, dict):
                    continue
                if not meta.get("relevant", False) or not meta.get("clip", False):
                    continue

                vid = str(video_name).split(".")[0]
                duration = meta.get("v_duration", None)
                bounds = meta.get("bounds", None)
                if duration is None:
                    continue

                if vid not in out:
                    out[vid] = {
                        "timestamps": [],
                        "sentences": [],
                        "duration": float(duration),
                        "video_path": os.path.join(video_folder, video_name) if video_folder else None,
                    }

                # Main query + bounds
                if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                    try:
                        s, e = float(bounds[0]), float(bounds[1])
                        if e > s:
                            q = str(query).strip().lower()
                            if q.endswith("."):
                                q = q[:-1]
                            if q:
                                out[vid]["timestamps"].append([s, e])
                                out[vid]["sentences"].append(q)
                    except (TypeError, ValueError):
                        pass

                # Step-level annotations (heading + absolute_bounds)
                for step in meta.get("steps", []):
                    if not isinstance(step, dict):
                        continue
                    seg = step.get("absolute_bounds", None)
                    heading = str(step.get("heading", "")).strip().lower()
                    if heading.endswith("."):
                        heading = heading[:-1]
                    if not heading:
                        continue
                    if not isinstance(seg, (list, tuple)) or len(seg) != 2:
                        continue
                    try:
                        s, e = float(seg[0]), float(seg[1])
                        if e <= s:
                            continue
                    except (TypeError, ValueError):
                        continue
                    out[vid]["timestamps"].append([s, e])
                    out[vid]["sentences"].append(heading)

        # Remove empty videos after filtering
        out = {k: v for k, v in out.items() if len(v["timestamps"]) > 0}
        return out

    if dataset_name == "momentor":
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)

        duration_path = p.parent / "videos_selected_duration.json"
        if not duration_path.exists():
            raise FileNotFoundError(
                f"momentor duration map not found: {duration_path}. "
                f"Please generate it first."
            )
        with duration_path.open("r", encoding="utf-8") as f:
            duration_map = json.load(f)

        out = {}
        for video_name, value in raw.items():
            if not isinstance(value, dict) or "segment_locate_data" not in value:
                continue
            duration = (
                duration_map.get(video_name)
                or duration_map.get(video_name + ".mp4")
                or duration_map.get(Path(video_name).stem)
            )
            if duration is None:
                continue

            ts_list, sent_list = [], []
            for sample in value.get("segment_locate_data", []):
                if not isinstance(sample, dict):
                    continue
                variables = sample.get("variables", {})
                if not isinstance(variables, dict):
                    continue
                seg = variables.get("moment", None)
                sent = str(variables.get("content", "")).strip().lower()
                if sent.endswith("."):
                    sent = sent[:-1]
                if not sent:
                    continue
                if not isinstance(seg, (list, tuple)) or len(seg) != 2:
                    continue
                try:
                    s, e = float(seg[0]), float(seg[1])
                    if e <= s:
                        continue
                except (TypeError, ValueError):
                    continue
                ts_list.append([s, e])
                sent_list.append(sent)

            if not ts_list:
                continue
            out[video_name] = {
                "timestamps": ts_list,
                "sentences": sent_list,
                "duration": float(duration),
            }
        return out

    if dataset_name == "ego4d_naq":
        # NAQ: keys are clip_uid.  We output per clip_uid (same as ego4d_nlq).
        # exact_times are already clip-relative seconds — keep them as-is.
        # We carry video_uid + video_start_sec / video_end_sec so that
        # process_split() can find the video file and pyav-seek to the clip range.
        ego4d_json = p.parent.parent / "ego4d" / "ego4d.json"
        if not ego4d_json.exists():
            from pathlib import Path as _P
            _fixed = _P(os.environ.get("EGO4D_JSON", "data/ego4d/ego4d.json"))
            if _fixed.exists():
                ego4d_json = _fixed
        clip_map = {}
        if ego4d_json.exists():
            with ego4d_json.open("r", encoding="utf-8") as _f:
                _ego4d = json.load(_f)
            for _c in _ego4d.get("clips", []):
                _cuid = _c.get("clip_uid")
                if _cuid:
                    clip_map[_cuid] = _c
            print(f"[ego4d_naq] Loaded {len(clip_map)} clips from ego4d.json")
        else:
            print(f"[ego4d_naq] WARNING: ego4d.json not found at {ego4d_json}")

        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        out = {}
        for clip_uid, meta in raw.items():
            if not isinstance(meta, dict):
                continue
            fps = meta.get("fps", None)
            num_frames = meta.get("num_frames", None)
            exact_times = meta.get("exact_times", [])
            sentences = meta.get("sentences", [])

            # resolve to video_uid and clip offset
            clip_info = clip_map.get(clip_uid, {})
            video_uid = clip_info.get("video_uid", clip_uid)  # fallback to clip_uid
            video_start_sec = float(clip_info.get("video_start_sec", 0.0))
            video_end_sec = clip_info.get("video_end_sec", None)

            # duration: clip duration (not full video)
            if video_end_sec is not None:
                clip_duration = float(video_end_sec) - video_start_sec
            else:
                try:
                    clip_duration = float(num_frames) / float(fps)
                except (TypeError, ValueError, ZeroDivisionError):
                    continue

            ts_list, sent_list = [], []
            for span, sentence in zip(exact_times, sentences):
                if not isinstance(span, (list, tuple)) or len(span) != 2:
                    continue
                try:
                    # Keep clip-relative timestamps (NO offset to video-absolute)
                    s = float(span[0])
                    e = float(span[1])
                    if e <= s:
                        continue
                except (TypeError, ValueError):
                    continue

                sent = str(sentence).strip().lower()
                if sent.endswith("."):
                    sent = sent[:-1]
                if "#unsure" in sent:
                    continue
                if not sent:
                    continue

                ts_list.append([round(s, 3), round(e, 3)])
                sent_list.append(sent)

            if not ts_list:
                continue
            # Key by clip_uid (not video_uid) — one entry per clip
            out[clip_uid] = {
                "timestamps": ts_list,
                "sentences": sent_list,
                "duration": clip_duration,
                "video_uid": video_uid,
                "video_start_sec": video_start_sec,
                "video_end_sec": float(video_end_sec) if video_end_sec is not None else None,
            }
        return out

    # 1) JSON 格式
    if p.is_file() and p.suffix.lower() == ".json":
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)

        # 1.1 YouCook2 原始标注格式:
        # {
        #   "database": {
        #      "<vid>": {"subset": "training"/"validation", "duration": float,
        #                "annotations": [{"segment":[s,e], "sentence": "..."}]}
        #   }
        # }
        if isinstance(data, dict) and "database" in data and isinstance(data["database"], dict):
            out = {}
            for vid, meta in data["database"].items():
                if not isinstance(meta, dict):
                    continue
                if meta.get("subset") != "training":
                    continue

                duration = meta.get("duration", None)
                annos = meta.get("annotations", [])
                if duration is None or not isinstance(annos, list):
                    continue

                ts_list, sent_list = [], []
                for item in annos:
                    if not isinstance(item, dict):
                        continue
                    seg = item.get("segment", None)
                    sent = item.get("sentence", "")
                    if not isinstance(seg, (list, tuple)) or len(seg) != 2:
                        continue
                    try:
                        s, e = float(seg[0]), float(seg[1])
                        if e <= s:
                            continue
                    except (TypeError, ValueError):
                        continue

                    sent = str(sent).strip().lower()
                    if sent.endswith("."):
                        sent = sent[:-1]
                    if len(sent) == 0:
                        continue

                    ts_list.append([s, e])
                    sent_list.append(sent)

                if len(ts_list) == 0:
                    continue

                out[vid] = {
                    "timestamps": ts_list,
                    "sentences": sent_list,
                    "duration": float(duration),
                }
            return out

        # 1.2 统一格式 JSON（已是 {video_id: {timestamps/sentences/duration}}）
        if isinstance(data, dict):
            return data
        raise ValueError(f"JSON 顶层应为 dict, got {type(data)}")

    # 2) Charades-STA 文本格式:
    # 每行: "<vid> <start> <end>##<sentence>"
    # 时长默认读取同目录 durations.json
    if p.is_file() and p.suffix.lower() == ".txt":
        duration_path = p.parent / "durations.json"
        if not duration_path.exists():
            raise FileNotFoundError(
                f"检测到 txt 标注文件，但未找到 durations.json: {duration_path}"
            )

        with duration_path.open("r", encoding="utf-8") as f:
            durations = json.load(f)

        data = {}
        with p.open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                if "##" not in line:
                    continue

                info, sentence = line.split("##", 1)
                parts = info.split()
                if len(parts) != 3:
                    continue

                vid, s, e = parts
                if vid not in durations:
                    continue

                sentence = sentence.strip().lower()
                if sentence.endswith("."):
                    sentence = sentence[:-1]
                if len(sentence) == 0:
                    continue

                try:
                    ts = [float(s), float(e)]
                    duration = float(durations[vid])
                except (TypeError, ValueError):
                    continue

                if vid not in data:
                    data[vid] = {
                        "timestamps": [],
                        "sentences": [],
                        "duration": duration,
                    }
                data[vid]["timestamps"].append(ts)
                data[vid]["sentences"].append(sentence)

        return data

    # 3) QueryD 四文件格式
    # 允许 file_path 传目录，或传到 train_list.txt 所在目录下任意文件
    base = p if p.is_dir() else p.parent
    vid_path = base / "train_list.txt"
    query_path = base / "raw_captions_combined_filtered-v2.pkl"
    span_path = base / "times_captions_combined_filtered-v2.pkl"
    duration_path = base / "durations.json"

    if not (vid_path.exists() and query_path.exists() and span_path.exists() and duration_path.exists()):
        raise FileNotFoundError(
            f"无法识别数据格式: {file_path}\n"
            f"若是 QueryD，请确保目录下有 train_list.txt / raw_captions_combined_filtered-v2.pkl / "
            f"times_captions_combined_filtered-v2.pkl / durations.json"
        )

    with vid_path.open("r", encoding="utf-8") as f:
        vids = [x.strip() for x in f if x.strip()]
    with query_path.open("rb") as f:
        queries = pickle.load(f)
    with span_path.open("rb") as f:
        spans = pickle.load(f)
    with duration_path.open("r", encoding="utf-8") as f:
        durations = json.load(f)

    data = {}
    for vid in vids:
        # 对齐 queryd.py: video_name = vid[6:]
        video_name = vid[6:] if len(vid) > 6 else vid
        if video_name not in durations:
            continue
        if vid not in queries or vid not in spans:
            continue

        sent_list, ts_list = [], []
        for q, sp in zip(queries[vid], spans[vid]):
            sentence = " ".join(q) if isinstance(q, (list, tuple)) else str(q)
            sentence = sentence.strip().lower()
            if sentence.endswith("."):
                sentence = sentence[:-1]

            if not isinstance(sp, (list, tuple)) or len(sp) != 2:
                continue

            ts_list.append([float(sp[0]), float(sp[1])])
            sent_list.append(sentence)

        if len(sent_list) == 0:
            continue

        data[video_name] = {
            "timestamps": ts_list,
            "sentences": sent_list,
            "duration": float(durations[video_name]),
        }

    return data


def build_video_path_index(video_folder: str, exts: tuple = (".mp4",)) -> dict:
    """递归扫描 video_folder，构建 {filename_stem: full_path} 映射。
    
    用于处理视频文件分散在多层子目录中的情况（如 ego4d v2_packed）。
    """
    index = {}
    for root, dirs, files in os.walk(video_folder):
        for fname in files:
            if fname.lower().endswith(exts):
                stem = os.path.splitext(fname)[0]
                if stem not in index:
                    index[stem] = os.path.join(root, fname)
    print(f"[build_video_path_index] Indexed {len(index)} video files from {video_folder}")
    return index


def process_split(file_path, split_name, video_folder, output_dir, processor=None, num_workers=8, dataset_name=None, reverse=False):
    output_split_dir = os.path.join(output_dir, split_name)
    os.makedirs(output_split_dir, exist_ok=True)
    video_cache_dir = os.path.join(output_split_dir, "videos")
    os.makedirs(video_cache_dir, exist_ok=True)



    data = load_data_compatible(file_path, dataset_name=dataset_name, video_folder=video_folder)
    target_fps = 2.0 if (dataset_name or "").lower() in ("ego4d_nlq", "ego4d_naq") else None

    # 对 ego4d 数据集，预构建视频路径索引（视频分散在多层子目录中）
    _ego4d_datasets = ("ego4d_nlq", "ego4d_naq")
    video_path_index = None
    if (dataset_name or "").lower() in _ego4d_datasets:
        video_path_index = build_video_path_index(video_folder)

    sentence_metas = []
    tasks_map = {}

    for video_id, video_data in data.items():
        # For ego4d_nlq (clip-level keys), video files are stored by video_uid.
        # Use video_uid from the data dict to locate the actual video file.
        video_uid = video_data.get("video_uid", None)
        video_filename_base = video_uid if video_uid else video_id

        video_path = video_data.get('video_path', None)
        if video_path is None:
            # TACoS: video files are named {vid}-cam-002.avi
            if (dataset_name or "").lower() == "tacos":
                candidate_path = os.path.join(video_folder, f"{video_filename_base}-cam-002.avi")
                if os.path.isfile(candidate_path):
                    video_path = candidate_path
            elif video_path_index is not None:
                # ego4d: 使用预构建的路径索引查找（按 video_uid）
                video_path = video_path_index.get(video_filename_base, None)
            else:
                for ext in ['mp4', 'mkv', 'webm', 'avi']:
                    candidate_path = os.path.join(video_folder, f"{video_filename_base}.{ext}")
                    if os.path.isfile(candidate_path):
                        video_path = candidate_path
                        break
        if video_path is None:
            print(f"Warning: Video file not found for ID: {video_id} (video_filename_base={video_filename_base})")
            continue

        # video_key = clip_uid for ego4d_nlq, video_uid for others
        video_key = str(video_id).replace('/', '_')
        example_output_dir = os.path.join(video_cache_dir, video_key)

        # Extract clip time range (ego4d clip-level preprocess)
        v_start = video_data.get("video_start_sec", None)
        v_end = video_data.get("video_end_sec", None)

        if video_key not in tasks_map:
            tasks_map[video_key] = (video_key, video_path, example_output_dir, target_fps, v_start, v_end)

        duration = float(video_data['duration'])
        for sentence_id, (timestamps, sentence) in enumerate(zip(video_data['timestamps'], video_data['sentences'])):
            try:
                sentence = sentence.strip().lower()
            except:
                import pdb; pdb.set_trace()
            if sentence.endswith("."):
                sentence = sentence[:-1]

            solution = (timestamps[0] / duration, timestamps[1] / duration)
            sentence_metas.append({
                "video_key": video_key,
                "problem": sentence,
                "solution": solution,
                "duration": duration,
            })

    # ---- Pre-filter cached videos in the main process ----
    # Avoid sending cache-hit tasks to worker pool entirely (saves IPC overhead).
    video_path_map = {}
    pending_tasks = []
    for task in tasks_map.values():
        video_key, video_path, example_output_dir, t_fps, _vs, _ve = task
        video_pt = os.path.join(example_output_dir, "video_inputs.pt")
        video_kwargs_json = os.path.join(example_output_dir, "video_kwargs.json")
        cache_hit = False
        if os.path.exists(video_pt) and os.path.exists(video_kwargs_json):
            fps_matched = True
            if t_fps is not None:
                try:
                    with open(video_kwargs_json, "r", encoding="utf-8") as f:
                        vk = json.load(f)
                    cached_fps = vk.get("fps", None)
                    if isinstance(cached_fps, list):
                        cached_fps = cached_fps[0] if cached_fps else None
                    fps_matched = cached_fps is not None and abs(float(cached_fps) - float(t_fps)) < 0.01
                except Exception:
                    fps_matched = False
            if fps_matched:
                cache_hit = True
                video_path_map[video_key] = example_output_dir
        if not cache_hit:
            pending_tasks.append(task)

    cached_count = len(video_path_map)
    print(f"[resume] {cached_count} videos already cached, {len(pending_tasks)} remaining to process.")

    if reverse:
        pending_tasks = list(reversed(pending_tasks))
        print(f"[reverse] Processing videos in reverse order.")

    failed_count = 0
    if pending_tasks:
        pbar = tqdm(total=len(pending_tasks), desc=f"Preprocessing unique videos for {split_name}",
                    initial=0)
        with mp.Pool(
            processes=num_workers,
            initializer=_worker_init,
            initargs=(MODEL_NAME,),
        ) as pool:
            for result in pool.imap_unordered(preprocess_single_video, pending_tasks, chunksize=1):
                pbar.update(1)
                if result['status'] == 'success':
                    video_path_map[result['video_key']] = result['preprocessed_path']
                else:
                    failed_count += 1
        pbar.close()
    else:
        print(f"All videos already cached for split '{split_name}', skipping Pool.")

    successful_examples = []
    for meta in sentence_metas:
        if meta["video_key"] not in video_path_map:
            continue
        successful_examples.append({
            "problem": meta["problem"],
            "solution": meta["solution"],
            "preprocessed_path": video_path_map[meta["video_key"]],
            "duration": meta["duration"],
            "status": "success",
        })

    print(
        f"Preprocessing for split '{split_name}' finished. Failed videos: {failed_count}, "
        f"Successful videos: {len(video_path_map)}, Successful samples: {len(successful_examples)}"
    )

    return Dataset.from_list(successful_examples)


def preprocess_dataset_and_save(dataset_path, video_folder, output_dir, num_workers=8, dataset_name=None, reverse=False, split="train"):
    os.makedirs(output_dir, exist_ok=True)
    dataset = process_split(
        dataset_path, split, video_folder, output_dir, None, num_workers,
        dataset_name=dataset_name, reverse=reverse)
    return dataset


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    args = parse_args()
    MODEL_NAME = args.model_name
    

    # Setup output directory
    output_dir = args.output_dir if args.output_dir else f"./{args.dataset}_preprocessed_data"


    # get dataset_path and video_folder according to dataset and split

    dataset_key = args.dataset.lower()
    split = args.split.lower()

    # Two-level mapping: { dataset_key: { split: (dataset_path, video_folder) } }
    # Only commonly used splits are listed; extend as needed.
    EGO4D_V2_PACKED = os.environ.get("EGO4D_VIDEO_ROOT", "./data/ego4d/v2_packed/all_data")

    DATASET_PATHS = {
        "charades_sta": {
            "train": ("./data/charades_sta/charades_sta_train.txt", "./data/charades_sta/videos"),
            "test":  ("./data/charades_sta/charades_sta_test.txt",  "./data/charades_sta/videos"),
        },
        "qvhighlights": {
            "train": ("./data/qvhighlights/highlight_train_release.jsonl", "./data/qvhighlights/videos"),
            "val":   ("./data/qvhighlights/highlight_val_release.jsonl",   "./data/qvhighlights/videos"),
        },
        "activitynet_captions": {
            "train": ("./data/activitynet_captions/train.json",  "./data/activitynet/videos"),
            "test":  ("./data/activitynet_captions/val_2.json",  "./data/activitynet/videos"),
        },
        "ego4d_nlq": {
            "train": ("./data/ego4d_nlq/nlq_train.jsonl", EGO4D_V2_PACKED),
            "val":   ("./data/ego4d_nlq/nlq_val.jsonl",   EGO4D_V2_PACKED),
        },
        "tacos": {
            "train": ("./data/tacos/train.jsonl",  "./data/tacos/videos"),
            "test":  ("./data/tacos/test.jsonl",   "./data/tacos/videos"),
        },
        "queryd": {
            "train": ("./data/queryd",
                      "./data/queryd/videos"),
        },
        "youcook2": {
            "train": ("./data/youcook2/youcookii_annotations_trainval.json",
                      "./data/youcook2/videos"),
        },
        "coin": {
            "train": ("./data/coin/COIN.json",
                      "./data/coin/videos"),
        },
        "didemo": {
            "train": ("./data/didemo/train_data.json",
                      "./data/didemo/videos"),
        },
        "hirest": {
            "train": ("./data/hirest/all_data_train.json",
                      "./data/hirest/videos"),
        },
        "momentor": {
            "train": ("./data/Momentor/data/Moment-10M_filtered.json",
                      "./data/Momentor/videos_selected"),
        },
        "ego4d_naq": {
            "train": ("./data/ego4d_naq/train.json",
                      EGO4D_V2_PACKED),
        },
    }

    if dataset_key not in DATASET_PATHS:
        raise ValueError(f"Dataset '{args.dataset}' not supported. Available: {list(DATASET_PATHS.keys())}")
    
    split_map = DATASET_PATHS[dataset_key]
    if split not in split_map:
        raise ValueError(f"Split '{split}' not available for dataset '{dataset_key}'. Available splits: {list(split_map.keys())}")
    
    dataset_path, video_folder = split_map[split]


    print('output_dir', output_dir)
    print('dataset', dataset_key, 'split', split)

    dataset = preprocess_dataset_and_save(
        dataset_path, video_folder, 
        output_dir, num_workers=args.num_workers, dataset_name=dataset_key,
        reverse=args.reverse, split=split
    )
    
    print("Preprocessing complete. Datasets saved to:", output_dir)
    print(dataset)
