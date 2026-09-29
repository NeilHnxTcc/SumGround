import json
import os
import re

import datasets
import pandas as pd


def load_activitynet(split="test"):
    data_root = "./dataset/activitynet"
    data_path = f"{data_root}/annotations/sentence_temporal_grounding/{split}.json"
    data = json.load(open(data_path))
    qid, conv_data = 0, []

    for video_id, meta_data in data.items():
        video_path = None
        for ext in ["mp4", "mkv", "webm"]:
            tmp = os.path.join(f"{data_root}/videos", f"{video_id}.{ext}")
            if os.path.exists(tmp):
                video_path = tmp
                break
        assert video_path is not None

        for i in range(len(meta_data["timestamps"])):
            conv_data.append(
                {
                    "video": video_path,
                    "duration": meta_data["duration"],
                    "timestamp": meta_data["timestamps"][i],
                    "sentence": meta_data["sentences"][i].strip(),
                    "qid": f"activitynet_{qid}",
                }
            )
            qid += 1

    return conv_data


def load_timelens_activitynet(split="0_1min"):
    data_root = "dataset/timelens_activitynet"
    data_path = f"{data_root}/{split}.json"
    data = json.load(open(data_path))
    qid, conv_data = 0, []
    video_root = os.environ.get("TIMELENS_ACTIVITYNET_VIDEO_ROOT", "dataset/timelens_activitynet/videos")
    for video_id, meta_data in data.items():
        video_path = os.path.join(video_root, f"{video_id}.mp4")
        for i in range(len(meta_data["spans"])):
            conv_data.append(
                {
                    "video": video_path,
                    "duration": meta_data["duration"],
                    "timestamp": meta_data["spans"][i],
                    "sentence": meta_data["queries"][i].strip(),
                    "qid": f"timelens_activitynet_{qid}",
                }
            )
            qid += 1
    return conv_data


def load_timelens_charades(split="test"):
    data_path = os.environ.get(
        "TIMELENS_CHARADES_ANNO_PATH",
        "dataset/timelens_charades/charades-timelens.json",
    )
    data = json.load(open(data_path))
    qid, conv_data = 0, []
    video_root = os.environ.get(
        "TIMELENS_CHARADES_VIDEO_ROOT",
        "dataset/timelens_charades/videos/charades",
    )
    for video_id, meta_data in data.items():
        video_path = os.path.join(video_root, f"{video_id}.mp4")
        for i in range(len(meta_data["spans"])):
            conv_data.append(
                {
                    "video": video_path,
                    "duration": meta_data["duration"],
                    "timestamp": meta_data["spans"][i],
                    "sentence": meta_data["queries"][i].strip(),
                    "qid": f"timelens_charades_{qid}",
                }
            )
            qid += 1
    return conv_data




def load_charades(split="test"):
    data_root = "./dataset/charades-sta"
    if split == "None":
        data_path = f"{data_root}/charades_test.json"
    elif split == "train":
        data_path = f"{data_root}/charades_train.json"
    else:
        data_path = f"{data_root}/charades_test_{split}.json"
    data = json.load(open(data_path))

    qid, conv_data = 0, []
    video_root = os.environ.get("CHARADES_VIDEO_ROOT", "dataset/charades-sta/videos")
    for video_id, meta_data in data.items():
        if meta_data.get('video_path') is not None:
            video_path = meta_data['video_path']
        else:
            video_path = os.path.join(video_root, f"{video_id}.mp4")
        for i in range(len(meta_data["timestamps"])):
            conv_data.append(
                {
                    "video": video_path,
                    "duration": meta_data["duration"],
                    "timestamp": meta_data["timestamps"][i],
                    "sentence": meta_data["sentences"][i].strip(),
                    "qid": f"charades_{qid}",
                }
            )
            qid += 1

    return conv_data


def load_tvgbench_filter(split):
    data_path = split
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    qid, conv_data = 0, []
    for meta_data in data:
        video = meta_data["video"]
        duration = meta_data["duration"]
        timestamps = meta_data["timestamp"]
        sentences = meta_data["sentence"]
        qid = meta_data["qid"]
        pred = meta_data["pred"]
        video_start = meta_data["video_start"]
        video_end = meta_data["video_end"]
        conv_data.append(
            {
                "video": video,
                "duration": duration,
                "timestamp": timestamps,
                "pred": pred,
                "sentence": sentences,
                "qid": qid,
                "video_start": video_start,
                "video_end": video_end,
            }
        )

    return conv_data


def load_tvgbench(split="default"):
    """
    Load JSON data in TVGBench format.

    Args:
        data_path (str): Path to the JSON file in TVGBench format.

    Returns:
        list: A list containing processed data, where each element is a dictionary
            in the format {'video': str, 'duration': float, 'timestamp': list[float, float], 'sentence': str, 'qid': str}.
            Returns an empty list if the file does not exist or cannot be parsed.
    """
    data_path = "./dataset/timer1/annotations/tvgbench.json"

    with open(data_path, "r") as f:
        raw_data = json.load(f)

    qid_counter = 0
    conv_data = []

    for item in raw_data:

        video_path = item["path"]

        if not os.path.exists(video_path):
            continue

        duration_str = item["duration"]
        answer_str = item["answer"]
        question_str = item["question"]
        start = item["start"]
        end = item["end"]
        duration = duration_str

        parts = answer_str.split("-")

        start_time = float(parts[0])
        end_time = float(parts[1])
        timestamp = [start_time, end_time]

        sentence = question_str

        if "source" in item and isinstance(item["source"], str):
            source_filename = os.path.basename(item["source"])
            source_prefix = (
                os.path.splitext(source_filename)[0].replace(".", "_").replace("-", "_")
            )

        qid_str = f"{source_prefix}_{qid_counter}"
        qid_counter += 1

        conv_data.append(
            {
                "video": video_path,
                "duration": duration,
                "timestamp": timestamp,
                "sentence": sentence,
                "qid": qid_str,
                "start": start,
                "end": end,
            }
        )

    return conv_data


def load_videomme(split="default"):
    if split in ["test", "train"]:
        split = "default"
    assert split in ["short", "medium", "long", "default"]
    data_root = "./dataset/videomme"
    data_path = f"{data_root}/videomme"

    conv_data = []
    data = datasets.load_dataset(
        "parquet", split="test", data_dir=data_path, streaming=True
    )
    for itm in data:
        if split == "default" or itm["duration"] == split:
            video_path = os.path.join(f"{data_root}/data", itm["videoID"] + ".mp4")
            conv_data.append(
                {
                    "video": video_path,
                    "question": itm["question"],
                    "options": [op[2:].strip() for op in itm["options"]],
                    "answer": ord(itm["answer"]) - ord("A"),
                    "duration": None,
                    "qid": f'videomme_{itm["question_id"]}',
                }
            )

    return conv_data


def load_egoschema(split="default"):
    if split in ["test", "train"]:
        split = "default"
    assert split in ["default", "subset"]
    data_root = "./dataset/egoschema"
    if split == "subset":
        data_path = f"{data_root}/Subset"
    else:
        data_path = f"{data_root}/MC"

    conv_data = []
    data = datasets.load_dataset(
        "parquet", split="test", data_dir=data_path, streaming=True
    )
    for itm in data:
        video_path = os.path.join(f"{data_root}/videos", itm["video_idx"] + ".mp4")
        conv_data.append(
            {
                "video": video_path,
                "question": itm["question"],
                "options": [op[2:].strip() for op in itm["option"]],
                "answer": itm["answer"],
                "duration": None,
                "qid": f'egoschema_{itm["question_idx"]}',
            }
        )

    return conv_data


def load_tempcompass(split="default"):
    if split in ["test", "train", "default"]:
        split = "multi-choice"
    assert split in ["multi-choice", "captioning", "caption_matching", "yes_no"]
    data_root = "./dataset/tempcompass"

    # Data is stored as parquet files (one per split directory)
    parquet_dir = os.path.join(data_root, split)
    parquet_files = sorted(
        f for f in os.listdir(parquet_dir) if f.endswith(".parquet")
    )
    if not parquet_files:
        raise FileNotFoundError(
            f"No parquet files found in {parquet_dir}. "
            "Expected HuggingFace-format parquet files from the TempCompass dataset."
        )
    df = pd.concat(
        [pd.read_parquet(os.path.join(parquet_dir, f)) for f in parquet_files],
        ignore_index=True,
    )

    conv_data = []
    for row_idx, row in df.iterrows():
        video_id = str(row["video_id"])
        video_path = os.path.join(f"{data_root}/videos", video_id + ".mp4")
        dim = str(row.get("dim", "unknown"))
        raw_question = str(row["question"])  # "<question>\nA. opt\nB. opt\n..."
        raw_answer = str(row["answer"])      # "A. option text"

        if split == "multi-choice":
            lines = [l.strip() for l in raw_question.strip().split("\n") if l.strip()]
            question = lines[0]
            options = []
            for line in lines[1:]:
                m = re.match(r"^([A-Z])\.\s*(.*)", line)
                if m:
                    options.append(m.group(2).strip())
            # Parse answer letter (e.g. "A. option text" → 0)
            ans_m = re.match(r"^([A-Z])\.", raw_answer.strip())
            answer = ord(ans_m.group(1)) - ord("A") if ans_m else 0
        else:
            # For other splits keep the raw question; answer as-is
            question = raw_question
            options = []
            answer = raw_answer

        # Build full MCQ text for TemporalGroundingDataset compatibility
        # (that class reads itm["sentence"] and itm["timestamp"])
        option_letters = [chr(ord("A") + i) for i in range(len(options))]
        options_text = "\n".join(
            f"{letter}. {opt}" for letter, opt in zip(option_letters, options)
        )
        # sentence layout: task description → Question+Options → output format instructions.
        # The split marker "\n\nOutput your thought process" is used by the
        # "vqa_instruction" summary_text branch to extract the first half
        # (task description + Question + Options) as the stage-gate summary text.
        sentence = (
            "Carefully watch the video and pay attention to the cause and "
            "sequence of events, the detail and movement of objects and the "
            "action and pose of persons. Based on your observations, select "
            "the best option that accurately addresses the question.\n\n"
            f"Question: {question}\n{options_text}\n\n"
            "Output your thought process within the <think> </think> tags, "
            "including analysis with either specific timestamps (xx.xx) or "
            "time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.\n\n"
            "Then, provide the letter of the best option wrapped in "
            "parentheses within the <answer> </answer> tags."
        )
        conv_data.append(
            {
                "video": video_path,
                "question": question,
                "options": options,
                "answer": answer,
                "duration": None,
                "qid": f"tempcompass|{split}|{video_id}|{dim}|{row_idx}",
                # Fields required by TemporalGroundingDataset
                "sentence": sentence,
                "timestamp": [0.0, 0.0],
            }
        )

    return conv_data


def load_mvbench(split="default"):
    data_root = "./dataset/mvbench"
    data_path = f"{data_root}/json"

    DATASET_CONFIG = {
        "action_sequence": f"{data_root}/video/star/Charades_v1_480/",
        "action_prediction": f"{data_root}/video/star/Charades_v1_480/",
        "action_antonym": f"{data_root}/video/ssv2_video/",
        "fine_grained_action": f"{data_root}/video/Moments_in_Time_Raw/videos/",
        "unexpected_action": f"{data_root}/video/FunQA_test/test/",
        "object_existence": f"{data_root}/video/clevrer/video_validation/",
        "object_interaction": f"{data_root}/video/star/Charades_v1_480/",
        "object_shuffle": f"{data_root}/video/perception/videos/",
        "moving_direction": f"{data_root}/video/clevrer/video_validation/",
        "action_localization": f"{data_root}/video/sta/sta_video/",
        "scene_transition": f"{data_root}/video/scene_qa/video/",
        "action_count": f"{data_root}/video/perception/videos/",
        "moving_count": f"{data_root}/video/clevrer/video_validation/",
        "moving_attribute": f"{data_root}/video/clevrer/video_validation/",
        "state_change": f"{data_root}/video/perception/videos/",
        "fine_grained_pose": f"{data_root}/video/nturgbd/",
        "character_order": f"{data_root}/video/perception/videos/",
        "egocentric_navigation": f"{data_root}/video/vlnqa/",
        "episodic_reasoning": f"{data_root}/video/tvqa/output_videos/",
        "counterfactual_inference": f"{data_root}/video/clevrer/video_validation/",
    }

    conv_data = []
    for file_name in os.listdir(data_path):
        data_type = file_name.split(".")[0]
        data = json.load(open(os.path.join(data_path, file_name)))
        for qid, itm in enumerate(data):
            video_name = itm["video"]
            video_path = os.path.join(DATASET_CONFIG[data_type], video_name)
            conv_data.append(
                {
                    "video": video_path,
                    "question": itm["question"],
                    "options": itm["candidates"],
                    "answer": itm["candidates"].index(itm["answer"]),
                    "duration": None,
                    "qid": f"mvbench|{data_type}|{qid}",
                }
            )
            if "start" in itm and "end" in itm:
                video_name = (
                    itm["video"].split(".mp4")[0]
                    + "_"
                    + str(itm["start"]).replace(".", "-")
                    + "_"
                    + str(itm["end"]).replace(".", "-")
                    + ".mp4"
                )
                video_path = os.path.join(
                    DATASET_CONFIG[data_type], "split", video_name
                )
                conv_data[-1]["video"] = video_path
            else:
                if "start" in itm:
                    conv_data[-1]["video_start"] = itm["start"]
                if "end" in itm:
                    conv_data[-1]["video_end"] = itm["end"]

    return conv_data


def _extract_qid(itm):
    vtype, vid, question = (
        None,
        itm["video"].split("/")[-1].split(".")[0],
        itm["sentence"],
    )
    video_path = itm["video"].lower()
    if "cosmo" in video_path or "howto100m" in video_path:
        vtype = "cosmo"
    if "queryd" in video_path:
        vtype = "queryd"
    if "vtime" in video_path:
        vtype = "internvid-vtime"
        if ":" in vid:
            vid = vid.split(":")[0][:-3]
    if "didemo" in video_path:
        vtype = "didemo"
    if "yt_temporal_videos" in video_path:
        vtype = "yt-temporal"

    return f"my|{vtype}|{vid}|{question}"


# ==================== New benchmark loaders ====================

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data")


def load_activitynet_captions(split="test"):
    """
    Load ActivityNet Captions dataset.
    JSON format: {video_id: {duration, timestamps: [[s,e],...], sentences: [str,...]}}
    Videos in data/activitynet/videos/
    split mapping: test -> val_2.json, val -> val_1.json, train -> train.json
    """
    data_root = os.path.join(DATA_ROOT, "activitynet_captions")
    video_root = os.path.join(DATA_ROOT, "activitynet", "videos")

    split_map = {"test": "val_2.json", "val": "val_1.json", "train": "train.json"}
    data_path = os.path.join(data_root, split_map.get(split, "val_2.json"))
    data = json.load(open(data_path))

    qid, conv_data = 0, []
    for video_id, meta_data in data.items():
        video_path = None
        for ext in ["mp4", "mkv", "webm"]:
            tmp = os.path.join(video_root, f"{video_id}.{ext}")
            if os.path.exists(tmp):
                video_path = tmp
                break
        if video_path is None:
            # try with 'v_' prefix
            for ext in ["mp4", "mkv", "webm"]:
                tmp = os.path.join(video_root, f"v_{video_id}.{ext}")
                if os.path.exists(tmp):
                    video_path = tmp
                    break
        if video_path is None:
            continue

        for i in range(len(meta_data["timestamps"])):
            conv_data.append(
                {
                    "video": video_path,
                    "duration": meta_data["duration"],
                    "timestamp": meta_data["timestamps"][i],
                    "sentence": meta_data["sentences"][i].strip(),
                    "qid": f"activitynet_captions_{qid}",
                }
            )
            qid += 1

    return conv_data


def load_charades_sta(split="test"):
    """
    Load Charades-STA dataset.
    TXT format: video_id start end##sentence
    Videos in data/charades_sta/videos/
    """
    data_root = os.path.join(DATA_ROOT, "charades_sta")
    video_root = os.path.join(data_root, "videos")

    split_map = {"test": "charades_sta_test.txt", "train": "charades_sta_train.txt"}
    data_path = os.path.join(data_root, split_map.get(split, "charades_sta_test.txt"))

    # Load durations
    durations_path = os.path.join(data_root, "durations.json")
    durations = json.load(open(durations_path))

    qid, conv_data = 0, []
    with open(data_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Format: video_id start end##sentence
            parts = line.split("##")
            if len(parts) != 2:
                continue
            sentence = parts[1].strip()
            meta_parts = parts[0].strip().split()
            if len(meta_parts) < 3:
                continue
            video_id = meta_parts[0]
            start_time = float(meta_parts[1])
            end_time = float(meta_parts[2])

            video_path = os.path.join(video_root, f"{video_id}.mp4")
            duration = durations.get(video_id, end_time)

            conv_data.append(
                {
                    "video": video_path,
                    "duration": duration,
                    "timestamp": [start_time, end_time],
                    "sentence": sentence,
                    "qid": f"charades_sta_{qid}",
                }
            )
            qid += 1

    return conv_data


def load_ego4d_nlq(split="test"):
    """
    Load Ego4D NLQ dataset.
    JSONL format: {qid, query, duration, vid, video_uid, relevant_windows: [[s,e]]}

    Preprocessed data is stored per clip_uid (vid), so no clip offset cropping is
    needed at runtime. The duration and relevant_windows are already clip-relative.
    Video is always loaded from preprocessed .pt files (keyed by clip_uid).
    """
    data_root = os.path.join(DATA_ROOT, "ego4d_nlq")

    split_map = {"test": "nlq_val.jsonl", "val": "nlq_val.jsonl", "train": "nlq_train.jsonl"}
    data_path = os.path.join(data_root, split_map.get(split, "nlq_val.jsonl"))

    conv_data = []
    with open(data_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            video_id = item["vid"]  # clip_uid — used as key for preprocessed data

            # Use clip_uid-based placeholder as the video path.
            # The actual video reading is handled by preprocessed .pt data (keyed by clip_uid).
            video_path_for_sample = f"ego4d_nlq://{video_id}.mp4"

            duration = item["duration"]
            windows = item.get("relevant_windows", [])
            if len(windows) == 0:
                continue

            # Skip degenerate annotations where start >= end (zero-length intervals).
            # These clips have no valid temporal ground truth and would cause
            # KeyError('video_fps') when falling back to real-time video reading
            # (since no preprocessed .pt exists for them).
            s, e = windows[0]
            if e <= s:
                continue

            sample = {
                "video": video_path_for_sample,
                "duration": duration,  # clip duration (from annotation, already clip-level)
                "timestamp": windows[0] if len(windows) == 1 else windows,
                "sentence": item["query"].strip(),
                "qid": str(item["qid"]),
                "fps": 2,
            }

            conv_data.append(sample)

    print(f"[load_ego4d_nlq] Loaded {len(conv_data)} samples")
    return conv_data


def load_tacos(split="test"):
    """
    Load TACoS dataset.
    JSONL format: {qid, query, duration, vid, relevant_windows: [[s,e]]}
    Videos in data/tacos/videos/ (AVI format)
    """
    data_root = os.path.join(DATA_ROOT, "tacos")
    video_root = os.path.join(data_root, "videos")

    split_map = {"test": "test.jsonl", "val": "val.jsonl", "train": "train.jsonl"}
    data_path = os.path.join(data_root, split_map.get(split, "test.jsonl"))

    conv_data = []
    with open(data_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            vid = item["vid"]
            # TACoS video filenames have a "-cam-002" suffix, e.g. "s30-d52-cam-002.avi"
            video_path = os.path.join(video_root, f"{vid}-cam-002.avi")
            if not os.path.exists(video_path):
                # Fallback: try without suffix in case some videos differ
                video_path = os.path.join(video_root, f"{vid}.avi")
                if not os.path.exists(video_path):
                    continue
            duration = item["duration"]

            for i, window in enumerate(item["relevant_windows"]):
                conv_data.append(
                    {
                        "video": video_path,
                        "duration": duration,
                        "timestamp": list(window),
                        "sentence": item["query"].strip(),
                        "qid": f"{item['qid']}_{i}" if len(item["relevant_windows"]) > 1 else str(item["qid"]),
                    }
                )

    return conv_data


def load_qvhighlights(split="test"):
    """
    Load QVHighlights dataset.
    JSONL format: {qid, query, duration, vid, relevant_windows: [[s,e], ...]}
    Videos in data/qvhighlights/videos/
    For samples with multiple relevant_windows, we keep all windows as a list of GT.
    """
    data_root = os.path.join(DATA_ROOT, "qvhighlights")
    video_root = os.path.join(data_root, "videos")

    split_map = {
        "test": "highlight_test_release.jsonl",
        "val": "highlight_val_release.jsonl",
        "train": "highlight_train_release.jsonl",
    }
    data_path = os.path.join(data_root, split_map.get(split, "highlight_val_release.jsonl"))

    conv_data = []
    with open(data_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            vid = item["vid"]
            video_path = os.path.join(video_root, f"{vid}.mp4")
            duration = item["duration"]
            windows = item.get("relevant_windows", [])

            if len(windows) == 0:
                continue

            # Use the first window as the primary timestamp for consistency
            # but store all windows for multi-window IoU evaluation
            conv_data.append(
                {
                    "video": video_path,
                    "duration": duration,
                    "timestamp": windows[0] if len(windows) == 1 else windows,
                    "sentence": item["query"].strip(),
                    "qid": str(item["qid"]),
                }
            )

    return conv_data


def load_long_video_subset(split="test"):
    """
    Load the pre-built long-video test subset for hierarchical inference experiments.

    JSONL files are stored in hnx_test_design/ (relative to project root).
    Each line is a JSON object with fields:
      {video, duration, timestamp, sentence, qid[, fps]}
    identical to load_ego4d_nlq() / load_tacos() output format.

    split mapping:
      - "test" / "val" / "combined" -> subset_combined_500.jsonl  (ego4d + tacos)
      - "ego4d" / "ego4d_nlq"       -> subset_ego4d_nlq_250.jsonl
      - "tacos"                      -> subset_tacos_250.jsonl
    """
    # Resolve hnx_test_design/ relative to project root
    project_root = os.path.join(os.path.dirname(__file__), "..", "..", "..")
    subset_dir = os.path.join(project_root, "hnx_test_design")

    split_map = {
        "test": "subset_combined_500.jsonl",
        "val": "subset_combined_500.jsonl",
        "combined": "subset_combined_500.jsonl",
        "ego4d": "subset_ego4d_nlq_250.jsonl",
        "ego4d_nlq": "subset_ego4d_nlq_250.jsonl",
        "tacos": "subset_tacos_250.jsonl",
    }

    filename = split_map.get(split, "subset_combined_500.jsonl")
    data_path = os.path.join(subset_dir, filename)

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Long-video subset file not found: {data_path}\n"
            f"Please run: python hnx_test_design/build_test_subset.py"
        )

    conv_data = []
    with open(data_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            conv_data.append(item)

    return conv_data
