import json
import os
import random
from abc import ABC, abstractmethod
from collections.abc import MutableMapping
from dataclasses import dataclass
from math import ceil
from multiprocessing import Manager
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import ProcessorMixin

from .config import *
from .data_loader import *



from src.utils.vision_process_v3 import process_vision_info 

@dataclass
class MultiModalDataCollator:
    processor: "ProcessorMixin"
    summary_suffix_text: Any = None
    enable_stage_yesno_debug: bool = False

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, "torch.Tensor"]:
        # Filter out None entries (from failed samples)
        features = [f for f in features if f is not None]
        if not features:
            return None
        utils, together_feature = {}, {}
        for feature in features:
            for key in feature["inputs"].keys():
                if feature["inputs"][key] is None:
                    continue
                if key not in together_feature:
                    together_feature[key] = []
                if isinstance(feature["inputs"][key], list):
                    together_feature[key] += feature["inputs"][key]
                else:
                    together_feature[key].append(feature["inputs"][key])

            for key in feature.keys():
                if key == "inputs":
                    continue
                if key not in utils:
                    utils[key] = []
                utils[key].append(feature[key])
        extra_processor_kwargs = {}
        if self.summary_suffix_text is not None:
            extra_processor_kwargs["summary_suffix_text"] = self.summary_suffix_text
            extra_processor_kwargs["enable_stage_yesno_debug"] = self.enable_stage_yesno_debug
        # Stage 2: per-sample time_offset (seconds) so processor shifts displayed
        # timestamps back to the ORIGINAL video coordinate system, even though the
        # video tensor has been frame-sliced.
        time_offset_list = utils.get("time_offset", None)
        if time_offset_list is not None and any(float(x) != 0.0 for x in time_offset_list):
            extra_processor_kwargs["time_offset"] = [float(x) for x in time_offset_list]
        inputs = self.processor(
            text=together_feature["text"],
            images=together_feature.get("images", None),
            videos=together_feature.get("videos", None),
            padding="longest",
            truncation=False,
            return_tensors="pt",
            padding_side="left",
            do_rescale=True,
            summary_text=utils.get("summary_text", None),
            summary_num=utils.get("summary_num", None),
            **(
                {"fps": together_feature["fps"]}
                if together_feature["fps"] is not None
                else {}
            ),
            **extra_processor_kwargs,
        )
        for key in utils.keys():
            utils[key] = np.array(utils[key], dtype=object)

        return {"inputs": inputs, **utils}


@dataclass
class vllmMultiModalDataCollator:

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, "torch.Tensor"]:
        # Filter out None entries (from failed samples)
        features = [f for f in features if f is not None]
        if not features:
            return None
        raw_prompt_ids, multi_modal_data, mm_processor_kwargs = [], [], []

        utils = {}
        for feature in features:
            raw_prompt_ids.append(feature["inputs"]["raw_prompt_ids"])
            multi_modal_data.append(feature["inputs"]["multi_modal_data"])
            mm_processor_kwargs.append(feature["inputs"]["mm_processor_kwargs"])
            for key in feature.keys():
                if key == "inputs":
                    continue
                if key not in utils:
                    utils[key] = []
                utils[key].append(feature[key])

        raw_prompt_ids = np.array(raw_prompt_ids, dtype=object)
        multi_modal_data = np.array(multi_modal_data, dtype=object)
        mm_processor_kwargs = np.array(mm_processor_kwargs, dtype=object)
        for key in utils.keys():
            utils[key] = np.array(utils[key], dtype=object)

        return {
            "inputs": {
                "raw_prompt_ids": raw_prompt_ids,
                "multi_modal_data": multi_modal_data,
                "mm_processor_kwargs": mm_processor_kwargs,
            },
            **utils,
        }


class LimitedSizeSharedDict(MutableMapping):
    def __init__(self, max_size=8):
        self.manager = Manager()
        self._data = self.manager.dict()
        self._order = self.manager.list()
        self.max_size = max_size
        self.lock = self.manager.Lock()

    def __setitem__(self, key, value):
        with self.lock:
            if key not in self._data:
                if len(self._data) >= self.max_size:
                    oldest_key = self._order.pop(0)
                    del self._data[oldest_key]
                self._data[key] = value
                self._order.append(key)

    def __getitem__(self, key):
        with self.lock:
            return self._data[key]

    def __delitem__(self, key):
        with self.lock:
            del self._data[key]
            self._order.remove(key)

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        return iter(self._data)

    def __contains__(self, key):
        return key in self._data

    def get(self, key, default=None):
        try:
            return self._data[key]
        except KeyError:
            return default


class BaseDataset(Dataset, ABC):
    def __init__(
        self,
        processor,
        sys_prompt="You are a helpful assistant.",
        min_pixels=None,
        total_pixels=None,
        max_frames=None,
        fps=None,
        cache_size=0,
    ):
        self.sys_prompt = sys_prompt
        self.min_pixels = min_pixels
        self.total_pixels = total_pixels
        self.max_frames = max_frames
        self.fps = fps

        if cache_size == 0:
            self.use_video_cache = False
        else:
            print("Use Video Cache!")
            self.use_video_cache = True
            self.video_cache = LimitedSizeSharedDict(max_size=cache_size)

        self.processor = processor
        print(self.default_ele())

    @staticmethod
    def _load_data(dataset_names, split):
        data = []
        if isinstance(dataset_names, str):
            dataset_names = [dataset_names]
        for name in dataset_names:
            if name == "charades":
                print("Use charades")
                data += load_charades(split=split)
            if name == "timelens_activitynet":
                print("Use timelens_activitynet")
                data += load_timelens_activitynet(split=split)
            if name == "timelens_charades":
                print("Use timelens_charades")
                data += load_timelens_charades(split=split)
            if name == "activitynet":
                print("Use activitynet")
                data += load_activitynet(split=split)
            if name == "tvgbench":
                print("Use tvgbench")
                data += load_tvgbench(split=split)
            if name == "tvgbench_filter":
                print("Use tvgbench_filter")
                data += load_tvgbench_filter(split=split)

            if name == "videomme":
                print("Use videomme")
                data += load_videomme(split=split)
            if name == "mvbench":
                print("Use mvbench")
                data += load_mvbench(split=split)
            if name == "egoschema":
                print("Use egoschema")
                data += load_egoschema(split=split)
            if name == "tempcompass":
                print("Use tempcompass")
                if len(data) > 0 and split == "captioning":
                    assert False
                data += load_tempcompass(split=split)

            # ---- 5 new temporal grounding benchmarks ----
            if name == "activitynet_captions":
                print("Use activitynet_captions")
                data += load_activitynet_captions(split=split)
            if name == "charades_sta":
                print("Use charades_sta")
                data += load_charades_sta(split=split)
            if name == "ego4d_nlq":
                print("Use ego4d_nlq")
                data += load_ego4d_nlq(split=split)
            if name == "tacos":
                print("Use tacos")
                data += load_tacos(split=split)
            if name == "qvhighlights":
                print("Use qvhighlights")
                data += load_qvhighlights(split=split)

            # ---- long-video test subset for hierarchical inference ----
            if name == "long_video_subset":
                print("Use long_video_subset")
                data += load_long_video_subset(split=split)

        return data

    @staticmethod
    def _split_data(data, curr_idx, total_idx):
        data_len = (len(data) + total_idx - 1) // total_idx
        st = curr_idx * data_len
        ed = min(len(data), st + data_len)
        print("Split data in:", st, ed)
        print("Total data len:", ed - st)
        return data[st:ed]

    def _save_video_to_cache(self, video_path, video_ele, video):
        if self.use_video_cache:
            key = video_path + json.dumps(video_ele)
            self.video_cache[key] = video

    def _load_video_from_cache(self, video_path, video_ele):
        if self.use_video_cache:
            key = video_path + json.dumps(video_ele)
            return self.video_cache.get(key, None)
        else:
            return None

    @staticmethod
    def _load_video_from_prepared(video_path, video_dirs):
        video_id = video_path.split("/")[-1].split(".")[0]
        for video_dir in video_dirs:
            video_prepared_path = os.path.join(video_dir, video_id + ".pt")
            if os.path.exists(video_prepared_path):
                return torch.load(video_prepared_path)
        return None

    @abstractmethod
    def __len__(self):
        pass

    def default_ele(self):
        ele = {}
        if self.min_pixels is not None:
            ele["min_pixels"] = self.min_pixels
        if self.total_pixels is not None:
            ele["total_pixels"] = self.total_pixels
        if self.max_frames is not None:
            ele["max_frames"] = self.max_frames
        if self.fps is not None:
            ele["fps"] = self.fps
        return ele

    @abstractmethod
    def _preprocess(self, itm):
        pass


class MultipleChoiceQADataset(BaseDataset):
    def __init__(
        self,
        processor,
        curr_idx=0,
        total_idx=1,
        split="train",
        prompt=DEFAULT_MCQ_PROMPT,
        already_finished=set([]),
        dataset_names=["charades"],
        use_prepared_video=False,
        use_r1_thinking_prompt=False,
        prompt_type="r1",
        use_nothink=False,
        **kwargs,
    ):
        super().__init__(processor, **kwargs)
        self.prompt = prompt
        if isinstance(prompt, dict):
            if use_r1_thinking_prompt:
                self.prompt = prompt[prompt_type]
            else:
                self.prompt = prompt["default"]

        # video/question/options/answer/qid
        self.data = self._load_data(dataset_names, split=split)
        self.data = self._split_data(self.data, curr_idx, total_idx)
        self.data = [itm for itm in self.data if itm["qid"] not in already_finished]

        self.use_prepared_video = use_prepared_video
        if use_prepared_video:
            self.prepared_video_dirs = []
            for dataname in dataset_names:
                self.prepared_video_dirs.append(
                    os.path.join(
                        "./video_cache", f"{dataname}_test_{self.total_pixels//28//28}"
                    )
                )

        self.use_answer_prompt = True
        self.answer_prompt = "Best Option: ("

    def __len__(self):
        return len(self.data)

    def _choice_id_to_letter(self, offset):
        return chr(ord("A") + offset)

    def _build_user_prompt(self, itm):
        num_choices = len(itm["options"])
        options_prompt = []
        for i in range(num_choices):
            options_prompt.append(
                f'({self._choice_id_to_letter(i)}) {itm["options"][i]}'
            )
        options_prompt = "\n".join(options_prompt)

        return self.prompt.format(itm["question"], options_prompt)

    def _build_options(self, itm):
        return [self._choice_id_to_letter(i) for i in range(len(itm["options"]))]

    def _preprocess(self, itm):
        ele = self.default_ele()
        if "video_start" in itm and itm["video_start"] is not None:
            ele["video_start"] = itm["video_start"]
        if "video_end" in itm and itm["video_end"] is not None:
            ele["video_end"] = itm["video_end"]
        messages = [
            {"role": "system", "content": []},
            {"role": "user", "content": []},
        ]
        messages[0]["content"].append({"type": "text", "text": self.sys_prompt})
        messages[1]["content"].append({"type": "video", "video": itm["video"], **ele})
        user_prompt = self._build_user_prompt(itm)
        messages[1]["content"].append(
            {
                "type": "text",
                "text": user_prompt,
            }
        )

        tmp = self._load_video_from_cache(itm["video"], ele)
        if tmp is not None:
            video_inputs, utils = tmp
        else:
            if self.use_prepared_video:
                tmp = self._load_video_from_prepared(
                    itm["video"], self.prepared_video_dirs
                )
            if tmp is not None:
                video_inputs, utils = tmp["video"], {"fps": tmp["fps"]}
            else:
                _, video_inputs, utils = process_vision_info(
                    messages, return_video_kwargs=True
                )
                self._save_video_to_cache(itm["video"], ele, (video_inputs, utils))

        if self.use_answer_prompt:
            messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": self.answer_prompt,
                        }
                    ],
                }
            )
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            text = "<|im_end|>".join(text.split("<|im_end|>")[:-1])
        else:
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        return {"text": text, "videos": video_inputs, "fps": utils["fps"]}

    def __getitem__(self, idx):
        inputs = self._preprocess(self.data[idx])
        return {
            "inputs": inputs,
            "options": self._build_options(self.data[idx]),
            "answer": self.data[idx]["answer"],
            "qid": self.data[idx]["qid"],
            "video_paths": self.data[idx]["video"],
        }


class vllmMultipleChoiceQADataset(MultipleChoiceQADataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_answer_prompt = False

    def __getitem__(self, idx):
        inputs = self._preprocess(self.data[idx])

        multi_modal_data = {}
        if "images" in inputs and inputs["images"] is not None:
            multi_modal_data["image"] = inputs["images"]
        if "videos" in inputs and inputs["videos"] is not None:
            multi_modal_data["video"] = inputs["videos"]

        return {
            "inputs": {
                "raw_prompt_ids": self.processor.tokenizer.encode(
                    inputs["text"], add_special_tokens=False
                ),
                "multi_modal_data": multi_modal_data,
                "mm_processor_kwargs": (
                    {"fps": inputs["fps"]} if inputs["fps"] is not None else {}
                ),
            },
            "options": self._build_options(self.data[idx]),
            "answer": self.data[idx]["answer"],
            "duration": self.data[idx]["duration"],
            "qid": self.data[idx]["qid"],
            "video_paths": self.data[idx]["video"],
        }


class vllmMultipleChoiceQADataset_nothink(MultipleChoiceQADataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_answer_prompt = False

    def __getitem__(self, idx):
        inputs = self._preprocess(self.data[idx])
        inputs["text"] = inputs["text"] + "<think>\n</think>\n"

        multi_modal_data = {}
        if "images" in inputs and inputs["images"] is not None:
            multi_modal_data["image"] = inputs["images"]
        if "videos" in inputs and inputs["videos"] is not None:
            multi_modal_data["video"] = inputs["videos"]

        return {
            "inputs": {
                "raw_prompt_ids": self.processor.tokenizer.encode(
                    inputs["text"], add_special_tokens=False
                ),
                "multi_modal_data": multi_modal_data,
                "mm_processor_kwargs": (
                    {"fps": inputs["fps"]} if inputs["fps"] is not None else {}
                ),
            },
            "options": self._build_options(self.data[idx]),
            "answer": self.data[idx]["answer"],
            "duration": self.data[idx]["duration"],
            "qid": self.data[idx]["qid"],
            "video_paths": self.data[idx]["video"],
        }



class TemporalGroundingDataset(BaseDataset):
    def __init__(
        self,
        processor,
        curr_idx=0,
        total_idx=1,
        split="train",
        prompt=None,
        already_finished=set([]),
        dataset_names=["charades"],
        use_prepared_video=False,
        video_first=False,
        summary_text="instruction",
        summary_num=0,
        summary_interval_frame_num=0,
        adaptive_frame_num=False,
        sys_prompt="You are a video analysis expert.",
        skip_log_path=None,
        max_sample=-1,
        preprocessed_data_dir=None,
        prompt_split=False,
        **kwargs,
    ):
        #-------------------------------------------------------change here-------------------------------------------------------
        use_hard_ceil = kwargs.pop("use_hard_ceil", False)
        use_preprocess_vision = kwargs.pop("use_preprocess_vision", False)
        # Stage 2: visible_intervals dict {qid_str: [t_start, t_end]} for frame-slicing
        # preprocessed video tensors. When set and current sample's qid is present,
        # crop video_inputs[0] to [t_start, t_end] and record time_offset for processor.
        self.visible_intervals = kwargs.pop("visible_intervals", None)
        # Stage 2 detailed: per-stage metadata for per-stage inference with vision KV cache control
        self.visible_stages_detail = kwargs.pop("visible_stages_detail", None)
        self.process_vision_info = process_vision_info
        print("[DEBUG] Use preprocess-consistent vision processing (vision_process_v3.process_vision_info)")
        if self.visible_intervals is not None:
            print(f"[STAGE2] Dataset received {len(self.visible_intervals)} visible intervals; "
                  f"will frame-slice preprocessed videos per-qid.")

        #-------------------------------------------------------change here-------------------------------------------------------
        # Preprocessed data directory: if set, load video_inputs.pt from disk
        # instead of calling process_vision_info at runtime.
        # Expected structure: {preprocessed_data_dir}/{split}/videos/{video_key}/video_inputs.pt
        self.preprocessed_data_dir = preprocessed_data_dir
        self.preprocessed_split = split
        self._preprocessed_video_index = None  # lazy-built: video_key -> dir path
        if preprocessed_data_dir is not None:
            print(f"[INFO] Using preprocessed data from: {preprocessed_data_dir}/{split}/videos/")
            self._build_preprocessed_index()

        super().__init__(processor, **kwargs)
        self.prompt = prompt
        if self.prompt is None:
            raise ValueError("Prompt is required")

        self.video_first = video_first
        self.summary_text = summary_text
        self.summary_num = summary_num
        self.summary_interval_frame_num = summary_interval_frame_num
        # adaptive_frame_num: when True, dynamically select summary_interval_frame_num
        # based on video length instead of using a fixed value.
        #
        # Final empirical strategy (TACoS benchmark, checkpoint-3000, 400 samples):
        #   fn=30 vs fn=42 vs fn=50 vs fn=60 bucket analysis (@~3fps):
        #     short (video_frame_num <= 560, ~187s): interval=30  → fn=30 weighted mIoU=37.5 (best)
        #     long  (video_frame_num >  560, >187s): interval=42  → fn=42 weighted mIoU=23.5 (best)
        #   fn=50 and fn=60 are strictly dominated by fn=30 or fn=42 in all segments.
        #   The boundary 560 frames ≈ 187s @ 3fps = Q1 of TACoS duration distribution.
        self.adaptive_frame_num = adaptive_frame_num
        self.prompt_split = prompt_split

        self.sys_prompt = sys_prompt
        self.skip_log_path = skip_log_path
        # video/sentence/timestamp/qid
        self.data = self._load_data(dataset_names, split=split)

        # ---- 全局随机子采样（在分片之前执行，保证多 GPU 一致性） ----
        # 使用独立的 Random 实例，避免污染全局随机状态
        if max_sample > 0 and len(self.data) > max_sample:
            _rng = random.Random(42)
            _orig_len = len(self.data)
            self.data = _rng.sample(self.data, max_sample)
            print(f"[max_sample] Global subsampled {max_sample} from {_orig_len} samples (seed=42, before split)")

        self.data = self._split_data(self.data, curr_idx, total_idx)
        self.data = [itm for itm in self.data if itm["qid"] not in already_finished]

        self.use_prepared_video = use_prepared_video
        if use_prepared_video:
            self.prepared_video_dirs = []
            for dataname in dataset_names:
                self.prepared_video_dirs.append(
                    os.path.join(
                        "./video_cache", f"{dataname}_test_{self.total_pixels//28//28}"
                    )
                )

    def _build_preprocessed_index(self):
        """Scan the preprocessed videos directory and build {video_key: dir_path} index."""
        videos_dir = os.path.join(
            self.preprocessed_data_dir, self.preprocessed_split, "videos"
        )
        self._preprocessed_video_index = {}
        if not os.path.isdir(videos_dir):
            print(f"[WARN] Preprocessed videos directory not found: {videos_dir}")
            return
        for entry in os.listdir(videos_dir):
            entry_path = os.path.join(videos_dir, entry)
            if os.path.isdir(entry_path):
                video_pt = os.path.join(entry_path, "video_inputs.pt")
                if os.path.exists(video_pt):
                    self._preprocessed_video_index[entry] = entry_path
        print(f"[INFO] Preprocessed video index: {len(self._preprocessed_video_index)} videos found")

    def _load_preprocessed_video(self, video_path):
        """Load video_inputs and video_kwargs from preprocessed .pt / .json files.
        
        The preprocessed directory layout (from sumground.data.preprocess):
          {preprocessed_data_dir}/{split}/videos/{video_key}/video_inputs.pt
          {preprocessed_data_dir}/{split}/videos/{video_key}/video_kwargs.json
        
        video_key derivation: try multiple strategies to handle different datasets:
          1. basename without extension (works for charades_sta, qvhighlights, ego4d_nlq)
          2. strip "-cam-NNN" suffix (for tacos: "{vid}-cam-002.avi" -> "{vid}")
          3. strip "v_" prefix (for activitynet: "v_{id}.mp4" -> "{id}")
        """
        if self._preprocessed_video_index is None or len(self._preprocessed_video_index) == 0:
            return None

        # Derive candidate keys from the video path
        basename = os.path.splitext(os.path.basename(video_path))[0]
        candidate_keys = [basename]
        
        # TACoS: strip "-cam-NNN" suffix (e.g., "s30-d52-cam-002" -> "s30-d52")
        import re
        stripped = re.sub(r'-cam-\d+$', '', basename)
        if stripped != basename:
            candidate_keys.append(stripped)
        
        # ActivityNet: strip "v_" prefix
        if basename.startswith("v_"):
            candidate_keys.append(basename[2:])

        # Try each candidate
        for key in candidate_keys:
            key = key.replace("/", "_")
            if key in self._preprocessed_video_index:
                video_dir = self._preprocessed_video_index[key]
                video_pt_path = os.path.join(video_dir, "video_inputs.pt")
                video_kwargs_path = os.path.join(video_dir, "video_kwargs.json")
                if os.path.exists(video_pt_path) and os.path.exists(video_kwargs_path):
                    video_inputs = torch.load(video_pt_path, map_location="cpu")
                    with open(video_kwargs_path, "r") as f:
                        video_kwargs = json.load(f)
                    return video_inputs, video_kwargs
        return None

    def __len__(self):
        return len(self.data)

    def _preprocess(self, itm):
        ele = self.default_ele()
        if "video_start" in itm and itm["video_start"] is not None:
            ele["video_start"] = itm["video_start"]
        if "video_end" in itm and itm["video_end"] is not None:
            ele["video_end"] = itm["video_end"]
        # Per-sample fps override (e.g., ego4d_nlq videos are already at 3fps)
        if "fps" in itm and itm["fps"] is not None:
            ele["fps"] = itm["fps"]
        #-------------------------------------------------------change here-------------------------------------------------------
        # summary_num will be updated dynamically below if summary_interval_frame_num > 0
        ele["summary_num"] = self.summary_num 
        #-------------------------------------------------------change here-------------------------------------------------------
        if self.video_first:
            messages = [
                {"role": "system", "content": []},
                {"role": "user", "content": []},
            ]
            messages[0]["content"].append({"type": "text", "text": self.sys_prompt})
            messages[1]["content"].append({"type": "video", "video": itm["video"], **ele})
            messages[1]["content"].append(
                {
                    "type": "text",
                    "text": self.prompt.replace("[EVENT]", itm["sentence"]),
                }
            )
        else:
            messages = [
                {"role": "system", "content": []},
                {"role": "user", "content": []},
            ]
            messages[0]["content"].append({"type": "text", "text": self.sys_prompt})
            if self.prompt_split:
                full_prompt = self.prompt.replace("[EVENT]", itm["sentence"])
                parts = full_prompt.split('\n', 1)
                part1 = parts[0].rstrip()
                part2 = parts[1].lstrip() if len(parts) > 1 else ""
                messages[1]["content"].append({"type": "text", "text": part1})
                messages[1]["content"].append({"type": "video", "video": itm["video"], **ele})
                messages[1]["content"].append({"type": "text", "text": part2})
            else:
                messages[1]["content"].append(
                    {
                        "type": "text",
                        "text": self.prompt.replace("[EVENT]", itm["sentence"]),
                    }
                )
                messages[1]["content"].append({"type": "video", "video": itm["video"], **ele})

        # --- Load video: try preprocessed → cache → prepared → process_vision_info ---
        video_inputs = None
        utils = None

        # 1) Try loading from preprocessed data directory
        if self.preprocessed_data_dir is not None:
            preloaded = self._load_preprocessed_video(itm["video"])
            if preloaded is not None:
                video_inputs, utils = preloaded[0], preloaded[1]
                # video_inputs from torch.load is a list of tensors (same as process_vision_info output)
                # utils is the video_kwargs dict containing 'fps' etc.
        # 2) Fallback: in-memory cache / prepared video / real-time processing
        if video_inputs is None:
            tmp = self._load_video_from_cache(itm["video"], ele)
            if tmp is not None:
                video_inputs, utils = tmp
            else:
                if self.use_prepared_video:
                    tmp = self._load_video_from_prepared(
                        itm["video"], self.prepared_video_dirs
                    )
                if tmp is not None:
                    video_inputs, utils = tmp["video"], {"fps": tmp["fps"]}
                else:
                    _, video_inputs, utils = self.process_vision_info(
                        messages, return_video_kwargs=True
                    )
                    self._save_video_to_cache(itm["video"], ele, (video_inputs, utils))

        # ---- Stage 2: frame-slice preprocessed video by visible interval ----
        # This must happen AFTER video loading but BEFORE dynamic_summary_num
        # computation, so that summary_num is derived from the CROPPED frame count.
        time_offset = 0.0
        if (
            self.visible_intervals is not None
            and video_inputs is not None
            and len(video_inputs) > 0
        ):
            qid = itm.get("qid")
            key = str(qid) if qid is not None else None
            if key is not None and key in self.visible_intervals:
                interval = self.visible_intervals[key]
                try:
                    t_s = float(interval[0])
                    t_e = float(interval[1])
                except Exception:
                    t_s, t_e = None, None
                if t_s is not None and t_e is not None and t_e > t_s:
                    # Resolve fps (utils["fps"] may be float or list-per-video)
                    _fps_raw = utils.get("fps") if isinstance(utils, dict) else None
                    if isinstance(_fps_raw, (list, tuple)) and len(_fps_raw) > 0:
                        fps_val = float(_fps_raw[0])
                    elif _fps_raw is not None:
                        fps_val = float(_fps_raw)
                    else:
                        fps_val = 2.0  # fallback consistent with preprocess defaults
                    tensor = video_inputs[0]
                    T = int(tensor.shape[0])
                    frame_s = max(0, int(round(t_s * fps_val)))
                    frame_e = min(T, int(round(t_e * fps_val)))
                    # Qwen temporal_patch_size = 2: align frame count to an even number
                    # (the dynamic_summary_num logic below does `// 2`), so we snap both
                    # ends to even indices, which also keeps the start boundary at a
                    # patch boundary — crucial for mRoPE time encoding correctness.
                    if frame_s % 2 == 1:
                        frame_s = max(0, frame_s - 1)
                    n_kept = frame_e - frame_s
                    if n_kept < 2:
                        n_kept = 2
                        frame_e = min(T, frame_s + 2)
                    elif n_kept % 2 == 1:
                        frame_e -= 1
                    if frame_e <= frame_s:
                        frame_e = min(T, frame_s + 2)
                    tensor_cropped = tensor[frame_s:frame_e].contiguous()
                    video_inputs = [tensor_cropped]
                    time_offset = float(frame_s / fps_val)
                    print(
                        f"[STAGE2-CROP] qid={key} "
                        f"req=[{t_s:.2f},{t_e:.2f}]s fps={fps_val} "
                        f"frames=[{frame_s},{frame_e}] (T={T}) "
                        f"time_offset={time_offset:.2f}s kept={frame_e - frame_s} frames"
                    )

        #-------------------------------------------------------dynamic summary_num-------------------------------------------------------
        # Dynamically compute summary_num based on video frame count (mirroring training logic).
        # When adaptive_frame_num=True, the interval is chosen per-sample:
        #
        #   FINAL STRATEGY (empirically validated on TACoS, fn=30/42/50/60 sweep):
        #     video_frame_num <= 560 (~187s @ 3fps)  →  interval = 30
        #         short video: fn=30 weighted mIoU=37.5, best by +3.4 over fn=60
        #     video_frame_num >  560                 →  interval = 42
        #         long  video: fn=42 weighted mIoU=23.5, best by +0.9 over fn=60
        #
        #   fn=50 and fn=60 are dominated in all segments and should NOT be used.
        #   The boundary 560 ≈ 187s@3fps = Q1 of TACoS duration distribution.
        if video_inputs is not None and len(video_inputs) > 0:
            video_frame_num = int(video_inputs[0].shape[0] // 2)
            if self.adaptive_frame_num:
                if video_frame_num <= 560:
                    effective_interval = 30   # short video: finest granularity wins
                else:
                    effective_interval = 42   # long video: training-center value wins
                dynamic_summary_num = ceil(video_frame_num / effective_interval)
                print(f"[adaptive_frame_num] video_frame_num={video_frame_num} "
                      f"-> interval={effective_interval} -> summary_num={dynamic_summary_num}")
            elif self.summary_interval_frame_num > 0:
                effective_interval = self.summary_interval_frame_num
                dynamic_summary_num = ceil(video_frame_num / effective_interval)
            else:
                dynamic_summary_num = self.summary_num
            # Update ele in the message so processor sees the correct summary_num
            for msg in messages:
                for content_item in msg["content"]:
                    if isinstance(content_item, dict) and content_item.get("type") == "video":
                        content_item["summary_num"] = dynamic_summary_num
        else:
            dynamic_summary_num = self.summary_num
        #-------------------------------------------------------dynamic summary_num-------------------------------------------------------

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,

        )
        return {"text": text, "videos": video_inputs, "fps": utils["fps"], "dynamic_summary_num": dynamic_summary_num, "time_offset": time_offset}


    def __getitem__(self, idx):
        try:
            inputs = self._preprocess(self.data[idx])
            # Use dynamic summary_num computed in _preprocess
            dynamic_summary_num = inputs.pop("dynamic_summary_num", self.summary_num)
            time_offset_val = inputs.pop("time_offset", 0.0)
            if self.summary_text == "instruction":
                # TG path: take the first line of the filled prompt (event description).
                # This branch is intentionally left unchanged to preserve TG behaviour.
                cur_summary_text = self.prompt.replace("[EVENT]", self.data[idx]["sentence"])
                cur_summary_text = cur_summary_text.split('\n')[0] # 只取第一行作为summary text， 因为最后一行是输出格式说明, 这样可以节省token数量
            elif self.summary_text == "vqa_instruction":
                # MCQ path: take everything before "\n\nOutput your thought process",
                # i.e. task description + Question + Options, which gives the stage-gate
                # a concrete question-aware summary without the output-format boilerplate.
                full_text = self.prompt.replace("[EVENT]", self.data[idx]["sentence"])
                split_marker = "\n\nOutput your thought process"
                cur_summary_text = full_text.split(split_marker)[0]
            else:
                cur_summary_text = self.summary_text


            result = {
                "inputs": inputs,
                "timestamps": self.data[idx]["timestamp"],
                "qid": self.data[idx]["qid"],
                "duration": self.data[idx]["duration"],
                "video_paths": self.data[idx]["video"],
                "sentence": self.data[idx]["sentence"],
                "summary_text": cur_summary_text,
                "summary_num": dynamic_summary_num,
                "time_offset": time_offset_val,
            }
            # MCQ data includes an "answer" field
            if "answer" in self.data[idx]:
                result["answer"] = self.data[idx]["answer"]
            return result
        except Exception as e:
            import traceback
            qid = self.data[idx].get("qid", f"unknown_idx_{idx}")
            video_path = self.data[idx].get("video", "unknown")
            err_msg = f"[SKIP] qid={qid}, video={video_path}, error={e}"
            print(f"\n[WARNING] {err_msg}")
            traceback.print_exc()
            if self.skip_log_path:
                try:
                    with open(self.skip_log_path, "a") as sf:
                        sf.write(json.dumps({"qid": qid, "video": video_path, "error": str(e)}) + "\n")
                except Exception:
                    pass
            return None


class vllmTemporalGroundingDataset(TemporalGroundingDataset):
    def __getitem__(self, idx):
        try:
            inputs = self._preprocess(self.data[idx])

            multi_modal_data = {}
            if "images" in inputs and inputs["images"] is not None:
                multi_modal_data["image"] = inputs["images"]
            if "videos" in inputs and inputs["videos"] is not None:
                multi_modal_data["video"] = inputs["videos"]

            return {
                "inputs": {
                    "raw_prompt_ids": self.processor.tokenizer.encode(
                        inputs["text"], add_special_tokens=False
                    ),
                    "multi_modal_data": multi_modal_data,
                    "mm_processor_kwargs": (
                        {"fps": inputs["fps"]} if inputs["fps"] is not None else {}
                    ),
                },
                "timestamps": self.data[idx]["timestamp"],
                "qid": self.data[idx]["qid"],
                "duration": self.data[idx]["duration"],
                "video_paths": self.data[idx]["video"],
                "sentence": self.data[idx]["sentence"],
            }
        except Exception as e:
            import traceback
            qid = self.data[idx].get("qid", f"unknown_idx_{idx}")
            video_path = self.data[idx].get("video", "unknown")
            err_msg = f"[SKIP] qid={qid}, video={video_path}, error={e}"
            print(f"\n[WARNING] {err_msg}")
            traceback.print_exc()
            if self.skip_log_path:
                try:
                    with open(self.skip_log_path, "a") as sf:
                        sf.write(json.dumps({"qid": qid, "video": video_path, "error": str(e)}) + "\n")
                except Exception:
                    pass
            return None


def build_dataloader(
    processor,
    datatype,
    batch_size=1,
    num_workers=8,
    already_finished=set([]),
    curr_idx=0,
    total_idx=1,
    split="train",
    dataset_names=["charades"],
    use_prepared_video=False,
    sys_prompt="You are a helpful assistant.",
    prompt=None,
    min_pixels=16 * 28 * 28,
    total_pixels=3584 * 28 * 28,
    use_r1_thinking_prompt=False,
    prompt_type="r1",
    use_nothink=False,
    use_huggingface=False,
    return_probs=False,
    video_first=False,
    summary_text="instruction",
    summary_num=2,
    summary_interval_frame_num=0,
    adaptive_frame_num=False,
    use_hard_ceil=False,
    skip_log_path=None,
    max_sample=-1,
    preprocessed_data_dir=None,
    summary_suffix_text=None,
    enable_stage_yesno_debug=False,
    visible_intervals=None,
    visible_stages_detail=None,
    prompt_split=False,
):
    if use_huggingface or (datatype == "mcq" and split == "train"):
        collate_fn = MultiModalDataCollator(
            processor,
            summary_suffix_text=summary_suffix_text,
            enable_stage_yesno_debug=enable_stage_yesno_debug,
        )
    else:
        collate_fn = vllmMultiModalDataCollator()

    kwargs = {
        "min_pixels": min_pixels,
        "total_pixels": total_pixels,
        "split": split,
        "curr_idx": curr_idx,
        "total_idx": total_idx,
        "dataset_names": dataset_names,
        "use_prepared_video": use_prepared_video,
        "prompt": prompt,
        "already_finished": already_finished,
        "video_first": video_first,
        "summary_text": summary_text,
        "summary_num": summary_num,
        "summary_interval_frame_num": summary_interval_frame_num,
        "adaptive_frame_num": adaptive_frame_num,
        "sys_prompt": sys_prompt,
        "use_hard_ceil": use_hard_ceil,
        "skip_log_path": skip_log_path,
        "max_sample": max_sample,
        "preprocessed_data_dir": preprocessed_data_dir,
        "visible_intervals": visible_intervals,
        "visible_stages_detail": visible_stages_detail,
        "prompt_split": prompt_split,
    }
    print(f'dataset_kwargs: {kwargs}')

    if use_huggingface:
        data = TemporalGroundingDataset(processor, **kwargs)
    else:
        data = vllmTemporalGroundingDataset(processor, **kwargs)

    dataloader = DataLoader(
        data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        prefetch_factor=2,
        pin_memory=True,
    )
    return dataloader
