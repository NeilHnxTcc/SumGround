# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import math
import random
import hashlib
from collections import defaultdict
from datetime import datetime
from itertools import accumulate

import nncore
import numpy as np
import termplotlib as tpl
import torch
from tabulate import tabulate
from torch.utils.data import Dataset

from videomind.constants import IGNORE_INDEX
from videomind.dataset.utils import preprocess, process_vision_info
from videomind.utils.parser import parse_span

import os
import json


DATASETS = nncore.Registry('datasets')


class _CachedSubsetDataset(Dataset):
    """
    Lightweight dataset wrapper used when loading cached annos.
    """
    def __init__(self, key, annos, raw_length=None):
        self.key = key
        self.annos = annos
        self.raw_length = int(raw_length) if raw_length is not None else len(annos)

    def __len__(self):
        return len(self.annos)

    def __getitem__(self, idx):
        return self.annos[idx]


class HybridDataset(Dataset):

    @staticmethod
    def _parse_per_dataset_caps(cfg):
        """
        Parse per-dataset max sample config.
        Supported forms:
        - dict: {"momentor": 5000, "didemo": 12000}
        - str:  "momentor:5000,didemo:12000"
        """
        if cfg is None:
            return {}

        if isinstance(cfg, dict):
            caps = {}
            for k, v in cfg.items():
                try:
                    caps[str(k).strip()] = int(v)
                except (TypeError, ValueError):
                    continue
            return caps

        if isinstance(cfg, str):
            caps = {}
            items = [x.strip() for x in cfg.split(',') if x.strip()]
            for item in items:
                if ':' not in item:
                    continue
                k, v = item.split(':', 1)
                k = k.strip()
                try:
                    caps[k] = int(v.strip())
                except ValueError:
                    continue
            return caps

        return {}

    @staticmethod
    def _load_cached_datasets(cache_dir):
        """从 cache 目录加载数据集（读 data.pt）"""
        data_path = os.path.join(cache_dir, "data.pt")
        payload = torch.load(data_path, map_location="cpu")
        if not isinstance(payload, dict) or "datasets" not in payload:
            raise ValueError(f"invalid cache format: {data_path}")

        datasets = []
        for item in payload["datasets"]:
            key = item["key"]
            annos = item["annos"]
            raw_length = item.get("raw_length", len(annos))
            datasets.append(_CachedSubsetDataset(key, annos, raw_length=raw_length))
        return datasets

    @staticmethod
    def _save_cached_datasets(cache_dir, dataset_keys, datasets, per_dataset_caps):
        """保存数据集到 cache 目录：data.pt（数据）+ meta.json（可读元信息）"""
        os.makedirs(cache_dir, exist_ok=True)

        # 1. 保存 data.pt
        data_path = os.path.join(cache_dir, "data.pt")
        payload = {
            "datasets": [
                {
                    "key": key,
                    "raw_length": getattr(dataset, "raw_length", len(dataset.annos)),
                    "annos": dataset.annos,
                }
                for key, dataset in zip(dataset_keys, datasets)
            ],
        }
        torch.save(payload, data_path)

        # 2. 保存 meta.json（人类可读）
        meta = {
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset_keys": list(dataset_keys),
            "per_dataset_max_samples": {k: v for k, v in per_dataset_caps.items()} if per_dataset_caps else {},
            "per_dataset_actual_samples": {
                key: len(dataset.annos) for key, dataset in zip(dataset_keys, datasets)
            },
            "per_dataset_raw_length": {
                key: getattr(dataset, "raw_length", len(dataset.annos))
                for key, dataset in zip(dataset_keys, datasets)
            },
            "total_samples": sum(len(d.annos) for d in datasets),
        }
        meta_path = os.path.join(cache_dir, "meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    def __init__(self, processor, model_config, model_args, data_args, training_args):
        super().__init__()

        dataset_keys = [k.strip() for k in data_args.datasets.split(',') if k.strip()]
        per_dataset_caps = self._parse_per_dataset_caps(
            getattr(data_args, 'per_dataset_max_samples', None))

        # cache 逻辑：传入了 hybrid_cache_path 则使用指定目录，否则自动生成
        cache_dir = getattr(data_args, "hybrid_cache_path", None)
        if isinstance(cache_dir, str) and cache_dir.strip():
            cache_dir = cache_dir.strip()
        else:
            # 自动根据数据集配置生成 cache 目录
            cache_key_dict = {
                "dataset_keys": dataset_keys,
                "per_dataset_caps": dict(per_dataset_caps),
            }
            cache_key = json.dumps(cache_key_dict, sort_keys=True, ensure_ascii=True)
            short_hash = hashlib.md5(cache_key.encode("utf-8")).hexdigest()[:12]
            cache_root = os.path.join(os.path.dirname(__file__), ".hybrid_cache")
            cache_dir = os.path.join(cache_root, f"hybrid_filtered_{short_hash}")

        data_pt_path = os.path.join(cache_dir, "data.pt")
        datasets = None
        if os.path.isfile(data_pt_path):
            try:
                datasets = self._load_cached_datasets(cache_dir)
                if training_args.local_rank in (0, -1):
                    print(f"[HybridDataset] loaded cached filtered data from: {cache_dir}")
            except Exception as e:
                if training_args.local_rank in (0, -1):
                    print(f"[HybridDataset] failed to load cache ({cache_dir}): {e}. Rebuilding...")
                datasets = None

        if datasets is None:
            datasets = []
            for key in dataset_keys:
                datasets.append(DATASETS.get(key)(processor, model_args, data_args, training_args))

            # Optional per-subdataset cap (dataset-specific).
            downsample_seed = getattr(data_args, "hybrid_downsample_seed", 12345)
            sampled_rng = random.Random(int(downsample_seed))
            for key, dataset in zip(dataset_keys, datasets):
                cap = per_dataset_caps.get(key, None)
                if cap is None or cap < 0:
                    continue
                if len(dataset.annos) > cap:
                    dataset.annos = sampled_rng.sample(dataset.annos, cap)

            if training_args.local_rank in (0, -1):
                try:
                    self._save_cached_datasets(cache_dir, dataset_keys, datasets, per_dataset_caps)
                    print(f"[HybridDataset] saved filtered data cache to: {cache_dir}")
                except Exception as e:
                    print(f"[HybridDataset] failed to save cache ({cache_dir}): {e}")

        # If loaded from cache, keep a stable key for logging.
        for i, dataset in enumerate(datasets):
            if not hasattr(dataset, "key"):
                dataset.key = dataset_keys[i]

        # Ensure dataset_keys keep aligned with loaded cache payload ordering.
        dataset_keys = [getattr(d, "key", k) for d, k in zip(datasets, dataset_keys)]

        data_types = [a['data_type'] for d in datasets for a in d.annos]
        sample_durations = []
        for dataset in datasets:
            for anno in dataset.annos:
                duration = anno.get("duration", None)
                try:
                    duration = float(duration)
                except (TypeError, ValueError):
                    duration = float("inf")
                if duration <= 0:
                    duration = float("inf")
                sample_durations.append(duration)

        cum_length = [0] + list(accumulate([len(d) for d in datasets]))
        idx_ranges = [[cum_length[i], cum_length[i + 1]] for i in range(len(cum_length) - 1)]

        if training_args.local_rank in (0, -1):
            for key, dataset in zip(dataset_keys, datasets):
                print(f'========== Dataset: {key} ==========')
                raw_length = getattr(dataset, 'raw_length', None)
                if raw_length is None:
                    print(f'Warning: dataset {key} missing raw_length attribute, fallback to using current length.')
                    raw_length = len(dataset.annos)
                cur_length = len(dataset.annos)
                ratio = round(cur_length / raw_length * 100, 2) if raw_length > 0 else 0.0
                print(f'Number of samples: {raw_length} (original) -> {cur_length} (filtered) {ratio}%')

                # Data type count
                local_types = [a['data_type'] for a in dataset.annos if 'data_type' in a]
                data_type_cnt = ' '.join([f'{local_types.count(t)} ({t})' for t in list(set(local_types))])
                print(f'Data types: {data_type_cnt}')

                # Source tabulation
                local_tab = defaultdict(int)
                for anno in dataset.annos:
                    local_tab[anno.get('source', 'unknown')] += 1
                total = cur_length if cur_length > 0 else 1
                local_tabulate = [[k, v, round(v / total, 3)] for k, v in local_tab.items()]
                print(tabulate(local_tabulate, headers=['Source', '#Samples', 'Ratio'], tablefmt='pretty', stralign='left'))

                # Video durations statistics
                try:
                    durations = [a['duration'] for a in dataset.annos if 'duration' in a]
                    d, _ = torch.Tensor(durations).sort() if durations else (torch.Tensor([]), None)
                except Exception as e:
                    d = torch.Tensor([])
                if d.size(0) > 0:
                    n, r = min(d.size(0), 10), d.flip(0)
                    print(f'Top-{n} max video durations: {[round(r[i].item(), 1) for i in range(n)]}')
                    print(f'Top-{n} min video durations: {[round(d[i].item(), 1) for i in range(n)]}')
                    print(f'Average video duration ({d.size(0)} samples): {round(d.mean().item(), 1)}s')

                    print('Video duration histogram:')
                    counts, edges = np.histogram(d)
                    labels = [f'{edges[i]:.2f}s - {edges[i + 1]:.2f}s' for i in range(len(edges) - 1)]
                    fig = tpl.figure()
                    fig.barh(counts, labels)
                    fig.show()

                # Span durations statistics
                try:
                    spans = [abs(b[0] - b[1]) for a in dataset.annos if 'span' in a for b in a['span']]
                    d, _ = torch.Tensor(spans).sort() if spans else (torch.Tensor([]), None)
                except Exception as e:
                    d = torch.Tensor([])
                if d.size(0) > 0:
                    n, r = min(d.size(0), 10), d.flip(0)
                    print(f'Top-{n} max span durations: {[round(r[i].item(), 1) for i in range(n)]}')
                    print(f'Top-{n} min span durations: {[round(d[i].item(), 1) for i in range(n)]}')
                    print(f'Average span duration ({d.size(0)} samples): {round(d.mean().item(), 1)}s')

                    print('Span duration histogram:')
                    counts, edges = np.histogram(d)
                    labels = [f'{edges[i]:.2f}s - {edges[i + 1]:.2f}s' for i in range(len(edges) - 1)]
                    fig = tpl.figure()
                    fig.barh(counts, labels)
                    fig.show()
                print('')

        self.datasets = datasets
        self.data_types = data_types
        self.sample_durations = sample_durations
        self.idx_ranges = idx_ranges
        self.processor = processor
        self.model_config = model_config
        self.model_args = model_args
        self.data_args = data_args
        self.training_args = training_args

    def __len__(self):
        return self.idx_ranges[-1][-1]

    def __getitem__(self, idx):
        for retry in range(self.data_args.max_retries + 1):
            try:
                # return self.fetch_data(idx)
                # return self.fetch_data_grpo(idx)
                return self.fetch_data_grpo_with_preprocessed_data(idx)
            except Exception as e:
                print(f'Error in loading {idx}: {type(e).__name__}({e})')
                idx = random.choice([i for i, t in enumerate(self.data_types) if t == self.data_types[idx]])

        raise RuntimeError(f'Data loading failed after {retry} retries')

    def map(self, *args, **kwargs):
        return self

    def fetch_data(self, idx):
        for (s, e), dataset in zip(self.idx_ranges, self.datasets):
            if s <= idx < e:
                meta = dataset[idx - s]
                break

        text = self.processor.apply_chat_template(meta['messages'])
        text = [text.strip()]

        images, videos = process_vision_info(meta['messages'], sanity_check=True)

        data = self.processor(text=text, images=images, videos=videos, return_tensors='pt')
        assert data['input_ids'].size(0) == 1

        data['input_ids'] = data['input_ids'][0]
        data['labels'] = preprocess(data['input_ids'], text[0], self.processor.tokenizer, self.model_args.conv_type)

        # insert segment start/end tokens
        if 'ss' in meta and 'se' in meta:
            video_grid_thw = data['video_grid_thw'][0]
            num_frames, window = int(video_grid_thw[0]), int(video_grid_thw[1] * video_grid_thw[2] / 4)
            assert num_frames * window * 4 == data['pixel_values_videos'].size(0)

            pos_s, pos_e = round(meta['ss'] * num_frames), round(meta['se'] * num_frames)
            pos_s, pos_e = min(max(0, pos_s), num_frames), min(max(0, pos_e), num_frames)
            assert pos_s <= pos_e, (num_frames, meta['ss'], meta['se'])

            base_idx = torch.nonzero(data['input_ids'] == self.model_config.vision_start_token_id).item()
            pos_s, pos_e = pos_s * window + base_idx + 1, pos_e * window + base_idx + 2

            input_ids = data['input_ids'].tolist()
            input_ids.insert(pos_s, self.model_config.seg_s_token_id)
            input_ids.insert(pos_e, self.model_config.seg_e_token_id)
            data['input_ids'] = torch.LongTensor(input_ids)

            labels = data['labels'].tolist()
            labels.insert(pos_s, IGNORE_INDEX)
            labels.insert(pos_e, IGNORE_INDEX)
            data['labels'] = torch.LongTensor(labels)

        if 'span' in meta:
            span, duration = meta['span'], meta['duration']

            pixel_values_videos, video_grid_thw = data['pixel_values_videos'], data['video_grid_thw']
            num_frames = int(video_grid_thw[0][0])

            assert video_grid_thw.size(0) == 1
            assert video_grid_thw.prod() == pixel_values_videos.size(0)

            # actual fps would be 1/2 of config (temporal patch size = 2)
            fps = num_frames / duration

            safe_span = [parse_span(b, duration, 1 / fps) for b in span]

            # num_reg_tokens -> num_bnds -> s & e
            timestamps = [[[s / duration, e / duration] for s, e in safe_span]]

            saliency, pos_inds = torch.zeros(num_frames), []
            for s, e in safe_span:
                span_ind = max(0, s * fps), min(e * fps, num_frames)
                pos_inds = list(range(math.ceil(span_ind[0]), math.ceil(span_ind[1])))
                assert len(pos_inds) > 0, f'empty pos_inds ({idx}): {fps} {num_frames} {duration} {span}'
                saliency[pos_inds] = 1

            assert saliency.any(), f'empty saliency ({idx}): {pos_inds} {fps} {num_frames} {duration} {span}'
            pos_clip = random.sample(saliency.nonzero()[:, 0].tolist(), 1)
            pos_clip = torch.LongTensor(pos_clip)

            data['timestamps'] = timestamps
            data['saliency'] = saliency
            data['pos_clip'] = pos_clip

        return data

    def fetch_data_grpo_with_preprocessed_data(self, idx):
        # 1) locate sample
        meta = {}
        for (s, e), dataset in zip(self.idx_ranges, self.datasets):
            if s <= idx < e:
                local_idx = idx - s
                anno = dataset.annos[local_idx] if hasattr(dataset, "annos") else {}
                # Cached datasets may not contain rich __getitem__ output.
                # Only fetch meta lazily if fallback to online processing is required.
                if hasattr(dataset, "__getitem__"):
                    try:
                        meta = dataset[local_idx]
                    except Exception:
                        meta = {}
                break
        else:
            raise IndexError(idx)

        # 2) parse problem / solution / duration / video_path
        problem = anno.get("query", None) or meta.get("query", None)
        if problem is None:
            raise KeyError(f"missing `query`/`problem` for idx={idx}")

        span = anno.get("span", None) or meta.get("span", None)
        if isinstance(span, (list, tuple)) and len(span) > 0 and isinstance(span[0], (list, tuple)):
            if len(span) == 1:
                # 单段: [[s, e]] -> (s, e)
                solution = (float(span[0][0]), float(span[0][1]))
            else:
                # 多段 (e.g. QVHighlights): [[s1,e1],[s2,e2],...] -> list of [s, e]
                solution = [[float(s), float(e)] for s, e in span]
        elif span is not None and len(span) == 2:
            solution = (float(span[0]), float(span[1]))
        else:
            raise ValueError(f"invalid span for idx={idx}: {span}")

        duration = float(anno.get("duration", meta.get("duration")))
        video_path = anno.get("video_path", None)

        # 3) prefer preprocessed path (generated by preprocess_dataset_any_duration.py)
        preprocessed_path = anno.get("preprocessed_path", None) or meta.get("preprocessed_path", None)
        if isinstance(preprocessed_path, (list, tuple)):
            preprocessed_path = preprocessed_path[0] if len(preprocessed_path) > 0 else ""

        video_tensor = None
        fps_list = None

        if isinstance(preprocessed_path, str) and preprocessed_path != "":
            video_pt = os.path.join(preprocessed_path, "video_inputs.pt")
            video_kwargs_json = os.path.join(preprocessed_path, "video_kwargs.json")

            if os.path.exists(video_pt) and os.path.exists(video_kwargs_json):
                loaded_video_inputs = torch.load(video_pt, map_location="cpu")
                # preprocess_dataset_any_duration.py 保存的是 video_inputs（通常是 list，单视频取第一个）
                if isinstance(loaded_video_inputs, list):
                    if len(loaded_video_inputs) == 0:
                        raise ValueError(f"empty video_inputs.pt at {video_pt}")
                    video_tensor = loaded_video_inputs[0]
                else:
                    video_tensor = loaded_video_inputs

                with open(video_kwargs_json, "r") as f:
                    vk = json.load(f)

                raw_fps = vk.get("fps", 2.0)
                if isinstance(raw_fps, list):
                    fps_list = raw_fps if len(raw_fps) > 0 else [2.0]
                else:
                    fps_list = [float(raw_fps)]

        # 4) fallback: online vision processing
        if video_tensor is None or fps_list is None:
            if not meta or "messages" not in meta:
                raise ValueError(
                    f"missing preprocessed tensors and no messages for online fallback at idx={idx}"
                )
            _, videos = process_vision_info(meta["messages"], sanity_check=True)
            if videos is None or len(videos) == 0:
                raise ValueError(f"no video inputs found at idx={idx}")
            video_tensor = videos[0]

            fps = 2.0
            for m in meta.get("messages", []):
                content = m.get("content", [])
                if isinstance(content, list):
                    for ele in content:
                        if isinstance(ele, dict) and ele.get("type") == "video":
                            fps = float(ele.get("fps", 2.0))
                            break
            fps_list = [fps]

        return {
            "problem": problem,
            "solution": solution,
            "video_path": video_path,
            "durations": duration,
            "video_inputs": [video_tensor],   # trainer 侧当前逻辑兼容
            "video_kwargs": {"fps": fps_list},
            "data_type": anno.get("data_type", None),
            "source": anno.get("source", None),
        }


    def fetch_data_grpo(self, idx):
        # 1) locate sample
        for (s, e), dataset in zip(self.idx_ranges, self.datasets):
            if s <= idx < e:
                local_idx = idx - s
                meta = dataset[local_idx]
                anno = dataset.annos[local_idx] if hasattr(dataset, "annos") else {}
                break
        else:
            raise IndexError(idx)

        # 2) parse vision inputs
        _, videos = process_vision_info(meta["messages"], sanity_check=True)
        if videos is None or len(videos) == 0:
            raise ValueError(f"no video inputs found at idx={idx}")
        video_tensor = videos[0]

        # 3) parse fps from messages
        fps = 2.0
        for m in meta.get("messages", []):
            content = m.get("content", [])
            if isinstance(content, list):
                for ele in content:
                    if isinstance(ele, dict) and ele.get("type") == "video":
                        fps = float(ele.get("fps", 2.0))
                        break

        # 4) parse problem / solution / duration / video_path
        problem = anno.get("query", None) or meta.get("query", None)
        if problem is None:
            raise KeyError(f"missing `query`/`problem` for idx={idx}")

        span = anno.get("span", None) or meta.get("span", None)
        if isinstance(span, (list, tuple)) and len(span) > 0 and isinstance(span[0], (list, tuple)):
            span = span[0]  # [[s, e]] -> [s, e]
        if span is None or len(span) != 2:
            raise ValueError(f"invalid span for idx={idx}: {span}")
        solution = (float(span[0]), float(span[1]))

        duration = float(anno.get("duration", meta.get("duration")))
        video_path = anno.get("video_path", None)

        return {
            "problem": problem,
            "solution": solution,
            "video_path": video_path,
            "durations": duration,
            "video_inputs": [video_tensor],
            "video_kwargs": {"fps": [fps]},
            "data_type": anno.get("data_type", None),
            "source": anno.get("source", None),
        }

if __name__ == '__main__' :
    import videomind.dataset  # ensure sub_classes imported
    from videomind.dataset.hybrid import DATASETS as PKG_DATASETS
    DATASETS = PKG_DATASETS
    from types import SimpleNamespace
    from transformers import AutoProcessor, AutoConfig
    model_path = os.environ.get('MODEL_NAME_OR_PATH', 'Qwen/Qwen2.5-VL-7B-Instruct')
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)


    # 2) 给 config 补齐 vision_start_token_id / seg_s_token_id / seg_e_token_id
    tok = processor.tokenizer

    # 2.1 视觉 start token（如果 config 没有就手动补）
    if not hasattr(model_config, "vision_start_token_id") or model_config.vision_start_token_id is None:
        # Qwen 系一般有 <|vision_start|>
        model_config.vision_start_token_id = tok.convert_tokens_to_ids("<|vision_start|>")


    # 3) 准备 model_args / data_args / training_args（最小字段即可）
    model_args = SimpleNamespace(conv_type="chatml")  # 你的 preprocess() 里需要的 conv_type

    data_args = SimpleNamespace(
        datasets="ego4d_naq,didemo,queryd,hirest_grounding,coin,momentor,youcook2",   # 这里填你实际注册的 dataset key，可逗号分隔多个
        # datasets="didemo,queryd,hirest_grounding,coin,momentor,youcook2", 
        # datasets="ego4d_naq",
        # datasets="didemo",
        # datasets='queryd',
        # datasets='hirest_grounding',
        # datasets='coin',
        # datasets='momentor',
        # datasets='youcook2',
        # datasets='charades_sta',
        max_retries=3,
        per_dataset_max_samples={
            'didemo': 8000,      # 20%, 8k (32k)
            'coin': 5000,        # 12%, 5k (28k)
            'youcook2': 5000,    # 13%, 5k (9k)
            'queryd': 5000,      # 12%, 5k (8k)
            'hirest_grounding': 3500,   # 10%, 3.5k (4k)
            'momentor': 7000,    # 18%, 7k (82k)
            'ego4d_naq': 6000    # 15%, 6k
        }, # 每个子 dataset 的样本上限；未配置的子 dataset 不下采样
        min_num_words=-1,  # 过滤掉长度小于 min_num_words 的样本 （单位：词）
        max_num_words=-1,  # 过滤掉长度大于 max_num_words 的样本
        min_video_len=-1,  # 过滤掉长度小于 min_video_len 的样本 （单位：秒）
        max_video_len=-1,  # 过滤掉长度大于 max_video_len 的样本
        hybrid_cache_path=None,  # 指定 cache 目录路径，若为 None 则自动生成（目录下含 data.pt + meta.json）
        hybrid_downsample_seed=12345,  # 下采样随机种子，保证每次下采样结果一致
        hybrid_strict_preprocessed_check=False, # 是否严格检查预处理数据的存在（如 video_inputs.pt 等）
    )


    training_args = SimpleNamespace(local_rank=-1)  # 单卡/非分布式一般用 -1



    # 5) 初始化 HybridDataset
    ds = HybridDataset(
        processor=processor,
        model_config=model_config,
        model_args=model_args,
        data_args=data_args,
        training_args=training_args
    )

    # 6) 取一个样本看看输出 keys
    sample = ds[0]

