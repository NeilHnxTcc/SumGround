# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

from collections import OrderedDict
from pathlib import Path
import json
import random
import os
import nncore

from videomind.dataset.hybrid import DATASETS
from videomind.dataset.wrappers import GroundingDataset
from videomind.utils.parser import parse_query


from videomind.dataset.sub_classes.filter import should_filter_query, QueryFilterConfig

QUERY_FILTER_CONFIG = QueryFilterConfig(use_audio=False)

# ego4d.json 路径（用于 clip_uid -> video_uid 映射）
_EGO4D_JSON_CANDIDATES = [
    Path(os.environ.get("EGO4D_JSON", "data/ego4d/ego4d.json")),
]

_clip_map_cache = None  # clip_uid -> clip_info dict
_video_dur_cache = None  # video_uid -> duration


def _load_ego4d_clip_map():
    """加载 ego4d.json 构建 clip_uid -> {video_uid, video_start_sec, ...} 映射（带缓存）"""
    global _clip_map_cache, _video_dur_cache
    if _clip_map_cache is not None:
        return _clip_map_cache, _video_dur_cache

    ego4d_json = None
    for cand in _EGO4D_JSON_CANDIDATES:
        if cand.exists():
            ego4d_json = cand
            break

    clip_map = {}
    video_dur_map = {}
    if ego4d_json is not None:
        with ego4d_json.open("r", encoding="utf-8") as f:
            ego4d = json.load(f)
        for c in ego4d.get("clips", []):
            cuid = c.get("clip_uid")
            if cuid:
                clip_map[cuid] = c
        for v in ego4d.get("videos", []):
            vuid = v.get("video_uid")
            dur = v.get("duration_sec")
            if vuid and dur is not None:
                video_dur_map[vuid] = float(dur)
        print(f"[ego4d_naq] Loaded {len(clip_map)} clips and {len(video_dur_map)} video durations from {ego4d_json}")
    else:
        print(f"[ego4d_naq] WARNING: ego4d.json not found, clip_uid->video_uid mapping unavailable")

    _clip_map_cache = clip_map
    _video_dur_cache = video_dur_map
    return clip_map, video_dur_map




def filter_fun(anno, query_filter_config=QUERY_FILTER_CONFIG):
    duration = anno['duration']
    query = anno['query']
    span = anno['span']
    if len(span) > 1 or span[0][1] - span[0][0] < 1 or span[0][1] - span[0][0] >= 200:
        return True
    if duration < 10:
        return True
    if should_filter_query(query, query_filter_config):
        return True
    if len(query.split(' ')) > 30:
        return True
    return False



# def filter_fun(anno):
#     duration = anno['duration']
#     query = anno['query']
#     span = anno['span']
#     if len(span) > 1 or span[0][1] - span[0][0] < 1:
#         return True
#     if duration < 10 or duration > 3600:
#         return True
#     num_words = len(query.split(' '))
#     if (num_words < 3 or num_words > 30):
#         return True
#     return False

@DATASETS.register(name='ego4d_naq')
class Ego4DNaQDataset(GroundingDataset):
    ANNO_PATH_TRAIN = 'data/ego4d_naq/train.json'
    ANNO_PATH_VALID = 'data/ego4d_naq/val.json'
    ANNO_PATH_TEST = 'data/ego4d_naq/test.json'

    VIDEO_ROOT = "data/ego4d/v2/"
    PREPROCESSED_ROOT = 'ego4d_naq_clip_preprocessed_data'


    UNIT = 0.001

    @classmethod
    def load_annos(self, split='train'):
        split_name = {'train': 'train', 'valid': 'valid', 'test': 'test'}.get(split, split)
        if split == 'train':
            raw_annos = nncore.load(self.ANNO_PATH_TRAIN, object_pairs_hook=OrderedDict)
        elif split == 'valid':
            raw_annos = nncore.load(self.ANNO_PATH_VALID, object_pairs_hook=OrderedDict)
        else:
            raw_annos = nncore.load(self.ANNO_PATH_TEST, object_pairs_hook=OrderedDict)

        # 加载 clip_uid -> video_uid 映射（与 preprocess_dataset_tbptt.py 保持一致）
        clip_map, video_dur_map = _load_ego4d_clip_map()

        annos = []

        for clip_uid, raw_anno in raw_annos.items():
            # ---- clip_uid -> video_uid 映射 ----
            clip_info = clip_map.get(clip_uid, {})
            video_uid = clip_info.get("video_uid", clip_uid)  # fallback to clip_uid
            video_start_sec = float(clip_info.get("video_start_sec", 0.0))
            video_end_sec = clip_info.get("video_end_sec", None)

            # duration: clip duration (preprocessed data is clip-level, no cropping needed)
            if video_end_sec is not None:
                clip_duration = float(video_end_sec) - video_start_sec
            else:
                clip_duration = raw_anno['num_frames'] / raw_anno['fps']

            meta = dict()
            for span, query in zip(raw_anno['exact_times'], raw_anno['sentences']):
                # exact_times are already clip-relative — keep as-is
                span = [round(span[0], 3), round(span[1], 3)]

                query = parse_query(query)

                # bad samples
                if split == 'train' and '#unsure' in query:
                    continue

                if query not in meta:
                    meta[query] = []

                meta[query].append(span)

            sub_annos = []
            for query, span in meta.items():
                # video_path uses video_uid (for potential online fallback)
                video_path = nncore.join(self.VIDEO_ROOT, video_uid + '.mp4')

                # Preprocessed path uses clip_uid (matches preprocess_dataset_tbptt.py output)
                preprocessed_path = nncore.join(self.PREPROCESSED_ROOT, split_name, 'videos', str(clip_uid).replace('/', '_'))

                if not os.path.exists(preprocessed_path):
                    print(f"Warning: Preprocessed path not found for clip: {clip_uid} (video: {video_uid}), skipping")
                    continue

                anno = dict(
                    source='ego4d_naq',
                    data_type='grounding',
                    video_path=video_path,
                    duration=clip_duration,
                    query=query,
                    span=span,
                    preprocessed_path=preprocessed_path)

                # No video_start_sec / video_end_sec needed — tensor is already clip-level

                if split == 'train' and filter_fun(anno):
                    continue 

                sub_annos.append(anno)

            annos.extend(sub_annos)

        return annos




# if __name__ == '__main__' :
#     # test the dataset
#     dataset = Ego4DNaQDataset()
#     print(len(dataset))
#     print(dataset[0])



    