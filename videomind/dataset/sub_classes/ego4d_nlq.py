# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import os

import nncore

from videomind.dataset.hybrid import DATASETS
from videomind.dataset.wrappers import GroundingDataset
from videomind.utils.parser import parse_query

from videomind.dataset.sub_classes.filter import should_filter_query, QueryFilterConfig

QUERY_FILTER_CONFIG = QueryFilterConfig(use_audio=False)


def filter_fun(anno, query_filter_config=QUERY_FILTER_CONFIG):
    duration = anno['duration']
    query = anno['query']
    span = anno['span']
    if len(span) > 1 or span[0][1] - span[0][0] < 1 or span[0][1] - span[0][0] >= 200:
        return True
    if duration < 10 :
        return True
    if should_filter_query(query, query_filter_config):
        return True
    if len(query.split(' ')) > 30:
        return True
    return False


@DATASETS.register(name='ego4d_nlq')
class Ego4DNLQDataset(GroundingDataset):

    ANNO_PATH_TRAIN = 'data/ego4d_nlq/nlq_train.jsonl'
    ANNO_PATH_VALID = 'data/ego4d_nlq/nlq_val.jsonl'

    VIDEO_ROOT = "data/ego4d/v2/"
    PREPROCESSED_ROOT = 'ego4d_nlq_clip_preprocessed_data'

    UNIT = 0.001

    @classmethod
    def load_annos(self, split='train'):
        split_name = {'train': 'train', 'valid': 'valid'}.get(split, split)
        if split == 'train':
            raw_annos = nncore.load(self.ANNO_PATH_TRAIN)
        else:
            raw_annos = nncore.load(self.ANNO_PATH_VALID)

        annos = []
        for raw_anno in raw_annos:
            assert len(raw_anno['relevant_windows']) == 1

            # NLQ 标注里 vid 是 clip_uid，video_uid 是原始长视频 uid
            clip_uid = raw_anno['vid']
            video_uid = raw_anno.get('video_uid', clip_uid)
            video_path = nncore.join(self.VIDEO_ROOT, video_uid + '.mp4')

            # 预处理目录按 clip_uid 存储
            preprocessed_path = nncore.join(self.PREPROCESSED_ROOT, split_name, 'videos', str(clip_uid).replace('/', '_'))
            if not os.path.exists(preprocessed_path):
                print(f"Warning: Preprocessed path not found for clip: {clip_uid} (video: {video_uid}), skipping")
                continue

            anno = dict(
                source='ego4d_nlq',
                data_type='grounding',
                video_path=video_path,
                duration=raw_anno['duration'],
                query=parse_query(raw_anno['query']),
                span=raw_anno['relevant_windows'],
                preprocessed_path=preprocessed_path)

            if split == 'train' and filter_fun(anno):
                continue

            annos.append(anno)

        return annos
