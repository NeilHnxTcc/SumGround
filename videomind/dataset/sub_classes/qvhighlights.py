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
    # 保留多段 span 样本（QVHighlights 的核心特性），只过滤无效 span
    # 检查所有 span 段：任何一段长度 <1 或 >=200 则过滤
    for s in span:
        seg_len = s[1] - s[0]
        if seg_len < 1 or seg_len >= 200:
            return True
    if duration < 10 :
        return True
    if should_filter_query(query, query_filter_config):
        return True
    if len(query.split(' ')) > 30:
        return True
    return False


@DATASETS.register(name='qvhighlights')
class QVHighlightsDataset(GroundingDataset):

    ANNO_PATH_TRAIN = 'data/qvhighlights/highlight_train_release.jsonl'
    ANNO_PATH_VALID = 'data/qvhighlights/highlight_val_release.jsonl'
    ANNO_PATH_TEST = 'data/qvhighlights/highlight_test_release.jsonl'

    VIDEO_ROOT = 'data/qvhighlights/videos'
    PREPROCESSED_ROOT = 'qvhighlights_preprocessed_data'

    UNIT = 2.0

    @classmethod
    def load_annos(self, split='train'):
        if split == 'train':
            raw_annos = nncore.load(self.ANNO_PATH_TRAIN)
        elif split == 'valid':
            raw_annos = nncore.load(self.ANNO_PATH_VALID)
        else:
            print('WARNING: Test split does not have ground truth annotations')
            raw_annos = nncore.load(self.ANNO_PATH_TEST)

        annos = []
        for raw_anno in raw_annos:
            vid = raw_anno['vid']
            qid = raw_anno['qid']

            video_path = nncore.join(self.VIDEO_ROOT, vid + '.mp4')
            if not os.path.isfile(video_path):
                continue

            video_key = str(vid).replace('/', '_')
            preprocessed_path = nncore.join(self.PREPROCESSED_ROOT, split, 'videos', video_key)
            if not os.path.exists(preprocessed_path):
                print(f"Warning: Preprocessed path not found for vid: {vid}, skipping this video")
                continue

            anno = dict(
                source='qvhighlights',
                data_type='grounding',
                video_path=video_path,
                duration=raw_anno['duration'],
                query=parse_query(raw_anno['query']),
                span=raw_anno.get('relevant_windows'),
                vid=vid,
                qid=qid,
                preprocessed_path=preprocessed_path)

            if split == 'train' and filter_fun(anno):
                continue

            annos.append(anno)

        return annos


@DATASETS.register(name='qvhighlights_single')
class QVHighlightsSingleDataset(QVHighlightsDataset):

    @classmethod
    def load_annos(self, split='train'):
        assert split == 'train'

        raw_annos = nncore.load(self.ANNO_PATH_TRAIN)

        annos = []
        for raw_anno in raw_annos:
            # skip samples with multiple moments
            if len(raw_anno['relevant_windows']) > 1:
                continue

            vid = raw_anno['vid']

            video_path = nncore.join(self.VIDEO_ROOT, vid + '.mp4')
            if not os.path.isfile(video_path):
                continue

            video_key = str(vid).replace('/', '_')
            preprocessed_path = nncore.join(self.PREPROCESSED_ROOT, split, 'videos', video_key)
            if not os.path.exists(preprocessed_path):
                print(f"Warning: Preprocessed path not found for vid: {vid}, skipping this video")
                continue

            anno = dict(
                source='qvhighlights_single',
                data_type='grounding',
                video_path=video_path,
                duration=raw_anno['duration'],
                query=parse_query(raw_anno['query']),
                span=raw_anno.get('relevant_windows'),
                preprocessed_path=preprocessed_path)

            if filter_fun(anno):
                continue

            annos.append(anno)

        return annos
