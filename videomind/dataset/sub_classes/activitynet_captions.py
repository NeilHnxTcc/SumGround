# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import os
from collections import OrderedDict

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
    if duration < 10:
        return True
    if should_filter_query(query, query_filter_config):
        return True
    if len(query.split(' ')) > 30:
        return True
    return False


@DATASETS.register(name='activitynet_captions')
class ActivitynetCaptionsDataset(GroundingDataset):

    ANNO_PATH_TRAIN = 'data/activitynet_captions/train.json'
    ANNO_PATH_VALID = 'data/activitynet_captions/val_1.json'
    ANNO_PATH_TEST = 'data/activitynet_captions/val_2.json'

    VIDEO_ROOT = 'data/activitynet/videos'
    DURATIONS = 'data/activitynet/durations.json'
    PREPROCESSED_ROOT = 'activitynet_captions_preprocessed_data'

    UNIT = 0.01

    @classmethod
    def load_annos(self, split='train'):
        if split == 'train':
            raw_annos = nncore.load(self.ANNO_PATH_TRAIN, object_pairs_hook=OrderedDict)
        elif split == 'valid':
            raw_annos = nncore.load(self.ANNO_PATH_VALID, object_pairs_hook=OrderedDict)
        else:
            raw_annos = nncore.load(self.ANNO_PATH_TEST, object_pairs_hook=OrderedDict)

        durations = nncore.load(self.DURATIONS)

        annos = []
        for vid, raw_anno in raw_annos.items():
            video_path = nncore.join(self.VIDEO_ROOT, vid + '.mp4')
            if not os.path.isfile(video_path):
                continue

            video_key = str(vid).replace('/', '_')
            preprocessed_path = nncore.join(self.PREPROCESSED_ROOT, split, 'videos', video_key)
            if not os.path.exists(preprocessed_path):
                print(f"Warning: Preprocessed path not found for vid: {vid}, skipping this video")
                continue

            for query, span in zip(raw_anno['sentences'], raw_anno['timestamps']):
                anno = dict(
                    source='activitynet_captions',
                    data_type='grounding',
                    video_path=video_path,
                    duration=durations[vid],
                    query=parse_query(query),
                    span=[span],
                    preprocessed_path=preprocessed_path)

                if split == 'train' and filter_fun(anno):
                    continue

                annos.append(anno)

        return annos


@DATASETS.register(name='activitynet_captions_bias')
class ActivitynetCaptionsBiasDataset(ActivitynetCaptionsDataset):

    @classmethod
    def load_annos(self, split='train'):
        if split == 'train':
            raw_annos = nncore.load(self.ANNO_PATH_TRAIN, object_pairs_hook=OrderedDict)
        elif split == 'valid':
            raw_annos = nncore.load(self.ANNO_PATH_VALID, object_pairs_hook=OrderedDict)
        else:
            raw_annos = nncore.load(self.ANNO_PATH_TEST, object_pairs_hook=OrderedDict)

        durations = nncore.load(self.DURATIONS)

        annos = []
        for vid, raw_anno in raw_annos.items():
            assert len(raw_anno['sentences']) == len(raw_anno['timestamps'])

            video_path = nncore.join(self.VIDEO_ROOT, vid + '.mp4')
            if not os.path.isfile(video_path):
                continue

            video_key = str(vid).replace('/', '_')
            preprocessed_path = nncore.join(self.PREPROCESSED_ROOT, split, 'videos', video_key)
            if not os.path.exists(preprocessed_path):
                print(f"Warning: Preprocessed path not found for vid: {vid}, skipping this video")
                continue

            for i in range(len(raw_anno['sentences']) - 1):
                span_a = raw_anno['timestamps'][i]
                span_b = raw_anno['timestamps'][i + 1]

                if span_b[0] - span_a[1] < 3:
                    query_a = parse_query(f"The moment before {raw_anno['sentences'][i + 1]}")
                    query_b = parse_query(f"The moment after {raw_anno['sentences'][i]}")

                    anno_a = dict(
                        source='activitynet_captions_bias',
                        data_type='grounding',
                        video_path=video_path,
                        duration=durations[vid],
                        query=query_a,
                        span=[span_a],
                        preprocessed_path=preprocessed_path)

                    anno_b = dict(
                        source='activitynet_captions_bias',
                        data_type='grounding',
                        video_path=video_path,
                        duration=durations[vid],
                        query=query_b,
                        span=[span_b],
                        preprocessed_path=preprocessed_path)

                    if split == 'train' and filter_fun(anno_a):
                        pass
                    else:
                        annos.append(anno_a)

                    if split == 'train' and filter_fun(anno_b):
                        pass
                    else:
                        annos.append(anno_b)

        return annos
