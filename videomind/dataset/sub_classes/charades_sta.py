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


@DATASETS.register(name='charades_sta')
class CharadesSTADataset(GroundingDataset):

    ANNO_PATH_TRAIN = 'data/charades_sta/charades_sta_train.txt'
    ANNO_PATH_TEST = 'data/charades_sta/charades_sta_test.txt'

    VIDEO_ROOT = 'data/charades_sta/videos'
    DURATIONS = 'data/charades_sta/durations.json'
    PREPROCESSED_ROOT = 'charades_sta_preprocessed_data'

    UNIT = 0.1

    @classmethod
    def load_annos(self, split='train'):
        if split == 'train':
            raw_annos = nncore.load(self.ANNO_PATH_TRAIN)
        else:
            raw_annos = nncore.load(self.ANNO_PATH_TEST)

        durations = nncore.load(self.DURATIONS)

        annos = []
        for raw_anno in raw_annos:
            info, query = raw_anno.split('##')
            vid, s, e = info.split()
            video_path = nncore.join(self.VIDEO_ROOT, vid + '.mp4')
            if not os.path.isfile(video_path):
                continue

            video_key = str(vid).replace('/', '_')
            preprocessed_path = nncore.join(self.PREPROCESSED_ROOT, split, 'videos', video_key)
            if not os.path.exists(preprocessed_path):
                print(f"Warning: Preprocessed path not found for video: {vid}, skipping this video")
                continue

            anno = dict(
                source='charades_sta',
                data_type='grounding',
                video_path=video_path,
                duration=durations[vid],
                query=parse_query(query),
                span=[[float(s), float(e)]],
                preprocessed_path=preprocessed_path,
            )

            if split == 'train' and filter_fun(anno):
                continue

            annos.append(anno)

        return annos
