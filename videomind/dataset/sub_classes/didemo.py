# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import random
import os

import nncore
import numpy as np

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


@DATASETS.register(name='didemo')
class DiDeMoDataset(GroundingDataset):

    ANNO_PATH_TRAIN = 'data/didemo/train_data.json'
    ANNO_PATH_VALID = 'data/didemo/val_data.json'
    ANNO_PATH_TEST = 'data/didemo/test_data.json'

    # VIDEO_ROOT = 'data/didemo/videos_3fps_480_noaudio'
    VIDEO_ROOT = 'data/didemo/videos'
    DURATIONS = 'data/didemo/durations.json'
    PREPROCESSED_ROOT = 'didemo_preprocessed_data'

    UNIT = 1.0

    @classmethod
    def load_annos(self, split='train'):
        split_name = {'train': 'train', 'valid': 'valid', 'test': 'test'}.get(split, split)
        if split == 'train':
            raw_annos = nncore.load(self.ANNO_PATH_TRAIN)
        elif split == 'valid':
            raw_annos = nncore.load(self.ANNO_PATH_VALID)
        else:
            raw_annos = nncore.load(self.ANNO_PATH_TEST)

        durations = nncore.load(self.DURATIONS)

        annos = []
        for raw_anno in raw_annos:
            vid = raw_anno['video'].split('.')[0]
            video_path = nncore.join(self.VIDEO_ROOT, vid + '.mp4')
            if not os.path.isfile(video_path):
                continue
            preprocessed_path = nncore.join(self.PREPROCESSED_ROOT, split_name, 'videos', str(vid).replace('/', '_'))
            if not os.path.exists(preprocessed_path):
                print(f"Warning: Preprocessed path not found for vid: {vid}, skipping this video")
                continue

            # apply mean on multiple spans
            span = np.array(raw_anno['times']).mean(axis=0).tolist()
            span = [round(span[0] * 5), round((span[1] + 1) * 5)]

            # augment spans during training
            if split == 'train':
                offset = random.randint(-2, 2)
                span = [span[0] + offset, span[1] + offset]

            anno = dict(
                source='didemo',
                data_type='grounding',
                video_path=video_path,
                duration=durations[vid],
                query=parse_query(raw_anno['description']),
                span=[span],
                preprocessed_path=preprocessed_path)

            if split == 'train' and  filter_fun(anno):
                continue 

            annos.append(anno)

        return annos


