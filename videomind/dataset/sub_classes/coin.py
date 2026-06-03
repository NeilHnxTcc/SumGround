# Copyright (c) 2026. Licensed under the BSD-3-Clause License.

from collections import OrderedDict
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
    if duration < 10:
        return True
    if should_filter_query(query, query_filter_config):
        return True
    if len(query.split(' ')) > 30:
        return True
    return False



@DATASETS.register(name='coin')
class COINDataset(GroundingDataset):
    """
    COIN step grounding dataset.

    Expected annotation format (COIN.json):
      {
        "database": {
          "<video_id>": {
            "subset": "training" | "validation" | "testing",
            "duration": <float>,
            "annotation": [{"segment": [s, e], "label": "..."} , ...],
            ...
          },
          ...
        }
      }
    """

    ANNO_PATH = 'data/coin/COIN.json'

    # COIN videos are typically identified by 11-char YouTube ids.
    # Put your preprocessed mp4s under this directory as "<video_id>.mp4".
    # VIDEO_ROOT = 'data/coin/videos_3fps_480_noaudio'
    VIDEO_ROOT = 'data/coin/videos'
    PREPROCESSED_ROOT = 'coin_preprocessed_data'
    UNIT = 1.0

    @classmethod
    def load_annos(cls, split='train'):
        split_map = {'train': 'training', 'valid': 'validation', 'test': 'testing'}
        split_name_map = {'train': 'train', 'valid': 'valid', 'test': 'test'}
        if split not in split_map:
            raise ValueError(f'unknown split: {split}')

        raw = nncore.load(cls.ANNO_PATH, object_pairs_hook=OrderedDict)
        db = raw.get('database', {})

        # Optional existence check to avoid broken video paths.
        # If VIDEO_ROOT doesn't exist yet, skip this check.
        try:
            all_videos = nncore.ls(cls.VIDEO_ROOT, ext='.mp4')
            all_videos = set(v[:11] for v in all_videos)
        except Exception:
            all_videos = set()

        annos = []
        for vid, meta in db.items():
            if meta.get('subset') != split_map[split]:
                continue

            if all_videos and vid not in all_videos:
                continue

            video_path = nncore.join(cls.VIDEO_ROOT, vid + '.mp4')
            if not os.path.isfile(video_path):
                continue
            preprocessed_path = nncore.join(cls.PREPROCESSED_ROOT, split_name_map[split], 'videos',
                                            str(vid).replace('/', '_'))
            if not os.path.exists(preprocessed_path):
                print(f"Warning: Preprocessed path not found for vid: {vid}, skipping this video")
                continue

            duration = float(meta.get('duration', 0))
            for step in meta.get('annotation', []):
                seg = step.get('segment', None)
                label = step.get('label', '')
                if not seg or len(seg) != 2:
                    continue

                anno = dict(
                    source='coin',
                    data_type='grounding',
                    video_path=video_path,
                    duration=duration,
                    query=parse_query(label),
                    span=[seg],
                    preprocessed_path=preprocessed_path,
                )
                if split == 'train' and  filter_fun(anno):
                    continue 
                
                annos.append(anno)

        return annos


# if __name__ == '__main__':
#     # test the conindataset  
    