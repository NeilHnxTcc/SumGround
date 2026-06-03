import os
import json
from collections import OrderedDict
import random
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




# def filter_fun(anno):
#     duration = anno['duration']
#     query = anno['query']
#     span = anno['span']
#     if len(span) > 1 or span[0][1] - span[0][0] < 1:
#         return True
#     if duration and (duration < 10 or duration > 3600):
#         return True
#     num_words = len(query.split(' '))
#     if (num_words < 3 or num_words > 30):
#         return True
#     return False

@DATASETS.register(name='momentor')
class MomentorDataset(GroundingDataset):
    """
    Momentor grounding dataset adapter.

    Assumptions:
    - annotations are under data/Momentor/data/
    - videos are under data/Momentor/videos/
    - currently used for training split only (similar to queryd)
    """

    # 你可以先只用一个文件，跑通后再合并更多文件
    ANNO_PATHS = [
        # 'data/Momentor/data/GESM_data.json', # 这个是做事件序列的，我们用不到
        # 'data/Momentor/data/Moment-10M_0.json',
        # 'data/Momentor/data/Moment-10M_1.json',
        'data/Momentor/data/Moment-10M_filtered.json',
    ]
    DURATION_PATH = 'data/Momentor/data/videos_selected_duration.json'

    VIDEO_ROOT = 'data/Momentor/videos_selected'
    PREPROCESSED_ROOT = 'momentor_preprocessed_data'
    UNIT = 1.0

    @classmethod
    def _load_duration_map(self):
        if not os.path.exists(self.DURATION_PATH):
            return {}
        with open(self.DURATION_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        return data

    @classmethod
    def load_annos(self, split='train'):
        # 先按 queryd 风格只做 train；如果你有 val/test 再扩展
        assert split == 'train'
        split_name = {'train': 'train', 'valid': 'valid', 'test': 'test'}.get(split, split)

        annos = []
        duration_map = self._load_duration_map()

        for anno_path in self.ANNO_PATHS:
            if not os.path.exists(anno_path):
                continue
            
            
            raw = nncore.load(anno_path, object_pairs_hook=OrderedDict)
            for video_name, value in raw.items():
                # value is like: OrderedDict([('segment_locate_data', [OrderedDict([...]), ...])])
                if not isinstance(value, dict):
                    continue
                if 'segment_locate_data' not in value:
                    continue
                video_path = nncore.join(self.VIDEO_ROOT, video_name + '.mp4')
                if not os.path.exists(video_path):
                    continue
                preprocessed_path = nncore.join(self.PREPROCESSED_ROOT, split_name, 'videos',
                                                str(video_name).replace('/', '_'))
                if not os.path.exists(preprocessed_path):
                    print(f"Warning: Preprocessed path not found for video_name: {video_name}, skipping this video")
                    continue

                samples = value['segment_locate_data']
                sub_annos = []
                for sample in samples:
                    try:
                        timestamp = sample['variables']['moment']
                        query = sample['variables']['content']
                    except KeyError:
                        continue  # skip ill-formatted samples

                    duration = (
                        duration_map.get(video_name)
                        or duration_map.get(video_name + '.mp4')
                        or duration_map.get(os.path.splitext(video_name)[0])
                    )
                    if duration is None:
                        continue  # skip this anno if no duration
                    anno = dict(
                        source='momentor',
                        data_type='grounding',
                        video_path=video_path,
                        duration=duration,
                        query=query,
                        span=[timestamp],
                        preprocessed_path=preprocessed_path
                    )
                    # Optionally filter for 'train'
                    if split == 'train' and filter_fun(anno):
                        continue
                    sub_annos.append(anno)
                if len(sub_annos) > 0:
                    sub_annos = random.sample(sub_annos, min(len(sub_annos), 3))
                    annos.extend(sub_annos)
                    
        return annos