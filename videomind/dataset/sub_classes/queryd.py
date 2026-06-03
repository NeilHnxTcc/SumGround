import os
import nncore

from videomind.dataset.hybrid import DATASETS
from videomind.dataset.wrappers import GroundingDataset
from videomind.utils.parser import parse_query
import torch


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


# # 用于做压力测试
# def filter_fun(anno, query_filter_config=QUERY_FILTER_CONFIG):
#     duration = anno['duration']
#     query = anno['query']
#     span = anno['span']
#     if len(span) > 1 or span[0][1] - span[0][0] < 1 or span[0][1] - span[0][0] >= 200:
#         return True
#     if duration < 600:
#         return True
#     if should_filter_query(query, query_filter_config):
#         return True
#     return False




# def filter_fun(anno):
#     duration = anno['duration']
#     query = anno['query']
#     span = anno['span']
#     preprocessed_path = anno['preprocessed_path']
#     if len(span) > 1 or span[0][1] - span[0][0] < 1:
#         return True
#     if duration < 10 or duration > 1800:
#         return True
        
#     # if duration < 550 or duration > 650:
#     #     return True

#     # if 'lx9fHzJe9wY' not in preprocessed_path:
#     #     return True

#     num_words = len(query.split(' '))
#     if (num_words < 3 or num_words > 30):
#         return True

#     return False


@DATASETS.register(name='queryd')
class QuerYDDataset(GroundingDataset):
    VID_PATH = 'data/queryd/train_list.txt'
    QUERY_PATH = 'data/queryd/raw_captions_combined_filtered-v2.pkl'
    SPAN_PATH = 'data/queryd/times_captions_combined_filtered-v2.pkl'
    VIDEO_ROOT = 'data/queryd/videos'
    DURATIONS = 'data/queryd/durations.json'

    # 指向 preprocess_dataset_any_duration.py 的输出目录
    PREPROCESSED_ROOT = 'queryd_preprocessed_data'

    UNIT = 0.001

    @classmethod
    def load_annos(self, split='train'):
        assert split == 'train'

        vids = nncore.load(self.VID_PATH)
        queries = nncore.load(self.QUERY_PATH)
        spans = nncore.load(self.SPAN_PATH)
        durations = nncore.load(self.DURATIONS)

        annos = []
        for vid in vids:
            for query, span in zip(queries[vid], spans[vid]):
                video_name = vid[6:]
                if video_name not in durations:
                    continue

                video_key = str(video_name).replace('/', '_')
                preprocessed_path = nncore.join(self.PREPROCESSED_ROOT, 'train', 'videos', video_key)

                if not os.path.exists(preprocessed_path):
                    print(f"Warning: Preprocessed path not found for video_name: {video_name}, skipping this video")
                    continue
                video_path = nncore.join(self.VIDEO_ROOT, video_name + '.mp4')
                if not os.path.isfile(video_path):
                    continue

                anno = dict(
                    source='queryd',
                    data_type='grounding',
                    video_path=video_path,
                    duration=durations[video_name],
                    query=parse_query(' '.join(query)),
                    span=[span],
                    preprocessed_path=preprocessed_path,  # 关键：让 hybrid 能读到
                )

                if split == 'train' and filter_fun(anno):
                    continue

                annos.append(anno)

        return annos