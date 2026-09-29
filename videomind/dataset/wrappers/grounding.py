# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import copy

from torch.utils.data import Dataset

from sumground.prompts import TemporalGroundingPrompts

GROUNDER_PROMPT = TemporalGroundingPrompts.TEMPLATE_STAGE1


class GroundingDataset(Dataset):

    def __init__(self, processor, model_args, data_args, training_args):
        super(GroundingDataset, self).__init__()

        raw_annos = self.load_annos()

        min_num_words = getattr(data_args, 'min_num_words', -1)
        max_num_words = getattr(data_args, 'max_num_words', -1)
        min_video_len = getattr(data_args, 'min_video_len', -1)
        max_video_len = getattr(data_args, 'max_video_len', -1)

        annos = []
        for anno in raw_annos:
            num_words = len(anno['query'].split(' '))
            if min_num_words >= 0 and num_words < min_num_words:
                continue
            if max_num_words >= 0 and num_words > max_num_words:
                continue
            if min_video_len >= 0 and anno.get('duration', float('inf')) < min_video_len:
                continue
            if max_video_len >= 0 and anno.get('duration', 0) > max_video_len:
                continue
            annos.append(anno)

        self.annos = annos
        self.raw_length = len(raw_annos)
        self.processor = processor
        self.model_args = model_args
        self.data_args = data_args
        self.training_args = training_args

    def __len__(self):
        return len(self.annos)

    def __getitem__(self, idx):
        anno = copy.deepcopy(self.annos[idx])

        video_path, duration, query, span = anno['video_path'], anno['duration'], anno['query'], anno['span']

        messages = [{
            'role':
            'user',
            'content': [{
                'type': 'video',
                'video': video_path,
                'min_pixels': 16 * 28 * 28,
                'max_pixels': 3600 * 28 * 28,
                'fps': 2.0
            }, {
                'type': 'text',
                'text': GROUNDER_PROMPT.replace('[EVENT]', query)
            }]
        }]

        meta = dict(messages=messages, span=span, duration=duration, query=query)
        return meta
