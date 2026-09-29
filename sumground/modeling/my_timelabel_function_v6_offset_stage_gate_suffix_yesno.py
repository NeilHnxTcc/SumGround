
from typing import List, Optional, Tuple, Union

import torch

from transformers.image_utils import ImageInput, VideoInput
from transformers.processing_utils import Unpack
from transformers.tokenization_utils_base import PreTokenizedInput, TextInput
from transformers.feature_extraction_utils import BatchFeature
from transformers.models.qwen2_5_vl.processing_qwen2_5_vl import Qwen2_5_VLProcessorKwargs

import transformers

from sumground.modeling.my_qwen_function_v6 import _find_subseq_starts_end_1d_timestamp
from sumground.modeling.my_qwen_function_v6 import _find_subseq_starts_1d


def date_processing_qwen2_5_vl__call__(
        self,
        images: ImageInput = None,
        text: Union[TextInput, PreTokenizedInput, List[TextInput], List[PreTokenizedInput]] = None,
        videos: VideoInput = None,
        timestamps = None, 
        time_offset = None,  # v7 新增: 视频裁剪的时间偏移量(秒)，用于保持GT label不变
        prefix_text = None,
        summary_text = None,
        summary_num = None,
        summary_suffix_text: str = " Is the video related to the query?\n  Answer yes or no. Assistant: ",
        enable_stage_yesno_debug: bool = False,
        **kwargs: Unpack[Qwen2_5_VLProcessorKwargs],
    ) -> BatchFeature:
        vision_start_text = '<|vision_start|>'
        vision_end_text = '<|vision_end|>'
        
        # --- [Modification 1] 准备 Summary IDs 和 占位符 ---
        # 定义一个极不可能在正文中出现的占位符
        summary_placeholder = "<|box_start|>"
        suffix_placeholder = "<|box_end|>"

        if not isinstance(summary_text, list):
            summary_text = [summary_text] * len(text)
        if summary_text is not None and summary_text[0] != 'timestamp':
            # 独立编码，add_special_tokens=False 防止加额外的 start/end token
            summary_ids = []
            suffix_ids = []
            for summary_text_item in summary_text:
                summary_ids.append(self.tokenizer.encode(summary_text_item, add_special_tokens=False))
                suffix_ids.append(self.tokenizer.encode(summary_suffix_text, add_special_tokens=False))
            # 获取占位符的 IDs，用于后续查找替换
            placeholder_ids = self.tokenizer.encode(summary_placeholder, add_special_tokens=False)
            suffix_placeholder_ids = self.tokenizer.encode(suffix_placeholder, add_special_tokens=False)
        else:
            summary_ids = []
            suffix_ids = []
            placeholder_ids = []
            suffix_placeholder_ids = []
        
        if summary_num is not None and not isinstance(summary_num, list):
            summary_num = [summary_num] * len(text)
        # ---------------------------------------------------

        if not isinstance(text, list):
            text = [text]
            
        # 处理 vision_start/end 标签的标准化
        for idx in range(len(text)):
            if f'{vision_start_text}{self.video_token}{vision_end_text}' in text[idx]:
                text[idx] = text[idx].replace(f'{vision_start_text}{self.video_token}{vision_end_text}', self.video_token)
            else:
                # 兼容性处理，如果没找到标准格式，假设已经是 video_token 或者抛错，按原逻辑保留
                pass 

        # 移除原文本中可能存在的 summary_text (防止重复)
        for idx in range(len(text)):
            if summary_text is not None and summary_text[0] != 'timestamp' and summary_text[idx] in text[idx]:
                text[idx] = text[idx].replace(summary_text[idx], "")
            if prefix_text is not None and prefix_text in text[idx]:
                text[idx] = text[idx].replace(prefix_text, "")
        


        output_kwargs = self._merge_kwargs(
            Qwen2_5_VLProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )

        # ... (Image inputs 处理逻辑保持不变) ...
        if images is not None:
            image_inputs = self.image_processor(images=images, videos=None, **output_kwargs["images_kwargs"])
            image_grid_thw = image_inputs["image_grid_thw"]
        else:
            image_inputs = {}
            image_grid_thw = None

        # ... (Video inputs 处理逻辑保持不变) ...
        if videos is not None:
            videos_inputs = self.image_processor(images=None, videos=videos, **output_kwargs["images_kwargs"]) # 这里的videos 是已经处理好的tensor， 直接就可以被返回了。
            video_grid_thw = videos_inputs["video_grid_thw"] 
            fps = output_kwargs["videos_kwargs"].pop("fps", 2.0)
            # ... (fps calculation logic omitted for brevity, same as original) ...
            if fps is None:
                second_per_grid_ts = None
            else:
                # Copied from original logic
                if isinstance(fps, (int, float)):
                    second_per_grid_ts = [self.image_processor.temporal_patch_size / fps] * len(video_grid_thw)
                elif hasattr(fps, "__len__") and len(fps) == len(video_grid_thw):
                    second_per_grid_ts = [self.image_processor.temporal_patch_size / tmp for tmp in fps]
                else:
                    raise ValueError(f"Fps error")
            videos_inputs.update({"second_per_grid_ts": second_per_grid_ts})
        else:
            videos_inputs = {}
            video_grid_thw = None

        # ... (Image placeholder 处理逻辑保持不变) ...
        if image_grid_thw is not None:
            merge_length = self.image_processor.merge_size**2
            index = 0
            for i in range(len(text)):
                while self.image_token in text[i]:
                    text[i] = text[i].replace(
                        self.image_token,
                        "<|placeholder|>" * (image_grid_thw[index].prod() // merge_length),
                        1,
                    )
                    index += 1
                text[i] = text[i].replace("<|placeholder|>", self.image_token)

        # === Video Timestamp & Summary Logic ===
        default_mode = (timestamps is None)
        if not default_mode:
            assert len(timestamps) == len(video_grid_thw)

        # v7: 处理 time_offset 参数，归一化为 per-sample list of float
        if time_offset is None:
            _time_offsets = [0.0] * len(text)
        elif isinstance(time_offset, (list, tuple)):
            _time_offsets = [float(x) for x in time_offset]
        else:
            _time_offsets = [float(time_offset)] * len(text)
    
        if video_grid_thw is not None:
            merge_length = self.image_processor.merge_size**2
            index = 0
            for i in range(len(text)):
                while self.video_token in text[i]:
                    t = int(videos_inputs["video_grid_thw"][index][0])
                    # 计算 timestamps
                    if default_mode:
                        # v7 修改: 时间戳从 _time_offsets[i] 开始，而非从 0 开始
                        stamps = [_time_offsets[i] + float(second_per_grid_ts[index]) * cur_t for cur_t in range(1, t+1)]
                    else:
                        stamps = timestamps[index]
                    if hasattr(stamps, "tolist"): stamps = stamps.tolist()

                    timestamps_length = len(stamps)
                    segment = max(1,timestamps_length//t)
                    new_timestamps = []
                    for j in range(t):
                        stamp_idx = min(j * segment, timestamps_length - 1) 
                        if summary_text[i] != 'timestamp':
                            new_timestamps.append("<" + str(round(float(stamps[stamp_idx]), 1)) + "s>")
                        else:
                            if j < t-1:
                                new_timestamps.append(vision_end_text + "<" + str(round(float(stamps[stamp_idx]), 1)) + "s>" + vision_start_text)
                            else:
                                new_timestamps.append(vision_end_text + "<" + str(round(float(stamps[stamp_idx]), 1)) + "s>")

    
                    num_tokens = video_grid_thw[index].prod() // merge_length  
                    n_segments = len(new_timestamps) 
                    interval = num_tokens // n_segments  
                    
                    # --- Summary Insert Logic ---
                    insert_ids = []
                    if summary_text is not None and summary_num is not None and summary_text[i] != 'timestamp':
                        cur_summary_num = min(summary_num[i], n_segments)
                        if cur_summary_num > 0:
                            summary_interval = n_segments // cur_summary_num
                            for j in range(cur_summary_num):
                                insert_ids.append(max(0, n_segments - 1 - j * summary_interval))
                            insert_ids = insert_ids[::-1]
                    
                    # --- String Construction ---
                    video_with_stamps = ""
                    for block_id in range(len(insert_ids) + 1): # 注意循环次数变化
                        # block_id 0 -> start to 1st insert
                        # block_id k -> k-th insert to next insert or end
                        
                        # 确定当前段的帧范围
                        if len(insert_ids) == 0:
                             # 没有 summary，直接跑完全程
                             frame_start = 0
                             frame_end = n_segments # fixed bug: use n_segments instead of loop var
                        else:
                            if block_id == 0:
                                frame_start = 0
                                frame_end = insert_ids[0] + 1
                            elif block_id == len(insert_ids):
                                # 最后一个 insert 之后剩余的部分
                                frame_start = insert_ids[-1] + 1
                                frame_end = n_segments 
                            else:
                                frame_start = insert_ids[block_id-1] + 1
                                frame_end = insert_ids[block_id] + 1
                        
                        # 只有当范围有效时才添加 vision 内容
                        if frame_start < frame_end:
                            video_with_stamps += vision_start_text
                            for j in range(frame_start, frame_end):
                                video_with_stamps += "<|placeholder|>" * interval
                                video_with_stamps += new_timestamps[j]
                            if summary_text[i] != 'timestamp':
                                video_with_stamps += vision_end_text
                        
                        # 在节点后插入 Summary Placeholder (除了最后一段)
                        if len(insert_ids) > 0 and block_id < len(insert_ids):
                            if prefix_text is not None:
                                video_with_stamps += prefix_text
                            # --- [Modification 2] 插入 summary + suffix 占位符 ---
                            video_with_stamps += summary_placeholder
                            video_with_stamps += suffix_placeholder
                            # -------------------------------------------
                    
                    text[i] = text[i].replace(self.video_token, video_with_stamps, 1)
                    index += 1
                text[i] = text[i].replace("<|placeholder|>", self.video_token)

        # --- [Modification 3] 特殊分词处理 ---
        # 1. 保存原有的 padding 和 tensor 配置
        original_padding = output_kwargs["text_kwargs"].get("padding", False)
        original_return_tensors = output_kwargs["text_kwargs"].get("return_tensors", None)
        
        # 2. 强制输出 Python List (padding=False, return_tensors=None) 以便修改
        output_kwargs["text_kwargs"]["padding"] = False
        output_kwargs["text_kwargs"]["return_tensors"] = None
        

        text_inputs = self.tokenizer(text, **output_kwargs["text_kwargs"])

        
        # 3. 执行 ID 替换 (Replace Placeholder IDs with Summary IDs)
        input_ids_list = text_inputs["input_ids"]
        attention_mask_list = text_inputs["attention_mask"]
        
        new_input_ids_list = []
        new_attention_mask_list = []
        

        # 定义辅助函数来替换 list 中的子序列
        def replace_sequence(main_list, pattern, replacement):
            if not pattern: return main_list
            i = 0
            new_list = []
            n = len(pattern)
            while i < len(main_list):
                if main_list[i:i+n] == pattern:
                    new_list.extend(replacement)
                    i += n
                else:
                    new_list.append(main_list[i])
                    i += 1
            return new_list


        # # print check
        # print_text = text[0].replace('<|video_pad|>','')

        # print(f"[debug] text: {print_text}")
        # print(f'[debug] timeoffset: {time_offset}, summary_ids: {summary_ids}')


        if summary_text is not None and len(placeholder_ids) > 0 and summary_text[0] != 'timestamp':
            for sample_idx, (ids, mask, summary_id, suffix_id) in enumerate(zip(input_ids_list, attention_mask_list, summary_ids, suffix_ids)):
                # 先替换 summary placeholder，再替换 suffix placeholder
                new_ids = replace_sequence(ids, placeholder_ids, summary_id)
                new_ids = replace_sequence(new_ids, suffix_placeholder_ids, suffix_id)
                new_input_ids_list.append(new_ids)
                
                # 更新 attention_mask (全 1 掩码，长度随之变化)
                # 假设原始 mask 都是 1 (因为 padding=False)，新 mask 长度应等于新 ids 长度
                new_attention_mask_list.append([1] * len(new_ids))
                if enable_stage_yesno_debug and sample_idx == 0:
                    print(f"[YESNO-PROCESSOR] summary_ids={summary_id}")
                    print(f"[YESNO-PROCESSOR] suffix_ids={suffix_id}")
        else:
            new_input_ids_list = input_ids_list
            new_attention_mask_list = attention_mask_list

        # 4. 手动 Pad 并转回 Tensor (如果有要求)
        # 使用 tokenizer.pad 方法来处理 batch padding，并显式继承调用方指定的 padding_side。
        # 否则外层要求 left padding、这里却按 tokenizer 默认的 right padding 去 pad，
        # trainer 里基于 left-pad 的 `valid_len / pad_left` 切分就会错位。
        requested_padding_side = output_kwargs["text_kwargs"].get("padding_side", self.tokenizer.padding_side)
        old_padding_side = self.tokenizer.padding_side
        try:
            self.tokenizer.padding_side = requested_padding_side
            padded_outputs = self.tokenizer.pad(
                {"input_ids": new_input_ids_list, "attention_mask": new_attention_mask_list},
                padding=original_padding,
                return_tensors=original_return_tensors
            )
        finally:
            self.tokenizer.padding_side = old_padding_side
        
        text_inputs = padded_outputs
        if enable_stage_yesno_debug and summary_text is not None and summary_text[0] != 'timestamp' and len(text_inputs["input_ids"]) > 0:
            debug_text = self.tokenizer.decode(text_inputs["input_ids"][0], skip_special_tokens=False).replace(self.video_token, "<|video_pad|>")
            debug_text = debug_text.replace(' <|video_pad|>', '')
            print(f"[YESNO-PROCESSOR] decoded_prompt={debug_text}")

        # # -------------------------------------------
        # print(f'[HNX debug] raw text: {text[0].replace(self.video_token, "")}')
        # print(f'[HNX debug] final text: {self.tokenizer.decode(text_inputs["input_ids"][0]).replace(self.video_token, "")}')
        # print(f'[HNX debug] input_ids: {text_inputs["input_ids"][0][-150:]}')
        # # print the token num of the summary_text
        # if summary_text is not None:
        #     summary_text_token_ids = self.tokenizer.encode(summary_text[0])
        # print(f'[HNX debug] summary_text: {summary_text[0]}')
        # if summary_text is not None:
        #     print(f'[HNX debug] summary_text token ids: {summary_text_token_ids}')
        #     print(f'[HNX debug] summary_text token num: {len(summary_text_token_ids)}')
        #     sum_starts = _find_subseq_starts_1d(text_inputs["input_ids"][0], summary_text_token_ids)
        #     print(f'[HNX debug] summary_text starts: {sum_starts}')
        # else:
        #     sum_starts, sum_ends = _find_subseq_starts_end_1d_timestamp(text_inputs["input_ids"][0])
        #     print(f'[HNX debug] summary_text starts: {sum_starts}')
        #     print(f'[HNX debug] summary_text ends: {sum_ends}')
        # import pdb; pdb.set_trace()
        
        return BatchFeature(data={**text_inputs, **image_inputs, **videos_inputs})


def date_get_rope_index(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    second_per_grid_ts: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    spatial_merge_size = self.config.vision_config.spatial_merge_size
    image_token_id = self.config.image_token_id
    video_token_id = self.config.video_token_id
    vision_start_token_id = self.config.vision_start_token_id
    mrope_position_deltas = []
    if input_ids is not None and (image_grid_thw is not None or video_grid_thw is not None):
        total_input_ids = input_ids
        if attention_mask is None:
            attention_mask = torch.ones_like(total_input_ids)
        position_ids = torch.ones(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        image_index, video_index = 0, 0
        attention_mask = attention_mask.to(total_input_ids.device)
        for i, input_ids in enumerate(total_input_ids):
            input_ids = input_ids[attention_mask[i] == 1]
            image_nums, video_nums = 0, 0
            vision_start_indices = torch.argwhere(input_ids == vision_start_token_id).squeeze(1)
            vision_tokens = input_ids[vision_start_indices + 1]
            image_nums = (vision_tokens == image_token_id).sum()
            video_nums = (vision_tokens == video_token_id).sum()
            input_tokens = input_ids.tolist()
            llm_pos_ids_list: list = []
            st = 0
            remain_images, remain_videos = image_nums, video_nums
            for _ in range(image_nums + video_nums):
                if image_token_id in input_tokens and remain_images > 0:
                    ed_image = input_tokens.index(image_token_id, st)
                else:
                    ed_image = len(input_tokens) + 1
                if video_token_id in input_tokens and remain_videos > 0:
                    ed_video = input_tokens.index(video_token_id, st)
                else:
                    ed_video = len(input_tokens) + 1
                
                if ed_image < ed_video:
                    t, h, w = (
                        image_grid_thw[image_index][0],
                        image_grid_thw[image_index][1],
                        image_grid_thw[image_index][2],
                    )
                    second_per_grid_t = 0
                    image_index += 1
                    remain_images -= 1
                    ed = ed_image

                else:
                    t, h, w = (
                        video_grid_thw[video_index][0],
                        video_grid_thw[video_index][1],
                        video_grid_thw[video_index][2],
                    )
                    if second_per_grid_ts is not None:
                        second_per_grid_t = second_per_grid_ts[video_index]
                    else:
                        second_per_grid_t = 1.0
                    video_index += 1
                    remain_videos -= 1
                    ed = ed_video
                llm_grid_t, llm_grid_h, llm_grid_w = (
                    t.item(),
                    h.item() // spatial_merge_size,
                    w.item() // spatial_merge_size,
                )
                text_len = ed - st

                st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

                # 修改：顺序编码1，2，3，4，5...
                range_tensor = torch.arange(llm_grid_t).view(-1, 1)
                expanded_range = range_tensor.expand(-1, llm_grid_h * llm_grid_w)
                t_index = expanded_range.long().flatten()


                h_index = torch.arange(llm_grid_h).view(1, -1, 1).expand(llm_grid_t, -1, llm_grid_w).flatten()
                w_index = torch.arange(llm_grid_w).view(1, 1, -1).expand(llm_grid_t, llm_grid_h, -1).flatten()

                # 修改：实现vision token与时间戳token的交替位置编码
                v_pos = torch.stack([t_index, h_index, w_index]) + text_len + st_idx
                tokens_per_timestamp = llm_grid_h * llm_grid_w 
                my_st = st
                my_end = ed
                timestamp_len = 0
                for j in range(llm_grid_t):
                    v_pos[0, j*tokens_per_timestamp:(j+1)*tokens_per_timestamp] = llm_pos_ids_list[-1][0,-1] + 1 if len(llm_pos_ids_list) > 0 else 0
                    llm_pos_ids_list.append(v_pos[:, j*tokens_per_timestamp:(j+1)*tokens_per_timestamp])
                    my_st = my_end + tokens_per_timestamp
                    if j == llm_grid_t - 1:
                        break
                    my_end = input_tokens.index(video_token_id, my_st) 
                    timestamp_len = my_end - my_st
                    if timestamp_len == 0:
                        continue
                    st_idx = llm_pos_ids_list[-1][0,-1] + 1 if len(llm_pos_ids_list) > 0 else 0
                    llm_pos_ids_list.append(torch.arange(timestamp_len).view(1, -1).expand(3, -1) + st_idx)


                st = my_st

            if st < len(input_tokens):
                st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                text_len = len(input_tokens) - st
                llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            position_ids[..., i, attention_mask[i] == 1] = llm_positions.to(position_ids.device)
            mrope_position_deltas.append(llm_positions.max() + 1 - len(total_input_ids[i]))
        mrope_position_deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)
        return position_ids, mrope_position_deltas
    else:
        if attention_mask is not None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).to(attention_mask.device)
            max_position_ids = position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[0]
            mrope_position_deltas = max_position_ids + 1 - attention_mask.shape[-1]
        else:
            position_ids = (
                torch.arange(input_ids.shape[1], device=input_ids.device)
                .view(1, 1, -1)
                .expand(3, input_ids.shape[0], -1)
            )
            mrope_position_deltas = torch.zeros(
                [input_ids.shape[0], 1],
                device=input_ids.device,
                dtype=input_ids.dtype,
            )
        return position_ids, mrope_position_deltas



def replace_timelabel():
    transformers.models.qwen2_5_vl.processing_qwen2_5_vl.Qwen2_5_VLProcessor.__call__ = date_processing_qwen2_5_vl__call__
    transformers.models.qwen2_5_vl.modeling_qwen2_5_vl.Qwen2_5_VLForConditionalGeneration.get_rope_index = date_get_rope_index
