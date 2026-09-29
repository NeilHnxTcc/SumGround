import transformers
import torch
from typing import Optional, Union
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import StoppingCriteriaList
from transformers.generation.utils import GenerateNonBeamOutput, GenerateEncoderDecoderOutput, GenerateDecoderOnlyOutput, ALL_CACHE_NAMES
from transformers.generation.configuration_utils import GenerationConfig
from transformers.generation.streamers import BaseStreamer
import os
import torch.nn as nn
from transformers.cache_utils import Cache
from transformers.modeling_utils import ModelOutput
from typing import Dict, Any


#---------------------------------hnx-start---------------------------------
def drop_positions_from_cache(past_key_values, keep_mask_2d: torch.Tensor, input_ids: torch.Tensor):
    bs, seq_len = keep_mask_2d.shape
    k0 = past_key_values.key_cache[0]
    assert bs == k0.shape[0]
    assert seq_len == k0.shape[2]

    # ✅ 要求每个样本保留的位置一致（否则无法保持规则张量形状）
    if not torch.all(keep_mask_2d.eq(keep_mask_2d[0:1])):
        raise ValueError("keep_mask 每个 batch 不一致，无法直接得到规则的 [bs, heads, new_len, dim] cache")

    keep_1d = keep_mask_2d[0].to(torch.bool)  # [seq_len]

    for l in range(len(past_key_values.key_cache)):
        k = past_key_values.key_cache[l]    # [bs, kv_heads, seq_len, head_dim]
        v = past_key_values.value_cache[l]
        past_key_values.key_cache[l] = k[:, :, keep_1d, :].contiguous()
        past_key_values.value_cache[l] = v[:, :, keep_1d, :].contiguous()
    
    ## attention mask
    attention_mask = torch.ones((bs, seq_len), dtype=torch.long, device=device)
    new_attention_mask = attention_mask[:, keep_1d]
    input_ids = input_ids[:, keep_1d]
    return past_key_values, new_attention_mask, input_ids



def create_video_token_mask_by_range(input_ids, video_token_start_id, video_token_end_id):
    """
    根据 video token 的 start 和 end id 生成掩码，将 start 和 end 之间的所有 token 标记为需要掩码。
    
    Args:
        input_ids: torch.Tensor, shape (batch_size, seq_len)
        video_token_start_id: int, video token 开始的 id
        video_token_end_id: int, video token 结束的 id
    
    Returns:
        video_token_mask: torch.Tensor (bool), shape (batch_size, seq_len)
                         True 表示不是 video token（保留），False 表示是 video token（掩码）
    """
    
    # 初始化掩码为 True（表示不是 video token）
    video_token_mask = torch.ones_like(input_ids, dtype=torch.bool)
    
    # 获取 start 和 end token 的位置
    video_start_positions = (input_ids == video_token_start_id)
    video_end_positions = (input_ids == video_token_end_id)
    
    # 对于批次中的每个样本
    for batch_idx in range(input_ids.shape[0]):
        start_indices = torch.where(video_start_positions[batch_idx])[0]
        end_indices = torch.where(video_end_positions[batch_idx])[0]
        
        # 确保 start 和 end 数量匹配
        min_pairs = min(len(start_indices), len(end_indices))
        
        # 对于每对 start-end，将它们之间的所有位置（包括 start 和 end）标记为 False
        for i in range(min_pairs):
            start_pos = start_indices[i].item()
            end_pos = end_indices[i].item()
            
            # 确保 end 在 start 之后
            if end_pos > start_pos:
                # 将 start 到 end 之间的所有位置设为 False（表示是 video token）
                video_token_mask[batch_idx, start_pos:end_pos+1] = False
    
    return video_token_mask



def drop_positions_from_cache_variable(past_key_values, keep_mask_2d: torch.Tensor, input_ids: torch.Tensor, pad_token_id):
    bs, seq_len = keep_mask_2d.shape
    device = keep_mask_2d.device
    
    # 1. 计算每个样本保留的长度
    kept_lengths = keep_mask_2d.sum(dim=1)  # [bs]
    max_new_len = kept_lengths.max().item()
    
    if max_new_len == 0:
        raise ValueError("所有 token 都被 drop 了，Cache 为空！")

    # 2. 遍历每一层进行处理
    for l in range(len(past_key_values.key_cache)):
        # 原始 cache: [bs, kv_heads, seq_len, head_dim]
        old_k = past_key_values.key_cache[l]
        old_v = past_key_values.value_cache[l]
        
        bs_dim, num_heads, old_seq_len, head_dim = old_k.shape
        
        # 创建新的容器，初始化为 0 (Padding)
        # [bs, kv_heads, max_new_len, head_dim]
        new_k = torch.zeros((bs_dim, num_heads, max_new_len, head_dim), dtype=old_k.dtype, device=device)
        new_v = torch.zeros((bs_dim, num_heads, max_new_len, head_dim), dtype=old_v.dtype, device=device)
        
        # 3. 逐个样本进行“压缩与填充”
        # 虽然这里用了 Python 循环，但通常 BS 较小 (e.g. < 64)，开销可以接受
        for b in range(bs_dim):
            # 获取当前样本要保留的 indices
            # keep_mask_2d[b]: [seq_len] -> indices: [kept_len]
            current_indices = torch.nonzero(keep_mask_2d[b]).squeeze(-1)
            current_len = current_indices.numel()
            
            if current_len > 0:
                # 提取并左对齐填入
                # old_k[b, :, current_indices, :] -> shape [heads, current_len, dim]
                # new_k[b, :, :current_len, :]    -> shape [heads, current_len, dim]
                new_k[b, :, :current_len, :] = old_k[b, :, current_indices, :]
                new_v[b, :, :current_len, :] = old_v[b, :, current_indices, :]
        
        # 更新 Cache
        past_key_values.key_cache[l] = new_k
        past_key_values.value_cache[l] = new_v

    # 4. 生成对应的新 Attention Mask
    # 因为我们做了 Padding，必须告诉模型右边的 0 是无效的
    # new_mask: [bs, max_new_len]
    # 0 ~ current_len-1 为 1 (Valid)
    # current_len ~ max_new_len-1 为 0 (Padding)
    new_attention_mask = torch.zeros((bs, max_new_len), dtype=torch.long, device=device)
    for b in range(bs):
        new_attention_mask[b, :kept_lengths[b]] = 1

    ## generte the new input ids
    new_input_ids = torch.full((bs, max_new_len), pad_token_id, dtype=torch.long, device=device)

    for b in range(bs):
        current_keep_mask = keep_mask_2d[b]
        current_input_ids = input_ids[b]
        result_input_ids = current_input_ids[current_keep_mask]
        new_input_ids[b, :result_input_ids.shape[0]] = result_input_ids

    return past_key_values, new_attention_mask, new_input_ids
        
#---------------------------------hnx-end---------------------------------


def _sample(
    self,
    input_ids: torch.LongTensor,
    logits_processor: LogitsProcessorList,
    stopping_criteria: StoppingCriteriaList,
    generation_config: GenerationConfig,
    synced_gpus: bool,
    streamer: Optional["BaseStreamer"],
    **model_kwargs,
) -> Union[GenerateNonBeamOutput, torch.LongTensor]:
    r"""
    Generates sequences of token ids for models with a language modeling head using **multinomial sampling** and
    can be used for text-decoder, text-to-text, speech-to-text, and vision-to-text models.

    Parameters:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            The sequence used as a prompt for the generation.
        logits_processor (`LogitsProcessorList`):
            An instance of [`LogitsProcessorList`]. List of instances of class derived from [`LogitsProcessor`]
            used to modify the prediction scores of the language modeling head applied at each generation step.
        stopping_criteria (`StoppingCriteriaList`):
            An instance of [`StoppingCriteriaList`]. List of instances of class derived from [`StoppingCriteria`]
            used to tell if the generation loop should stop.
        generation_config ([`~generation.GenerationConfig`]):
            The generation configuration to be used as parametrization of the decoding method.
        synced_gpus (`bool`):
            Whether to continue running the while loop until max_length (needed to avoid deadlocking with
            `FullyShardedDataParallel` and DeepSpeed ZeRO Stage 3).
        streamer (`BaseStreamer`, *optional*):
            Streamer object that will be used to stream the generated sequences. Generated tokens are passed
            through `streamer.put(token_ids)` and the streamer is responsible for any further processing.
        model_kwargs:
            Additional model specific kwargs will be forwarded to the `forward` function of the model. If model is
            an encoder-decoder model the kwargs should include `encoder_outputs`.

    Return:
        [`~generation.GenerateDecoderOnlyOutput`], [`~generation.GenerateEncoderDecoderOutput`] or `torch.LongTensor`:
        A `torch.LongTensor` containing the generated tokens (default behaviour) or a
        [`~generation.GenerateDecoderOnlyOutput`] if `model.config.is_encoder_decoder=False` and
        `return_dict_in_generate=True` or a [`~generation.GenerateEncoderDecoderOutput`] if
        `model.config.is_encoder_decoder=True`.
    """
    # init values
    pad_token_id = generation_config._pad_token_tensor
    output_attentions = generation_config.output_attentions
    output_hidden_states = generation_config.output_hidden_states
    output_scores = generation_config.output_scores
    output_logits = generation_config.output_logits
    return_dict_in_generate = generation_config.return_dict_in_generate
    has_eos_stopping_criteria = any(hasattr(criteria, "eos_token_id") for criteria in stopping_criteria)
    do_sample = generation_config.do_sample

    # init attention / hidden states / scores tuples
    scores = () if (return_dict_in_generate and output_scores) else None
    raw_logits = () if (return_dict_in_generate and output_logits) else None
    decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
    cross_attentions = () if (return_dict_in_generate and output_attentions) else None
    decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

    # if model is an encoder-decoder, retrieve encoder attention weights and hidden states
    if return_dict_in_generate and self.config.is_encoder_decoder:
        encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
        encoder_hidden_states = (
            model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
        )
    ## get video padding idx
    # keep track of which sequences are already finished
    batch_size, cur_len = input_ids.shape
    this_peer_finished = False
    unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)
    model_kwargs = self._get_initial_cache_position(input_ids, model_kwargs)

    model_forward = self.__call__
    if isinstance(model_kwargs.get("past_key_values"), Cache):
        is_compileable = model_kwargs["past_key_values"].is_compileable and self._supports_static_cache
        if getattr(self, "hf_quantizer", None) is not None:
            is_compileable &= self.hf_quantizer.is_compileable
        is_compileable = is_compileable and not generation_config.disable_compile
        if is_compileable and (
            self.device.type == "cuda" or generation_config.compile_config._compile_all_devices
        ):
            os.environ["TOKENIZERS_PARALLELISM"] = "0"
            model_forward = self.get_compiled_call(generation_config.compile_config)



    is_prefill = True
    while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
        # prepare model inputs
        model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)

        # prepare variable output controls (note: some models won't accept all output controls)
        model_inputs.update({"output_attentions": output_attentions} if output_attentions else {})
        model_inputs.update({"output_hidden_states": output_hidden_states} if output_hidden_states else {})

        if is_prefill:
            outputs = self(**model_inputs, return_dict=True)
            is_prefill = False
            #---------------------------------hnx-start---------------------------------
            # # remove the video k and q cache from the past_key_values
            # print(f'before past key values shape: {model_kwargs["past_key_values"].key_cache[0].shape}')
            # print(f'before attention mask shape: {model_kwargs["attention_mask"].shape}')
            # print(f'before input ids shape: {input_ids.shape}')

            video_token_mask = create_video_token_mask_by_range(input_ids, self.config.vision_start_token_id, self.config.vision_end_token_id)

            # model_kwargs["past_key_values"] , model_kwargs["attention_mask"], input_ids = drop_positions_from_cache(model_kwargs["past_key_values"], video_token_mask, model_kwargs["attention_mask"], input_ids)
            model_kwargs["past_key_values"] , model_kwargs["attention_mask"], input_ids = drop_positions_from_cache_variable(model_kwargs["past_key_values"], video_token_mask, input_ids, pad_token_id)

            # print(f'after past key values shape: {model_kwargs["past_key_values"].key_cache[0].shape}')
            # print(f'after attention mask shape: {model_kwargs["attention_mask"].shape}')
            # print(f'after input ids shape: {input_ids.shape}')
            #---------------------------------hnx-end---------------------------------
        else:
            outputs = model_forward(**model_inputs, return_dict=True)

        # synced_gpus: don't waste resources running the code we don't need; kwargs must be updated before skipping
        model_kwargs = self._update_model_kwargs_for_generation(
            outputs,
            model_kwargs,
            is_encoder_decoder=self.config.is_encoder_decoder,
        )
        if synced_gpus and this_peer_finished:
            continue

        # Clone is needed to avoid keeping a hanging ref to outputs.logits which may be very large for first iteration
        # (the clone itself is always small)
        next_token_logits = outputs.logits[:, -1, :].clone().float()
        next_token_logits = next_token_logits.to(input_ids.device)

        # pre-process distribution
        next_token_scores = logits_processor(input_ids, next_token_logits)

        # Store scores, attentions and hidden_states when required
        if return_dict_in_generate:
            if output_scores:
                scores += (next_token_scores,)
            if output_logits:
                raw_logits += (next_token_logits,)
            if output_attentions:
                decoder_attentions += (
                    (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                )
                if self.config.is_encoder_decoder:
                    cross_attentions += (outputs.cross_attentions,)

            if output_hidden_states:
                decoder_hidden_states += (
                    (outputs.decoder_hidden_states,)
                    if self.config.is_encoder_decoder
                    else (outputs.hidden_states,)
                )

        # token selection
        if do_sample:
            probs = nn.functional.softmax(next_token_scores, dim=-1)
            # TODO (joao): this OP throws "skipping cudagraphs due to ['incompatible ops']", find solution
            next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            next_tokens = torch.argmax(next_token_scores, dim=-1)

        # finished sentences should have their next token be a padding token
        if has_eos_stopping_criteria:
            next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

        # update generated ids, model inputs, and length for next step
        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        if streamer is not None:
            streamer.put(next_tokens.cpu())

        unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
        this_peer_finished = unfinished_sequences.max() == 0
        cur_len += 1

        # This is needed to properly delete outputs.logits which may be very large for first iteration
        # Otherwise a reference to outputs is kept which keeps the logits alive in the next iteration
        del outputs

    if streamer is not None:
        streamer.end()

    if return_dict_in_generate:
        if self.config.is_encoder_decoder:
            return GenerateEncoderDecoderOutput(
                sequences=input_ids,
                scores=scores,
                logits=raw_logits,
                encoder_attentions=encoder_attentions,
                encoder_hidden_states=encoder_hidden_states,
                decoder_attentions=decoder_attentions,
                cross_attentions=cross_attentions,
                decoder_hidden_states=decoder_hidden_states,
                past_key_values=model_kwargs.get("past_key_values"),
            )
        else:
            return GenerateDecoderOnlyOutput(
                sequences=input_ids,
                scores=scores,
                logits=raw_logits,
                attentions=decoder_attentions,
                hidden_states=decoder_hidden_states,
                past_key_values=model_kwargs.get("past_key_values"),
            )
    else:
        return input_ids





def replace_sample():
     transformers.generation.utils.GenerationMixin._sample = _sample