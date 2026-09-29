from typing import List, Optional, Union, Dict, Tuple
import torch

from vllm.worker.model_runner import ModelInputForGPUWithSamplingMetadata
from vllm.model_executor.layers.sampler import SamplerOutput
from vllm.sequence import IntermediateTensors
from vllm.forward_context import set_forward_context
from vllm.distributed import get_kv_transfer_group, get_pp_group
from vllm.multimodal import MultiModalKwargs


# ------------------------- helpers (Paged KV) -------------------------

def _get_block_size_from_runner(runner) -> int:
    # vLLM 版本差异很大，这里做几个常见 fallback
    for attr_path in [
        ("vllm_config", "cache_config", "block_size"),
        ("cache_config", "block_size"),
        ("kv_cache_config", "block_size"),
    ]:
        obj = runner
        ok = True
        for a in attr_path:
            if not hasattr(obj, a):
                ok = False
                break
            obj = getattr(obj, a)
        if ok and isinstance(obj, int):
            return obj
    raise RuntimeError("Cannot find block_size from ModelRunner. Please adapt _get_block_size_from_runner().")


def _flatten_kv_layer(kv_layer: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """
    Return a view to index slots by a single dimension.

    Non-MLA common layout in vLLM:
      kv_layer: [2, num_pages, page_size, ...]   (0=K, 1=V)
    Flattened:
      flat: [2, num_slots, ...] where num_slots = num_pages*page_size

    Returns (flat, is_kv_pair)
    """
    if kv_layer.dim() >= 4 and kv_layer.shape[0] == 2:
        # [2, num_pages, page_size, ...]
        flat = kv_layer.reshape(2, kv_layer.shape[1] * kv_layer.shape[2], *kv_layer.shape[3:])
        return flat, True

    # Some MLA backends may not have leading "2"
    if kv_layer.dim() >= 3:
        flat = kv_layer.reshape(kv_layer.shape[0] * kv_layer.shape[1], *kv_layer.shape[2:])
        return flat, False

    raise ValueError(f"Unexpected kv_layer shape: {tuple(kv_layer.shape)}")


def _compact_kv_for_one_sequence_inplace(
    kv_caches: List[torch.Tensor],
    src_slots: torch.Tensor,  # [new_len]
    dst_slots: torch.Tensor,  # [new_len]
):
    # 关键：src/dst 可能重叠，必须 clone 再写回，避免覆盖导致错误
    for layer in kv_caches:
        flat, is_kv_pair = _flatten_kv_layer(layer)
        if is_kv_pair:
            tmp = flat[:, src_slots].clone()
            flat[:, dst_slots] = tmp
        else:
            tmp = flat[src_slots].clone()
            flat[dst_slots] = tmp


def _shift_positions_inplace(positions: torch.Tensor, delta_vec: torch.Tensor):
    """
    positions 可能是：
      - [num_tokens] (普通 rope)
      - [num_tokens, 3] 或 [3, num_tokens] (mRoPE)
    delta_vec: [num_tokens]，每个 decode token 对应一个 request 的 delta
    """
    if positions.dim() == 1:
        positions -= delta_vec.to(positions.device, dtype=positions.dtype)
        return

    if positions.dim() == 2:
        # [num_tokens, 3]
        if positions.shape[0] == delta_vec.shape[0]:
            positions -= delta_vec[:, None].to(positions.device, dtype=positions.dtype)
            return
        # [3, num_tokens]
        if positions.shape[1] == delta_vec.shape[0]:
            positions -= delta_vec[None, :].to(positions.device, dtype=positions.dtype)
            return

    raise ValueError(f"Unsupported positions shape: {tuple(positions.shape)}")


def _get_block_tables_tensor(attn_meta, decode_meta):
    # 不同 backend/版本字段名不一样，尽量兼容
    for obj in [decode_meta, attn_meta]:
        if obj is None:
            continue
        for name in ["block_tables_tensor", "block_tables"]:
            if hasattr(obj, name):
                t = getattr(obj, name)
                if torch.is_tensor(t):
                    return t
    return None


def _maybe_subtract_tensor_field(obj, field_name: str, delta_reqs: torch.Tensor):
    if obj is None or (not hasattr(obj, field_name)):
        return
    t = getattr(obj, field_name)
    if not torch.is_tensor(t):
        return
    # 只处理 1D 且长度匹配的情况
    if t.dim() == 1 and t.shape[0] == delta_reqs.shape[0]:
        setattr(obj, field_name, t - delta_reqs.to(t.device, dtype=t.dtype))


# ------------------------- patched execute_model -------------------------

@torch.inference_mode()
def execute_model(
    self,
    model_input: ModelInputForGPUWithSamplingMetadata,
    kv_caches: List[torch.Tensor],
    intermediate_tensors: Optional[IntermediateTensors] = None,
    num_steps: int = 1,
    **kwargs,
) -> Optional[Union[List[SamplerOutput], IntermediateTensors]]:
    if num_steps > 1:
        raise ValueError("num_steps > 1 is not supported in ModelRunner")

    # persistent dict: request_id -> dropped_count
    if not hasattr(self, "_hnx_drop_video_delta"):
        self._hnx_drop_video_delta: Dict[str, int] = {}

    # ---- apply decode overrides BEFORE begin_forward ----
    assert model_input.attn_metadata is not None
    prefill_meta = model_input.attn_metadata.prefill_metadata
    decode_meta = model_input.attn_metadata.decode_metadata

    # 如果这是 decode-only step：把 positions/seq_lens/slot_mapping 全部按 delta 修正
    if prefill_meta is None and decode_meta is not None and self._hnx_drop_video_delta:
        # vLLM 里 decode token 通常是“一 request 一个 token”
        # 用 request_ids_to_seq_ids 的 seq_id 排序来对齐 metadata 的 request 顺序（这是 vLLM 常见行为）
        if model_input.request_ids_to_seq_ids is None:
            raise RuntimeError("request_ids_to_seq_ids is None; cannot align deltas to decode batch.")
        pairs = sorted(model_input.request_ids_to_seq_ids.items(), key=lambda x: x[1])
        # decode batch size:
        n_decode = int(getattr(model_input.attn_metadata, "num_decode_tokens", 0))
        if n_decode <= 0:
            n_decode = model_input.input_tokens.shape[0] if model_input.input_tokens is not None else 0

        pairs = pairs[:n_decode]
        req_ids = [rid for rid, _ in pairs]
        delta_vec = torch.tensor(
            [self._hnx_drop_video_delta.get(rid, 0) for rid in req_ids],
            device=model_input.input_positions.device,
            dtype=torch.long,
        )

        # 1) shift positions
        _shift_positions_inplace(model_input.input_positions, delta_vec)

        # 2) shift seq_lens/context_lens tensors (best-effort)
        # 注意：不同 attention backend 字段名不同；做尽可能多的兼容减法
        for obj in [decode_meta, model_input.attn_metadata]:
            _maybe_subtract_tensor_field(obj, "seq_lens_tensor", delta_vec)
            _maybe_subtract_tensor_field(obj, "context_lens_tensor", delta_vec)
            _maybe_subtract_tensor_field(obj, "curr_seq_lens_tensor", delta_vec)

        # 3) recompute decode slot_mapping so the new token is written at (pos - delta)
        block_size = _get_block_size_from_runner(self)
        blk_tables = _get_block_tables_tensor(model_input.attn_metadata, decode_meta)
        if blk_tables is None:
            raise RuntimeError("Cannot find block_tables tensor; cannot recompute decode slot_mapping.")

        # decode slot_mapping is usually at the tail of attn_metadata.slot_mapping (or the whole tensor in decode-only)
        slot_mapping = model_input.attn_metadata.slot_mapping
        if slot_mapping.dim() != 1 or slot_mapping.shape[0] != n_decode:
            # 如果你的版本把 prefill+decode 拼一起，需要自己算 offset；这里强制你先关掉 chunked prefill
            raise RuntimeError(
                f"Unexpected slot_mapping shape {tuple(slot_mapping.shape)} for decode-only step. "
                "Disable chunked prefill / mixed batches, or extend this logic with decode_offset."
            )

        # positions 可能是 mrope 2D，这里取“每个 token 的 text-position”
        pos_for_slot = model_input.input_positions
        if pos_for_slot.dim() == 2:
            # [num_tokens,3] -> take first dim (text pos)；[3,num_tokens] -> take first row
            pos_for_slot = pos_for_slot[:, 0] if pos_for_slot.shape[0] == n_decode else pos_for_slot[0, :]

        pos_for_slot = pos_for_slot.to(torch.long)  # [n_decode]
        block_idx = pos_for_slot // block_size
        block_off = pos_for_slot % block_size

        row = torch.arange(n_decode, device=blk_tables.device)
        blk_id = blk_tables[row, block_idx].to(torch.long)
        new_slots = (blk_id * block_size + block_off).to(slot_mapping.dtype)

        slot_mapping.copy_(new_slots)

    # ---- original execute_model body (mostly unchanged) ----
    if self.lora_config:
        assert model_input.lora_requests is not None
        assert model_input.lora_mapping is not None
        self.set_active_loras(model_input.lora_requests, model_input.lora_mapping)

    if self.prompt_adapter_config:
        assert model_input.prompt_adapter_requests is not None
        assert model_input.prompt_adapter_mapping is not None
        self.set_active_prompt_adapters(model_input.prompt_adapter_requests, model_input.prompt_adapter_mapping)

    self.attn_state.begin_forward(model_input)

    assert model_input.attn_metadata is not None
    prefill_meta = model_input.attn_metadata.prefill_metadata
    decode_meta = model_input.attn_metadata.decode_metadata

    virtual_engine = model_input.virtual_engine
    previous_hidden_states = kwargs.get("previous_hidden_states")

    if prefill_meta is None and decode_meta.use_cuda_graph:
        # 你要做这种强行改 slot_mapping/positions 的操作，建议先别开 cudagraph
        pass

    model_executable = self.model

    bypass_model_exec = False
    if self.need_recv_kv(model_input, kv_caches):
        hidden_or_intermediate_states, bypass_model_exec, model_input = \
            get_kv_transfer_group().recv_kv_caches_and_hidden_states(
                model_executable,
                model_input,
                kv_caches=kv_caches
            )

    multi_modal_kwargs = model_input.multi_modal_kwargs or {}
    seqlen_agnostic_kwargs = {
        "finished_requests_ids": model_input.finished_requests_ids,
        "request_ids_to_seq_ids": model_input.request_ids_to_seq_ids,
    } if self.has_inner_state else {}

    model_kwargs = {}
    if previous_hidden_states is not None:
        model_kwargs["previous_hidden_states"] = previous_hidden_states

    if not bypass_model_exec:
        with set_forward_context(model_input.attn_metadata, self.vllm_config, virtual_engine):
            hidden_or_intermediate_states = model_executable(
                input_ids=model_input.input_tokens,
                positions=model_input.input_positions,
                intermediate_tensors=intermediate_tensors,
                **MultiModalKwargs.as_kwargs(multi_modal_kwargs, device=self.device),
                **seqlen_agnostic_kwargs,
                **model_kwargs,
            )

    # ------------------- DROP video KV AFTER PREFILL (核心) -------------------
    if prefill_meta is not None and model_input.input_tokens is not None:
        video_token_id = getattr(self.model.config, "video_token_id", None)
        if video_token_id is not None:
            # 只处理 prefill tokens（假设你已关闭 chunked prefill，batch 不混 prefill+decode）
            num_prefill_tokens = int(getattr(prefill_meta, "num_prefill_tokens", model_input.input_tokens.shape[0]))

            tokens = model_input.input_tokens[:num_prefill_tokens]
            slot_mapping = model_input.attn_metadata.slot_mapping[:num_prefill_tokens]

            # 拿每个 request 的 prompt 长度
            prefill_seq_lens = None
            for name in ["prefill_seq_lens_tensor", "seq_lens_tensor"]:
                if hasattr(prefill_meta, name):
                    t = getattr(prefill_meta, name)
                    if torch.is_tensor(t) and t.numel() > 0:
                        prefill_seq_lens = t.detach().cpu().tolist()
                        break
            if prefill_seq_lens is None:
                # fallback：用 request 数和平均分割（不推荐）
                raise RuntimeError("Cannot find prefill_seq_lens_tensor; please adapt for your vLLM version.")

            # request 顺序对齐：按 seq_id 排序（与 metadata builder 常见顺序一致）
            if model_input.request_ids_to_seq_ids is None:
                raise RuntimeError("request_ids_to_seq_ids is None; cannot align deltas for prefill.")
            pairs = sorted(model_input.request_ids_to_seq_ids.items(), key=lambda x: x[1])
            req_ids = [rid for rid, _ in pairs[:len(prefill_seq_lens)]]

            # 按 seq_lens 做分段
            start = 0
            for rid, L in zip(req_ids, prefill_seq_lens):
                end = start + int(L)
                seg_tokens = tokens[start:end]
                seg_slots = slot_mapping[start:end]

                keep_mask = (seg_tokens != video_token_id)
                new_len = int(keep_mask.sum().item())
                drop_cnt = int(L) - new_len

                if drop_cnt > 0:
                    src_slots = seg_slots[keep_mask].to(torch.long)
                    dst_slots = seg_slots[:new_len].to(torch.long)

                    _compact_kv_for_one_sequence_inplace(kv_caches, src_slots, dst_slots)

                    # 记录 delta，供后续 decode 修正 positions/slot_mapping/seq_lens
                    self._hnx_drop_video_delta[rid] = drop_cnt
                else:
                    self._hnx_drop_video_delta.pop(rid, None)

                start = end
    # ------------------------------------------------------------------------

    if self.need_send_kv(model_input, kv_caches):
        get_kv_transfer_group().send_kv_caches_and_hidden_states(
            model_executable,
            model_input,
            kv_caches,
            hidden_or_intermediate_states,
        )

    if not get_pp_group().is_last_rank:
        return hidden_or_intermediate_states

    logits = self.model.compute_logits(hidden_or_intermediate_states, model_input.sampling_metadata)
    if not self.is_driver_worker:
        return []

    if model_input.async_callback is not None:
        model_input.async_callback()

    output: SamplerOutput = self.model.sample(
        logits=logits,
        sampling_metadata=model_input.sampling_metadata,
    )
    return [output]


def replace_execute_model():
    import vllm
    vllm.worker.model_runner.ModelRunner.execute_model = execute_model
