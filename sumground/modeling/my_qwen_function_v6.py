import transformers
import torch
from typing import Optional, Union, List, Tuple, Dict, Any
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import StoppingCriteriaList
from transformers.generation.utils import (
    GenerateNonBeamOutput,
    GenerateEncoderDecoderOutput,
    GenerateDecoderOnlyOutput,
)
from transformers.generation.configuration_utils import GenerationConfig
from transformers.generation.streamers import BaseStreamer
import os
import torch.nn as nn
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_utils import ModelOutput
import torch.nn.functional as F  # 如果文件里还没有这个 import，就加上
from transformers.generation.stopping_criteria import MaxLengthCriteria
# ---------------------------------hnx-start---------------------------------
def _find_subseq_starts_1d(haystack: torch.Tensor, needle: torch.Tensor) -> List[int]:
    """Find all exact-match occurrences of needle in haystack (both 1D)."""
    assert haystack.dim() == 1 and needle.dim() == 1
    n = needle.numel()
    if n == 0 or haystack.numel() < n:
        return []
    starts = []
    for i in range(haystack.numel() - n + 1):
        if torch.equal(haystack[i : i + n], needle):
            starts.append(i)
    return starts


def _find_subseq_starts_end_1d_timestamp(haystack: torch.Tensor) -> List[int]:
    """Find all exact-match occurrences of needle in haystack (both 1D)."""
    num_token_ids = torch.tensor([15,16,17,18,19,20,21,22,23,24], dtype=torch.long, device=haystack.device)
    # starts: i 满足 haystack[i]==27 且 haystack[i+1] 属于 num_token_ids
    m_start = (haystack[:-1] == 27) & torch.isin(haystack[1:], num_token_ids)
    starts = m_start.nonzero(as_tuple=False).squeeze(-1).tolist()

    # ends: i 满足 haystack[i]==29 且 haystack[i-2] 属于 num_token_ids（所以从下标2开始对齐）
    m_end = (haystack[2:] == 29) & torch.isin(haystack[:-2], num_token_ids)
    ends = (m_end.nonzero(as_tuple=False).squeeze(-1) + 2).tolist()
    ends = [end + 1 for end in ends] # 因为 ends 是下标，所以需要加 1
    return starts, ends




def _count_video_tokens_1d(seq: torch.Tensor, video_token_ids: torch.Tensor) -> int:
    """Count how many tokens in seq belong to video_token_ids."""
    if seq.numel() == 0:
        return 0
    try:
        return int(torch.isin(seq, video_token_ids.to(seq.device)).sum().item())
    except Exception:
        ids = video_token_ids.to(seq.device).view(1, -1)
        return int((seq.view(-1, 1) == ids).any(dim=1).sum().item())



def create_keep_mask_drop_between_visionstart_and_visionend(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    vision_start_id: int,
    summary_token_ids: torch.Tensor,
    drop_the_summary_token = False,
) -> torch.Tensor:
    bs, seq_len = input_ids.shape
    device = input_ids.device
    if isinstance(summary_token_ids, list) and isinstance(summary_token_ids[0], int):
        summary_token_ids = torch.tensor(summary_token_ids, dtype=torch.long).to(device)
        summary_token_ids = [ summary_token_ids ] * bs
    elif isinstance(summary_token_ids, torch.Tensor) and len(summary_token_ids.shape) == 1:
        summary_token_ids = summary_token_ids.to(device)
        summary_token_ids = [ summary_token_ids ] * bs
    

    # n_sum = int(summary_token_ids.numel())

    keep = torch.zeros((bs, seq_len), dtype=torch.bool, device=device)

    for b in range(bs):
        valid_pos = torch.nonzero(attention_mask[b].to(torch.bool), as_tuple=False).squeeze(-1)
        if valid_pos.numel() == 0:
            continue

        seq = input_ids[b, valid_pos]  # compacted valid tokens
        keep_valid = torch.ones((seq.numel(),), dtype=torch.bool, device=device)

        # locate vision_start in compacted view
        vs_pos = torch.where(seq == vision_start_id)[0]
        # vpos = int(vs_pos[0].item()) if vs_pos.numel() > 0 else None

        # locate summaries in compacted view
        sum_starts = _find_subseq_starts_1d(seq, summary_token_ids[b])

        if len(sum_starts) == 0 or len(vs_pos) == 0:
            keep[b, valid_pos] = keep_valid
        else:
            if drop_the_summary_token == False:
             # sum_start = sum_starts[-1]
                if len(vs_pos) == len(sum_starts):
                    for idx, vpos in enumerate(vs_pos):
                        vpos = int(vpos.item())
                        sum_start = sum_starts[idx]
                        keep_valid[vpos: sum_start] = False
                else:
                    assert len(vs_pos) == 1, f"vs_pos: {vs_pos}, sum_starts: {sum_starts}"
                    vpos = int(vs_pos[0].item())
                    sum_start = sum_starts[-1]
                    keep_valid[vpos: sum_start] = False
                keep[b, valid_pos] = keep_valid
            else:
                min_sum_start = min(sum_starts)
                min_vpos = min(vs_pos)
                min_idx = min(min_sum_start, min_vpos)
                max_sum_start = max(sum_starts)
                keep_valid[min_idx: max_sum_start] = False
                keep[b, valid_pos] = keep_valid

    # print(f'vs_pos: {vs_pos}, sum_starts: {sum_starts}')
    # print(f'min_idx: {min_idx}, max_sum_start: {max_sum_start}')   
    # import pdb; pdb.set_trace()


    return keep



def create_keep_mask_drop_between_visionstart_and_visionend_for_timestamp(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    vision_start_id: int,
) -> torch.Tensor:
    bs, seq_len = input_ids.shape
    device = input_ids.device

    keep = torch.zeros((bs, seq_len), dtype=torch.bool, device=device)

    for b in range(bs):
        valid_pos = torch.nonzero(attention_mask[b].to(torch.bool), as_tuple=False).squeeze(-1)
        if valid_pos.numel() == 0:
            continue

        seq = input_ids[b, valid_pos]  # compacted valid tokens
        keep_valid = torch.ones((seq.numel(),), dtype=torch.bool, device=device)

        # locate vision_start in compacted view
        vs_pos = torch.where(seq == vision_start_id)[0]
        # vpos = int(vs_pos[0].item()) if vs_pos.numel() > 0 else None

        # locate summaries in compacted view
        sum_starts, sum_ends = _find_subseq_starts_end_1d_timestamp(seq)
        if len(sum_starts) == 0 or len(vs_pos) == 0:
            keep[b, valid_pos] = keep_valid
        else:
             # sum_start = sum_starts[-1]
            if len(vs_pos) == len(sum_starts):
                for idx, vpos in enumerate(vs_pos):
                    vpos = int(vpos.item())
                    sum_start = sum_starts[idx]
                    keep_valid[vpos: sum_start] = False
            else:
                assert len(vs_pos) == 1, f"vs_pos: {vs_pos}, sum_starts: {sum_starts}"
                vpos = int(vs_pos[0].item())
                sum_start = sum_starts[-1]
                keep_valid[vpos: sum_start] = False
            keep[b, valid_pos] = keep_valid
    return keep


# def create_keep_mask_drop_between_visionstart_and_visionend(
#     input_ids: torch.Tensor,
#     attention_mask: torch.Tensor,
#     vision_start_id: int,
#     vision_end_id: int,
# ) -> torch.Tensor:
#     """
#     keep_mask: True=keep, False=drop. (Padding-agnostic; works for left-/right-pad or mixed.)

#     Rule:
#       - drop tokens strictly between <vision_start> and <vision_end>
#       - not keep <vision_start> and <vision_end> itself
#       - keep other VALID tokens (attention_mask==1)
#     """
#     bs, seq_len = input_ids.shape
#     device = input_ids.device

#     keep = torch.zeros((bs, seq_len), dtype=torch.bool, device=device)

#     for b in range(bs):
#         valid_pos = torch.nonzero(attention_mask[b].to(torch.bool), as_tuple=False).squeeze(-1)
#         if valid_pos.numel() == 0:
#             continue

#         seq = input_ids[b, valid_pos]  # compacted valid tokens
#         keep_valid = torch.ones((seq.numel(),), dtype=torch.bool, device=device)

#         # locate vision_start in compacted view
#         vs_pos = torch.where(seq == vision_start_id)[0] # 输出的是tuple, 所以取第一个元素
#         ve_pos = torch.where(seq == vision_end_id)[0]

#         vpos = int(vs_pos[0].item()) if vs_pos.numel() > 0 else None
#         vepos = int(ve_pos[0].item()) if ve_pos.numel() > 0 else None   
#         # drop the tokens between vision_start and vision_end

#         if vpos is not None and vepos is not None and vpos >= 0 and vepos > vpos + 1:
#             keep_valid[vpos : vepos + 1] = False # drop the tokens between vision_start and vision_end

#         keep[b, valid_pos] = keep_valid

#     return keep


def _ensure_dynamic_cache(past_key_values) -> Cache:
    """
    Best-effort normalize past_key_values to a Cache (prefer DynamicCache).
    """
    if past_key_values is None:
        return DynamicCache()
    if isinstance(past_key_values, Cache):
        return past_key_values
    # legacy tuples -> DynamicCache if available
    try:
        return DynamicCache.from_legacy_cache(past_key_values)
    except Exception as e:
        raise TypeError(f"Unsupported past_key_values type: {type(past_key_values)}") from e


def drop_positions_from_cache_variable_leftpad(
    past_key_values,
    keep_mask_2d: torch.Tensor,   # [B, S] bool
    input_ids: torch.Tensor,
    pad_token_id: int,
):
    B, S = keep_mask_2d.shape
    device = keep_mask_2d.device

    kept_lengths = keep_mask_2d.sum(dim=1)                  # [B]
    max_new_len = int(kept_lengths.max().item())
    if max_new_len == 0:
        raise ValueError("All tokens are dropped; empty cache.")

    # 1) 构造 padded indices + mask（只做一次，复用到所有层）
    idx_padded = torch.zeros((B, max_new_len), dtype=torch.long, device=device)
    mask_padded = torch.zeros((B, max_new_len), dtype=torch.bool, device=device)

    for b in range(B):
        idx = torch.nonzero(keep_mask_2d[b], as_tuple=False).squeeze(-1)  # [Lb]
        Lb = int(idx.numel())
        if Lb > 0:
            idx_padded[b, max_new_len - Lb:] = idx
            mask_padded[b, max_new_len - Lb:] = True

    # 2) 预先 expand 出 gather 用的 index / mask（expand 不分配大内存）
    # old_k: [B, H, S, D] -> new_k: [B, H, max_new_len, D]
    # idx_expanded: [B, 1, max_new_len, 1] -> expand 到 [B,H,max_new_len,D]
    idx_base = idx_padded[:, None, :, None]                  # [B,1,L,1]
    mask_base = mask_padded[:, None, :, None]                # [B,1,L,1]

    for l in range(len(past_key_values.key_cache)):
        old_k = past_key_values.key_cache[l]
        old_v = past_key_values.value_cache[l]
        if old_k is None:
            continue
        # old_k: [B,H,S,D]
        Bk, H, Sk, D = old_k.shape
        assert Bk == B and Sk == S

        idx_expanded = idx_base.expand(B, H, max_new_len, D)
        mask_expanded = mask_base.expand(B, H, max_new_len, D)

        new_k = old_k.gather(dim=2, index=idx_expanded)
        new_v = old_v.gather(dim=2, index=idx_expanded)

        # padding 位置清零，避免错误梯度回到 idx=0
        new_k = new_k.masked_fill(~mask_expanded, 0)
        new_v = new_v.masked_fill(~mask_expanded, 0)

        past_key_values.key_cache[l] = new_k
        past_key_values.value_cache[l] = new_v

    # attention_mask / input_ids（不需要梯度）照旧
    new_attention_mask = torch.zeros((B, max_new_len), dtype=torch.long, device=device)
    for b in range(B):
        Lb = int(kept_lengths[b].item())
        if Lb > 0:
            new_attention_mask[b, max_new_len - Lb:] = 1

    new_input_ids = torch.full((B, max_new_len), pad_token_id, dtype=torch.long, device=device)
    for b in range(B):
        kept_tokens = input_ids[b][keep_mask_2d[b]]
        Lb = int(kept_tokens.numel())
        if Lb > 0:
            new_input_ids[b, max_new_len - Lb:] = kept_tokens

    return past_key_values, new_attention_mask, new_input_ids


def drop_positions_from_cache_variable_leftpad_selective_grad(
    past_key_values,
    keep_mask_2d: torch.Tensor,        # [B, S] bool  (S = total seq of current cache)
    input_ids: torch.Tensor,
    pad_token_id: int,
    prefix_kv_refs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    prefix_seq_len: int = 0,
):
    """
    Same semantics as ``drop_positions_from_cache_variable_leftpad``, but with an
    optimised gradient path for the *selective-grad two-pass* scenario.

    Problem solved
    --------------
    After a vision forward under ``torch.no_grad()``, ``DynamicCache.update``
    replaces each layer's KV tensor with a **new leaf tensor** (the ``torch.cat``
    inside ``update`` runs without grad tracking).  This destroys the gradient
    chain of the *prefix* KV that was computed **with** gradient in earlier stages.

    The old workaround ``detach_dynamic_cache_suffix_`` tried to recover the prefix
    gradient by slicing + cat, but (a) it cannot restore grad on a leaf tensor,
    and (b) it introduces a redundant ``CatBackward`` node in every layer.

    This function eliminates both issues by gathering *directly* from the saved
    prefix references (which still carry gradient) for positions that belong to
    the prefix region, and from the current ``past_key_values`` for positions in
    the suffix region (summary tokens produced with gradient).

    Parameters
    ----------
    past_key_values : DynamicCache
        The cache **after** both the vision pass (no_grad) *and* the summary pass
        (with grad).  Its total seq = prefix_seq_len + vision_len + summary_len.
    keep_mask_2d : Tensor [B, S]  bool
        Which positions to keep.  Vision positions are False (dropped).
    input_ids, pad_token_id : same as the original function.
    prefix_kv_refs : list[(k, v)] or None
        Per-layer references saved **before** the no_grad vision forward.
        Each k/v has shape [B, H, prefix_seq_len, D] and retains gradient.
        When ``None``, falls back to the original (non-selective) behaviour.
    prefix_seq_len : int
        Sequence length of the prefix region inside the cache.
        index  < prefix_seq_len  →  gather from ``prefix_kv_refs``  (has grad)
        index >= prefix_seq_len  →  gather from ``past_key_values`` (vision part
        will be dropped anyway; summary part has grad)
    """
    B, S = keep_mask_2d.shape
    device = keep_mask_2d.device

    kept_lengths = keep_mask_2d.sum(dim=1)                     # [B]
    max_new_len = int(kept_lengths.max().item())
    if max_new_len == 0:
        raise ValueError("All tokens are dropped; empty cache.")

    # ---- 1) build padded indices & mask (identical to original, done once) ----
    idx_padded = torch.zeros((B, max_new_len), dtype=torch.long, device=device)
    mask_padded = torch.zeros((B, max_new_len), dtype=torch.bool, device=device)

    for b in range(B):
        idx = torch.nonzero(keep_mask_2d[b], as_tuple=False).squeeze(-1)  # [Lb]
        Lb = int(idx.numel())
        if Lb > 0:
            idx_padded[b, max_new_len - Lb:] = idx
            mask_padded[b, max_new_len - Lb:] = True

    # ---- 2) per-layer gather ----
    if prefix_kv_refs is not None and prefix_seq_len > 0:
        # ----- selective-grad path -----
        # classify each kept position: does it come from the prefix or the suffix?
        is_from_prefix = (idx_padded < prefix_seq_len) & mask_padded   # [B, L]
        is_from_suffix = (~is_from_prefix) & mask_padded               # [B, L]

        # indices for gathering from the prefix tensor ([0, prefix_seq_len))
        idx_for_prefix = idx_padded.clone()
        idx_for_prefix[~is_from_prefix] = 0          # dummy, will be zeroed out

        # indices for gathering from the FULL cache (suffix region keeps its
        # absolute position so we can gather directly from past_key_values)
        idx_for_suffix = idx_padded.clone()
        idx_for_suffix[~is_from_suffix] = 0          # dummy

        # expand to 4-D for gather: [B,1,L,1]
        idx_pfx_4d = idx_for_prefix[:, None, :, None]
        idx_sfx_4d = idx_for_suffix[:, None, :, None]
        is_pfx_4d  = is_from_prefix[:, None, :, None]       # [B,1,L,1]
        mask_4d    = mask_padded[:, None, :, None]           # [B,1,L,1]

        for l in range(len(past_key_values.key_cache)):
            full_k = past_key_values.key_cache[l]            # [B,H,S,D]  (leaf / summary-grad)
            full_v = past_key_values.value_cache[l]
            if full_k is None:
                continue
            _, H, _, D = full_k.shape

            # expand indices to [B,H,L,D]
            idx_pfx_exp = idx_pfx_4d.expand(B, H, max_new_len, D)
            idx_sfx_exp = idx_sfx_4d.expand(B, H, max_new_len, D)
            is_pfx_exp  = is_pfx_4d.expand(B, H, max_new_len, D)
            mask_exp    = mask_4d.expand(B, H, max_new_len, D)

            # gather from saved prefix (has grad)
            k_prefix_src, v_prefix_src = prefix_kv_refs[l]   # [B,H,P,D]
            k_from_pfx = k_prefix_src.gather(dim=2, index=idx_pfx_exp)
            v_from_pfx = v_prefix_src.gather(dim=2, index=idx_pfx_exp)

            # gather from full cache for suffix positions
            # (vision positions are dropped so only summary positions survive)
            k_from_sfx = full_k.gather(dim=2, index=idx_sfx_exp)
            v_from_sfx = full_v.gather(dim=2, index=idx_sfx_exp)

            # merge: prefix positions ← prefix gather; suffix positions ← suffix gather
            new_k = torch.where(is_pfx_exp, k_from_pfx, k_from_sfx)
            new_v = torch.where(is_pfx_exp, v_from_pfx, v_from_sfx)

            # zero out padding positions (avoid stale grad flowing to idx=0)
            new_k = new_k.masked_fill(~mask_exp, 0)
            new_v = new_v.masked_fill(~mask_exp, 0)

            past_key_values.key_cache[l] = new_k
            past_key_values.value_cache[l] = new_v
    else:
        # ----- original (non-selective) path -----
        idx_base  = idx_padded[:, None, :, None]              # [B,1,L,1]
        mask_base = mask_padded[:, None, :, None]

        for l in range(len(past_key_values.key_cache)):
            old_k = past_key_values.key_cache[l]
            old_v = past_key_values.value_cache[l]
            if old_k is None:
                continue
            _, H, _, D = old_k.shape
            idx_expanded  = idx_base.expand(B, H, max_new_len, D)
            mask_expanded = mask_base.expand(B, H, max_new_len, D)

            new_k = old_k.gather(dim=2, index=idx_expanded)
            new_v = old_v.gather(dim=2, index=idx_expanded)
            new_k = new_k.masked_fill(~mask_expanded, 0)
            new_v = new_v.masked_fill(~mask_expanded, 0)

            past_key_values.key_cache[l] = new_k
            past_key_values.value_cache[l] = new_v

    # ---- 3) rebuild attention_mask & input_ids (no gradient needed) ----
    new_attention_mask = torch.zeros((B, max_new_len), dtype=torch.long, device=device)
    for b in range(B):
        Lb = int(kept_lengths[b].item())
        if Lb > 0:
            new_attention_mask[b, max_new_len - Lb:] = 1

    new_input_ids = torch.full((B, max_new_len), pad_token_id, dtype=torch.long, device=device)
    for b in range(B):
        kept_tokens = input_ids[b][keep_mask_2d[b]]
        Lb = int(kept_tokens.numel())
        if Lb > 0:
            new_input_ids[b, max_new_len - Lb:] = kept_tokens

    return past_key_values, new_attention_mask, new_input_ids


# def drop_positions_from_cache_variable_leftpad(
#     past_key_values,
#     keep_mask_2d: torch.Tensor,
#     input_ids: torch.Tensor,
#     pad_token_id: int,
# ):
#     bs, seq_len = keep_mask_2d.shape
#     device = keep_mask_2d.device

#     kept_lengths = keep_mask_2d.sum(dim=1)  # [bs]
#     max_new_len = int(kept_lengths.max().item())
#     if max_new_len == 0:
#         raise ValueError("All tokens are dropped; empty cache.")

#     for l in range(len(past_key_values.key_cache)):
#         old_k = past_key_values.key_cache[l]
#         old_v = past_key_values.value_cache[l]
#         if old_k is None:
#             continue

#         assert old_k.shape[0] == bs and old_k.shape[2] == seq_len, (old_k.shape, (bs, seq_len))

#         idx_list = [torch.nonzero(keep_mask_2d[b], as_tuple=False).squeeze(-1) for b in range(bs)]

#         k_list = []
#         v_list = []
#         for b, idx in enumerate(idx_list):
#             kb = old_k[b, :, idx, :]  # [heads, L, dim]
#             vb = old_v[b, :, idx, :]  # [heads, L, dim]
#             pad_len = max_new_len - kb.size(1)
#             if pad_len > 0:
#                 kb = F.pad(kb, (0, 0, pad_len, 0))  # 左 pad L 维
#                 vb = F.pad(vb, (0, 0, pad_len, 0))
#             k_list.append(kb)
#             v_list.append(vb)

#         past_key_values.key_cache[l] = torch.stack(k_list, dim=0)   # [bs, heads, max_new_len, dim]，保留计算图
#         past_key_values.value_cache[l] = torch.stack(v_list, dim=0)

#     # attention_mask / input_ids 这部分不需要梯度，保持你原来的实现也行
#     new_attention_mask = torch.zeros((bs, max_new_len), dtype=torch.long, device=device)
#     for b in range(bs):
#         Lb = int(kept_lengths[b].item())
#         if Lb > 0:
#             new_attention_mask[b, max_new_len - Lb :] = 1

#     new_input_ids = torch.full((bs, max_new_len), pad_token_id, dtype=torch.long, device=device)
#     for b in range(bs):
#         kept_tokens = input_ids[b][keep_mask_2d[b]]
#         Lb = int(kept_tokens.numel())
#         if Lb > 0:
#             new_input_ids[b, max_new_len - Lb :] = kept_tokens

#     return past_key_values, new_attention_mask, new_input_ids
    
def _normalize_summary_token_ids_for_batch(
    summary_token_ids: Any,
    batch_size: int,
    device: torch.device,
) -> Union[torch.Tensor, List[torch.Tensor]]:
    """
    Normalize summary_token_ids into either:
      - shared 1D tensor [L]
      - per-sample list of 1D tensors, len == batch_size

    Accepted inputs:
      - torch.Tensor: [L] (shared) or [bs, L] (per-sample fixed length)
      - list[int] (shared)
      - list[list[int]] (per-sample, len==bs)
      - list[torch.Tensor] (per-sample, len==bs)
    """
    if isinstance(summary_token_ids, torch.Tensor):
        if summary_token_ids.dim() == 1:
            return summary_token_ids.to(device=device, dtype=torch.long).view(-1)
        if summary_token_ids.dim() == 2 and int(summary_token_ids.size(0)) == int(batch_size):
            return [
                summary_token_ids[b].to(device=device, dtype=torch.long).view(-1) for b in range(batch_size)
            ]
        raise ValueError(
            f"summary_token_ids tensor must be 1D [L] or 2D [bs, L], got shape={tuple(summary_token_ids.shape)} bs={batch_size}"
        )

    if isinstance(summary_token_ids, (list, tuple)):
        if len(summary_token_ids) == 0:
            return torch.tensor([], dtype=torch.long, device=device)

        # per-sample: list[list[int]] or list[Tensor] with len==bs
        if len(summary_token_ids) == batch_size and isinstance(summary_token_ids[0], (list, tuple, torch.Tensor)):
            per: List[torch.Tensor] = []
            for b in range(batch_size):
                item = summary_token_ids[b]
                if isinstance(item, torch.Tensor):
                    per.append(item.to(device=device, dtype=torch.long).view(-1))
                else:
                    per.append(torch.tensor(list(item), dtype=torch.long, device=device).view(-1))
            return per

        # shared: list[int]
        return torch.tensor(list(summary_token_ids), dtype=torch.long, device=device).view(-1)

    raise TypeError(f"Unsupported summary_token_ids type: {type(summary_token_ids)}")




def _build_stage_ranges_by_summaries_for_timestamp(
    full_input_ids: torch.Tensor,
    full_attention_mask: torch.Tensor,
) -> Tuple[List[List[Tuple[int, int]]], List[int]]: 
    """
    Build stage ranges by summaries for timestamp.
    """
    bs, _ = full_input_ids.shape
    device = full_input_ids.device

    ranges: List[List[Tuple[int, int]]] = []
    num_summaries: List[int] = []
    valid_lens: List[int] = []
    sum_starts_all: List[List[int]] = []

    for b in range(bs):
        valid_len = int(full_attention_mask[b].sum().item())
        valid_lens.append(valid_len)
        # IMPORTANT: padding-agnostic slice of valid tokens.
        # With left padding, valid tokens are at the end (pad_left = seq_len_total - valid_len).
        seq_len_total = int(full_input_ids.size(1))
        pad_left = max(0, seq_len_total - valid_len)
        seq = full_input_ids[b, pad_left : pad_left + valid_len]

        starts, ends = _find_subseq_starts_end_1d_timestamp(seq)

        sum_starts_all.append(starts)
        K = len(starts)
        num_summaries.append(K)

        rb: List[Tuple[int, int]] = []
        if K == 0 :
            if valid_len > 0:
                rb.append((0, valid_len))
            ranges.append(rb)
            continue

        # 1) each clip stage ends exactly at each summary end
        prev_end = 0
        for end in ends:
            rb.append((prev_end, end))
            prev_end = end

        # 2) if anything remains after the LAST summary, put it into a final tail stage
        if prev_end < valid_len:
            rb.append((prev_end, valid_len))

        ranges.append(rb)

    return ranges, num_summaries, valid_lens, sum_starts_all


def _build_stage_ranges_by_summaries(
    full_input_ids: torch.Tensor,
    full_attention_mask: torch.Tensor,
    summary_token_ids: Any,
) -> Tuple[List[List[Tuple[int, int]]], List[int], List[int], List[List[int]]]:
    """
    Per sample b:
      find summary occurrences (start positions) => K summaries

      stage ranges (e exclusive):
        stage0: [0, end(sum0))
        stage1: [end(sum0), end(sum1))
        ...
        stageK-1: [end(sumK-2), end(sumK-1))     # last clip ends at LAST summary
        tail:   [end(sumK-1), valid_len)         # remaining text tokens as final stage (if any)

    Return:
      ranges[b] = list[(s,e)] (e exclusive)
      num_summaries[b] = K
      valid_lens[b]
      sum_starts[b] = list of summary starts
    """
    bs, _ = full_input_ids.shape
    device = full_input_ids.device
    summary_token_ids = _normalize_summary_token_ids_for_batch(summary_token_ids, bs, device)

    ranges: List[List[Tuple[int, int]]] = []
    num_summaries: List[int] = []
    valid_lens: List[int] = []
    sum_starts_all: List[List[int]] = []

    for b in range(bs):
        valid_len = int(full_attention_mask[b].sum().item())
        valid_lens.append(valid_len)
        # IMPORTANT: padding-agnostic slice of valid tokens.
        seq_len_total = int(full_input_ids.size(1))
        pad_left = max(0, seq_len_total - valid_len)
        seq = full_input_ids[b, pad_left : pad_left + valid_len]

        needle = summary_token_ids[b] if isinstance(summary_token_ids, list) else summary_token_ids
        needle = needle.to(device=device, dtype=torch.long).view(-1)
        n_sum = int(needle.numel())

        starts = _find_subseq_starts_1d(seq, needle)
        # if os.getenv("DEBUG_MODE") == "true":
        #     print(f"[DEBUG] starts(b={b})={starts}, needle_len={n_sum}")
        sum_starts_all.append(starts)
        K = len(starts)
        num_summaries.append(K)

        rb: List[Tuple[int, int]] = []
        if K == 0 or n_sum == 0:
            if valid_len > 0:
                rb.append((0, valid_len))
            ranges.append(rb)
            continue

        ends = [s + n_sum for s in starts]  # summary end positions (exclusive)

        # 1) each clip stage ends exactly at each summary end
        prev_end = 0
        for end in ends:
            rb.append((prev_end, end))
            prev_end = end

        # 2) if anything remains after the LAST summary, put it into a final tail stage
        if prev_end < valid_len:
            rb.append((prev_end, valid_len))

        ranges.append(rb)

    return ranges, num_summaries, valid_lens, sum_starts_all




def _slice_pixel_values_videos_flat_tokens(
    pixel_values_videos: torch.Tensor,  # [TOTAL_VIDEO_TOKENS, D]
    starts: List[int],
    counts: List[int],
    spatial_merge_size: int,
) -> Optional[torch.Tensor]:
    """Slice flattened video-token embeddings by per-sample contiguous ranges, concat in batch order (only where count>0)."""
    if pixel_values_videos is None:
        return None
    parts = []
    for b in range(len(starts)):
        s = int(starts[b])
        c = int(counts[b]) * spatial_merge_size**2 # because of the 2*2 spatial pooling
        if c > 0:
            parts.append(pixel_values_videos[s : s + c])
    if len(parts) == 0:
        return None
    return torch.cat(parts, dim=0)


def _make_stage_video_grid_thw_active(
    video_grid_thw: Any,  # typically tensor [N_video,3] or [bs,3]
    stage_video_counts: List[int],  # len==bs
    spatial_merge_size: int,
) -> Any:
    """
    Build stage video_grid_thw aligned with the concatenated pv_stage (i.e., only for samples with count>0, in batch order).

    For each active sample:
      tokens_per_ts = (H//merge) * (W//merge)
      T_stage = stage_video_tokens // tokens_per_ts
      keep (H,W) same as original grid.

    Returns:
      Tensor [N_active,3] if input was tensor-like, else list.
    """
    if video_grid_thw is None:
        return None
    bs = len(stage_video_counts)

    # helper to fetch (T,H,W) for sample b from possibly-bs grid
    def _get_thw_for_b(b: int):
        if isinstance(video_grid_thw, torch.Tensor):
            vg = video_grid_thw
            if vg.dim() == 3 and vg.size(1) == 1 and vg.size(-1) == 3:
                vg = vg.squeeze(1)
            # common: [bs,3]
            if vg.dim() == 2 and vg.size(0) == bs and vg.size(1) == 3:
                return int(vg[b, 0].item()), int(vg[b, 1].item()), int(vg[b, 2].item())
            # already per-active list [N,3] doesn't let us index by b safely
            return None
        if isinstance(video_grid_thw, (list, tuple)) and len(video_grid_thw) == bs:
            g = video_grid_thw[b]
            if isinstance(g, torch.Tensor) and g.numel() == 3:
                return int(g[0].item()), int(g[1].item()), int(g[2].item())
            if isinstance(g, (list, tuple)) and len(g) == 3:
                return int(g[0]), int(g[1]), int(g[2])
        return None

    active_rows = []
    for b in range(bs):
        cnt = int(stage_video_counts[b])
        if cnt <= 0:
            continue
        thw = _get_thw_for_b(b)
        if thw is None:
            # best-effort fallback: keep as-is
            continue
        T, H, W = thw
        llm_h = max(1, H // max(1, spatial_merge_size))
        llm_w = max(1, W // max(1, spatial_merge_size))
        tokens_per_ts = max(1, llm_h * llm_w)
        T_stage = cnt // tokens_per_ts
        active_rows.append([T_stage, H, W])

    if len(active_rows) == 0:
        return None
    return torch.tensor(active_rows, dtype=torch.long, device=video_grid_thw.device if isinstance(video_grid_thw, torch.Tensor) else None)


def _drop_mm_inputs_after_prefill(model_kwargs: Dict[str, Any]) -> None:
    for k in ["pixel_values_videos", "video_grid_thw", "pixel_values", "image_grid_thw"]:
        if k in model_kwargs:
            model_kwargs.pop(k, None)


def _qwen25vl_get_rope_index_3d_chunk(
    *,
    input_ids: torch.Tensor,             # [B, Lq]
    attention_mask: torch.Tensor,         # [B, Lq]
    video_grid_thw: Optional[torch.Tensor],  # [N_active, 3] (aligned with active samples encountered in batch order)
    second_per_grid_ts: Optional[torch.Tensor],  # [N_active] or None (optional)
    video_token_id: int,
    spatial_merge_size: int,
    base_offsets: torch.Tensor,           # [B] long, added to ALL 3 dims for valid tokens
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build Qwen2.5-VL style 3D mRoPE position_ids for a CHUNK (no prefix in input_ids),
    but advanced by per-sample base_offsets so staged prefill stays contiguous in ORIGINAL position space.

    Returns:
      position_ids: [3, B, Lq] (pad positions set to 1)
      mrope_position_deltas: [B, 1] (computed like upstream: max_pos+1 - Lq)
    """
    device = input_ids.device
    B, Lq = input_ids.shape
    base_offsets = base_offsets.to(device=device, dtype=torch.long).view(B)

    # compact per sample (valid tokens only) for parsing; we still output full [B,Lq]
    position_ids_full = torch.ones((3, B, Lq), dtype=torch.long, device=device)

    mrope_deltas = torch.zeros((B, 1), dtype=torch.long, device=device)

    # global pointer into video_grid_thw for "active samples encountered that have video"
    video_index = 0
    has_video_grid = video_grid_thw is not None and isinstance(video_grid_thw, torch.Tensor) and video_grid_thw.numel() > 0
    has_second = second_per_grid_ts is not None and isinstance(second_per_grid_ts, torch.Tensor)

    for i in range(B):
        valid = torch.nonzero(attention_mask[i].to(torch.bool), as_tuple=False).squeeze(-1)
        if valid.numel() == 0:
            # keep default ones
            mrope_deltas[i, 0] = 0 - Lq
            continue

        tokens = input_ids[i, valid].tolist()


        # determine whether this chunk contains any video placeholders
        has_video = any(t == video_token_id for t in tokens)

        llm_pos_ids_list: List[torch.Tensor] = []
        st = 0

        # stage-local starting index (within this chunk); base_offsets applied later
        st_idx = 0

        # Case A: chunk contains a <vision_start> ... treat as a multimodal chunk
        # Case B: chunk has video tokens but no vision_start ... still treat as multimodal for your timestamp-interleaving layout
        if has_video:
            # We treat it as ONE video block with T from video_grid_thw[video_index]
            # If video_grid_thw is missing, fallback to pure text cumsum.
            if not has_video_grid or video_index >= int(video_grid_thw.size(0)):
                # fallback: 1D text positions
                pos = torch.arange(len(tokens), device=device, dtype=torch.long).unsqueeze(0).repeat(3, 1)
                # write back
                pos = pos + base_offsets[i].view(1, 1)
                for d in range(3):
                    position_ids_full[d, i, valid] = pos[d]
                mrope_deltas[i, 0] = int(pos.max().item()) + 1 - Lq
                continue

            # find first video_token position
            try:
                ed_video = tokens.index(video_token_id, st)
            except ValueError:
                # no video token despite has_video? shouldn't happen
                pos = torch.arange(len(tokens), device=device, dtype=torch.long).unsqueeze(0).repeat(3, 1)
                pos = pos + base_offsets[i].view(1, 1)
                for d in range(3):
                    position_ids_full[d, i, valid] = pos[d]
                mrope_deltas[i, 0] = int(pos.max().item()) + 1 - Lq
                continue

            # text before first video token
            text_len = ed_video - st
            if text_len > 0:
                text_pos = torch.arange(text_len, device=device, dtype=torch.long).unsqueeze(0).repeat(3, 1) + st_idx
                llm_pos_ids_list.append(text_pos)
                st_idx = int(text_pos.max().item()) + 1

            # video grid for THIS encountered video (active-only list)
            t, h, w = video_grid_thw[video_index]
            video_index += 1

            llm_grid_t = int(t.item())
            llm_grid_h = max(1, int(h.item()) // max(1, spatial_merge_size))
            llm_grid_w = max(1, int(w.item()) // max(1, spatial_merge_size))
            tokens_per_timestamp = llm_grid_h * llm_grid_w

            if llm_grid_t > 0:
                # build full 3D grid for the stage-local video block
                t_index = torch.arange(llm_grid_t, device=device, dtype=torch.long).view(-1, 1).expand(-1, llm_grid_h * llm_grid_w).flatten()
                h_index = torch.arange(llm_grid_h, device=device, dtype=torch.long).view(1, -1, 1).expand(llm_grid_t, -1, llm_grid_w).flatten()
                w_index = torch.arange(llm_grid_w, device=device, dtype=torch.long).view(1, 1, -1).expand(llm_grid_t, llm_grid_h, -1).flatten()

                # base 3D indices, then we override t-dim to be "sequential block-wise" like your upstream snippet
                v_pos = torch.stack([t_index, h_index, w_index]) + st_idx

                # locate per-timestamp slices by scanning token stream for next video_token occurrences
                my_st = ed_video
                my_end = ed_video
                for j in range(llm_grid_t):
                    # assign sequential t-dim starting from the last assigned position + 1
                    if len(llm_pos_ids_list) > 0:
                        v_pos[0, j * tokens_per_timestamp : (j + 1) * tokens_per_timestamp] = llm_pos_ids_list[-1][0, -1] + 1
                    else:
                        v_pos[0, j * tokens_per_timestamp : (j + 1) * tokens_per_timestamp] = 0

                    llm_pos_ids_list.append(v_pos[:, j * tokens_per_timestamp : (j + 1) * tokens_per_timestamp])

                    if j == llm_grid_t - 1:
                        break

                    # jump over current video token block (tokens_per_timestamp placeholders)
                    my_st = my_end + tokens_per_timestamp
                    # find next block start (<video_token>)
                    try:
                        my_end = tokens.index(video_token_id, my_st)
                    except ValueError:
                        # no next block; stop timestamp insertion
                        break

                    # timestamp tokens between blocks: [my_st, my_end)
                    ts_len = my_end - my_st
                    if ts_len > 0:
                        last_t = llm_pos_ids_list[-1][0, -1]  # use t-dim only (critical!)
                        ts_start = last_t + 1
                        ts_pos = torch.arange(ts_len, device=device, dtype=torch.long).unsqueeze(0).repeat(3, 1) + ts_start
                        llm_pos_ids_list.append(ts_pos)

            # remaining tail (after last timestamp/video part inside this chunk)
            # We approximate by "everything after the last emitted position_ids corresponds to remaining tokens after last parsed point"
            # For robustness, fill remaining tokens (if any) as sequential 1D text.
            emitted = sum(int(x.size(1)) for x in llm_pos_ids_list)
            remaining = len(tokens) - emitted
            if remaining > 0:
                start = (llm_pos_ids_list[-1][0, -1] + 1) if len(llm_pos_ids_list) > 0 else 0
                tail_pos = torch.arange(remaining, device=device, dtype=torch.long).unsqueeze(0).repeat(3, 1) + start
                llm_pos_ids_list.append(tail_pos)
            pos_local = torch.cat(llm_pos_ids_list, dim=1)  # [3, L_valid]
        else:
            # pure text chunk: standard 1D positions replicated to 3 dims
            L_valid = len(tokens)
            pos_local = torch.arange(L_valid, device=device, dtype=torch.long).unsqueeze(0).repeat(3, 1)

        # apply base offset for staged continuity
        pos_local = pos_local + base_offsets[i].view(1, 1)

        # write back into full [B,Lq] at valid positions
        for d in range(3):
            position_ids_full[d, i, valid] = pos_local[d]

        # delta like upstream: max_pos+1 - padded_length(Lq)
        mrope_deltas[i, 0] = int(pos_local.max().item()) + 1 - Lq

    return position_ids_full, mrope_deltas


# ---------------------------------hnx-end---------------------------------


def _build_dummy_pv_for_zero3(
    model,
    spatial_merge_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, Any]:
    """Build minimal dummy pixel_values_videos + video_grid_thw so the vision
    encoder forward is always executed, keeping DeepSpeed ZeRO-3 prefetched
    params from remaining INFLIGHT."""
    pe = model.visual.patch_embed
    in_dim = pe.in_channels * pe.temporal_patch_size * pe.patch_size * pe.patch_size
    merge2 = spatial_merge_size * spatial_merge_size
    dummy_pv = torch.zeros((merge2, in_dim), dtype=dtype, device=device)
    dummy_vg = torch.tensor(
        [[1, spatial_merge_size, spatial_merge_size]], dtype=torch.long, device=device,
    )
    return {"pixel_values_videos": dummy_pv, "video_grid_thw": dummy_vg}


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
    """
    Integrated staged prefill:
      - past_key_values maintained as (Dynamic)Cache
      - per-stage position_ids uses Qwen2.5-VL style 3D mRoPE get_rope_index-like logic
      - after each stage: prune KV by keep-mask (drop between vision_start and summaries, and between summaries), LEFT-pad
      - update rope_deltas after pruning so decode positions stay correct
    """
    pad_token_id = int(generation_config._pad_token_tensor)

    output_attentions = generation_config.output_attentions
    output_hidden_states = generation_config.output_hidden_states
    output_scores = generation_config.output_scores
    output_logits = generation_config.output_logits
    return_dict_in_generate = generation_config.return_dict_in_generate
    has_eos_stopping_criteria = any(hasattr(c, "eos_token_id") for c in stopping_criteria)
    do_sample = generation_config.do_sample

    # Pop stage2-specific kwargs that are not used by this non-gate variant
    model_kwargs.pop("stage2_per_sample_detail", None)
    model_kwargs.pop("stage2_vision_cache_mode", None)

    # summary tokens
    summary_token_ids = model_kwargs["summary_token_ids"]
    bs = int(input_ids.shape[0])
    if summary_token_ids is not None:
        summary_token_ids = _normalize_summary_token_ids_for_batch(summary_token_ids, bs, input_ids.device)


    drop_the_summary_token = model_kwargs["drop_the_summary_token"]

    # video token ids (<video_token>)
    video_token_ids = torch.tensor([model_kwargs['video_token_id']], dtype=torch.long).to(input_ids.device)
    video_token_id_for_rope = int(video_token_ids.view(-1)[0].item())

    # spatial merge size
    spatial_merge_size = int(getattr(getattr(self.config, "vision_config", None), "spatial_merge_size", 1) or 1)

    # init tuples
    scores = () if (return_dict_in_generate and output_scores) else None
    raw_logits = () if (return_dict_in_generate and output_logits) else None
    decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
    cross_attentions = () if (return_dict_in_generate and output_attentions) else None
    decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

    if return_dict_in_generate and self.config.is_encoder_decoder:
        encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
        encoder_hidden_states = model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None

    batch_size, cur_len = input_ids.shape
    this_peer_finished = False
    unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)

    # HF init (decode loop uses it)
    model_kwargs = self._get_initial_cache_position(input_ids, model_kwargs)

    model_forward = self.__call__
    if isinstance(model_kwargs.get("past_key_values"), Cache):
        is_compileable = model_kwargs["past_key_values"].is_compileable and self._supports_static_cache
        if getattr(self, "hf_quantizer", None) is not None:
            is_compileable &= self.hf_quantizer.is_compileable
        is_compileable = is_compileable and not generation_config.disable_compile
        if is_compileable and (self.device.type == "cuda" or generation_config.compile_config._compile_all_devices):
            os.environ["TOKENIZERS_PARALLELISM"] = "0"
            model_forward = self.get_compiled_call(generation_config.compile_config)

    is_prefill = True

    while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
        model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)
        model_inputs.update({"output_attentions": output_attentions} if output_attentions else {})
        model_inputs.update({"output_hidden_states": output_hidden_states} if output_hidden_states else {})

        if is_prefill:
            full_input_ids = input_ids
            full_attention_mask = model_kwargs.get(
                "attention_mask",
                torch.ones_like(full_input_ids, dtype=torch.long, device=full_input_ids.device),
            )
            # valid-length and left-padding offsets per sample (pad_left=0 for right-pad/no-pad)
            seq_len_total = int(full_input_ids.size(1))
            pad_lefts = [max(0, seq_len_total - int(full_attention_mask[b].sum().item())) for b in range(batch_size)]
            if summary_token_ids is not None:
                stage_ranges, _, valid_lens, _ = _build_stage_ranges_by_summaries(
                    full_input_ids, full_attention_mask, summary_token_ids
                )
            else:
                stage_ranges, _, valid_lens, _ = _build_stage_ranges_by_summaries_for_timestamp(
                    full_input_ids, full_attention_mask
                )


            max_num_stages = max((len(r) for r in stage_ranges), default=0)

            # stage video counts by ORIGINAL chunks
            stage_video_counts: List[List[int]] = [] # [batch_size, max_num_stages] stage_video_counts[b] = [3423, 3423, ...]
            for b in range(batch_size):
                vb = []
                for (s, e) in stage_ranges[b]:
                    # (s,e) are in "valid-token coordinates" => map to absolute indices for left padding
                    s_abs = pad_lefts[b] + int(s)
                    e_abs = pad_lefts[b] + int(e)
                    seq_slice = full_input_ids[b, s_abs:e_abs]
                    vb.append(_count_video_tokens_1d(seq_slice, video_token_ids))
                stage_video_counts.append(vb)

            pv_full = model_kwargs.get("pixel_values_videos", None)
            vg_full = model_kwargs.get("video_grid_thw", None)
            spg_full = model_kwargs.get("second_per_grid_ts", None)

            # Pre-move multimodal inputs to GPU once (they may arrive on CPU from dataloader)
            _target_device = full_input_ids.device
            if isinstance(pv_full, torch.Tensor) and pv_full.device != _target_device:
                pv_full = pv_full.to(_target_device)
            if isinstance(vg_full, torch.Tensor) and vg_full.device != _target_device:
                vg_full = vg_full.to(_target_device)
            if isinstance(spg_full, torch.Tensor) and spg_full.device != _target_device:
                spg_full = spg_full.to(_target_device)

            total_video_counts = [sum(vb) for vb in stage_video_counts]
            pv_offsets = [0] * batch_size # pv_offsets[b] = [0, 3423, 6846, ...]
            acc = 0
            for b in range(batch_size):
                pv_offsets[b] = acc
                acc += total_video_counts[b]

            # ---- staged forward ----
            past: Cache = DynamicCache()  # requested: maintain a DynamicCache instance
            current_input_ids = torch.empty((batch_size, 0), dtype=torch.long, device=full_input_ids.device)
            current_attention_mask = torch.empty((batch_size, 0), dtype=torch.long, device=full_input_ids.device)

            consumed_video = [0] * batch_size

            # track ORIGINAL position space max (needed for staged continuity + final rope_deltas)
            max_pos_so_far = torch.full((batch_size,), -1, dtype=torch.long, device=full_input_ids.device)

            next_logits = None

            for stage_idx in range(max_num_stages):
                # build chunk (right-pad), but allow per-sample empty by chunk_attn=0
                chunk_list: List[torch.Tensor] = []
                chunk_lens: List[int] = []
                stage_counts_b = [0] * batch_size
                stage_starts_b = [0] * batch_size # for video 
                chunk_has_real = [False] * batch_size

                for b in range(batch_size):
                    if stage_idx < len(stage_ranges[b]):
                        s, e = stage_ranges[b][stage_idx]
                        s = max(0, min(int(s), valid_lens[b]))
                        e = max(0, min(int(e), valid_lens[b]))
                        if e > s:
                            s_abs = pad_lefts[b] + int(s)
                            e_abs = pad_lefts[b] + int(e)
                            chunk = full_input_ids[b, s_abs:e_abs]
                            chunk_list.append(chunk)
                            chunk_lens.append(int(chunk.numel()))
                            chunk_has_real[b] = True

                            cnt = int(stage_video_counts[b][stage_idx])
                            stage_counts_b[b] = cnt
                            stage_starts_b[b] = pv_offsets[b] + consumed_video[b]
                        else:
                            chunk = torch.tensor([pad_token_id], dtype=torch.long, device=full_input_ids.device)
                            chunk_list.append(chunk)
                            chunk_lens.append(1)
                            # no real tokens in this stage for this sample
                            chunk_has_real[b] = False
                            stage_counts_b[b] = 0
                            stage_starts_b[b] = pv_offsets[b] + consumed_video[b]
                    else:
                        chunk = torch.tensor([pad_token_id], dtype=torch.long, device=full_input_ids.device)
                        chunk_list.append(chunk)
                        chunk_lens.append(1)
                        # no stage for this sample (shorter than max_num_stages)
                        chunk_has_real[b] = False
                        stage_counts_b[b] = 0
                        stage_starts_b[b] = pv_offsets[b] + consumed_video[b]

                # advance consumed cursor
                for b in range(batch_size):
                    if stage_idx < len(stage_ranges[b]):
                        consumed_video[b] += stage_counts_b[b] 

                max_chunk_len = max(chunk_lens) if chunk_lens else 1
                chunk_padded = torch.full(
                    (batch_size, max_chunk_len),
                    pad_token_id,
                    dtype=torch.long,
                    device=full_input_ids.device,
                )
                chunk_attn = torch.zeros((batch_size, max_chunk_len), dtype=torch.long, device=full_input_ids.device)

                for b in range(batch_size):
                    Lb = int(chunk_lens[b])
                    # Left-pad chunk so the LAST column of attention_mask is always 1 for valid tokens.
                    # Qwen2.5-VL + flash_attention_2 forbids batched generation with padding_side='right'.
                    start = max_chunk_len - Lb
                    chunk_padded[b, start:] = chunk_list[b]
                    if chunk_has_real[b]:
                        chunk_attn[b, start:] = 1
                    else:
                        # If a sample is inactive for this stage, still set one "valid" token at the end to
                        # satisfy flash-attn's safety check, then drop it immediately during pruning.
                        chunk_attn[b, -1] = 1

                # attention_mask for forward: prefix + chunk
                prefix_len_tensor = int(current_attention_mask.shape[1])
                if prefix_len_tensor == 0:
                    attn_for_forward = chunk_attn
                else:
                    attn_for_forward = torch.cat([current_attention_mask, chunk_attn], dim=1)

                # stage mm slicing (active samples only)
                stage_mm_kwargs: Dict[str, Any] = {}
                pv_stage = None
                vg_stage = None
                spg_stage = None
                if isinstance(pv_full, torch.Tensor):
                    stage_starts_b_scaled = [int(x) * (spatial_merge_size**2) for x in stage_starts_b]
                    pv_stage = _slice_pixel_values_videos_flat_tokens(pv_full, stage_starts_b_scaled, stage_counts_b, spatial_merge_size)
                    if pv_stage is not None:
                        vg_stage = _make_stage_video_grid_thw_active(vg_full, stage_counts_b, spatial_merge_size)
                        # Ensure pixel_values_videos is on the correct GPU device (may come from CPU)
                        stage_mm_kwargs["pixel_values_videos"] = pv_stage.to(full_input_ids.device)
                        if vg_stage is not None:
                            stage_mm_kwargs["video_grid_thw"] = vg_stage.to(full_input_ids.device)
                        else:
                            raise ValueError("vg_stage is None; video_grid_thw missing/misaligned.")
                        if isinstance(spg_full, torch.Tensor):
                            # align second_per_grid_ts with active samples (count>0)
                            active_vals = []
                            for b in range(batch_size):
                                if int(stage_counts_b[b]) > 0:
                                    active_vals.append(spg_full[b])
                            if len(active_vals) > 0:
                                spg_stage = torch.stack(active_vals, dim=0).to(full_input_ids.device)
                                stage_mm_kwargs["second_per_grid_ts"] = spg_stage

                if "pixel_values_videos" not in stage_mm_kwargs:
                    stage_mm_kwargs.update(_build_dummy_pv_for_zero3(
                        self, spatial_merge_size, full_input_ids.device,
                        dtype=pv_full.dtype if isinstance(pv_full, torch.Tensor) else torch.bfloat16,
                    ))

                # build 3D position_ids for chunk, advanced by base offset
                base_offsets = (max_pos_so_far + 1).clamp_min(0)
                pos_ids_chunk, _ = _qwen25vl_get_rope_index_3d_chunk(
                    input_ids=chunk_padded,
                    attention_mask=chunk_attn,
                    video_grid_thw=vg_stage.to(full_input_ids.device) if isinstance(vg_stage, torch.Tensor) else None,
                    second_per_grid_ts=spg_stage if isinstance(spg_stage, torch.Tensor) else None,
                    video_token_id=video_token_id_for_rope,
                    spatial_merge_size=spatial_merge_size,
                    base_offsets=base_offsets,
                )

                # cache_position for chunk write (tensor positions, not RoPE positions)
                cache_position = torch.arange(
                    prefix_len_tensor, prefix_len_tensor + max_chunk_len, device=full_input_ids.device, dtype=torch.long
                )
                try:
                    outputs_stage = self(
                        input_ids=chunk_padded,
                        attention_mask=attn_for_forward,
                        past_key_values=past,
                        position_ids=pos_ids_chunk,
                        cache_position=cache_position,
                        use_cache=True,
                        return_dict=True,
                        **stage_mm_kwargs,
                    )
                except Exception as e:
                    print(f'Error in outputs_stage: {e}')
                    raise


                # capture next-token logits at end of FULL prompt
                if next_logits is None:
                    vocab_size = outputs_stage.logits.shape[-1]
                    next_logits = torch.empty(
                        (batch_size, vocab_size),
                        device=full_input_ids.device,
                        dtype=outputs_stage.logits.dtype,
                    )
                for b in range(batch_size):
                    if not chunk_has_real[b]:
                        continue
                    if stage_idx == (len(stage_ranges[b]) - 1):
                        # Chunks are LEFT-padded: valid tokens occupy the LAST
                        # chunk_lens[b] positions, so the final valid token is
                        # always at index (max_chunk_len - 1), NOT (chunk_lens[b] - 1).
                        next_logits[b] = outputs_stage.logits[b, max_chunk_len - 1, :]

                # update max_pos_so_far using chunk positions (ORIGINAL space)
                # NOTE: only update for samples that have real tokens in this stage;
                # inactive (dummy) samples would otherwise inflate max_pos_so_far,
                # causing rope_deltas to be too large and decode positions to jump,
                # which leads to garbled output for shorter videos in a batch.
                for b in range(batch_size):
                    if chunk_has_real[b] and chunk_attn[b].any():
                        # pos_ids_chunk: [3,B,Lq]
                        mx = int(pos_ids_chunk[0, b, chunk_attn[b].to(torch.bool)].max().item())
                        if mx > int(max_pos_so_far[b].item()):
                            max_pos_so_far[b] = mx

                # combined view for pruning (prefix+chunk) uses same tensor lengths as cache
                if prefix_len_tensor == 0:
                    combined_input_ids = chunk_padded
                    combined_attn = attn_for_forward
                else:
                    combined_input_ids = torch.cat([current_input_ids, chunk_padded], dim=1)
                    combined_attn = attn_for_forward

                # keep_mask = create_keep_mask_drop_between_visionstart_and_visionend(
                #     input_ids=combined_input_ids,
                #     attention_mask=combined_attn,
                #     vision_start_id=int(self.config.vision_start_token_id),
                #     vision_end_id=int(self.config.vision_end_token_id),
                # )
                if summary_token_ids is not None:
                    keep_mask = create_keep_mask_drop_between_visionstart_and_visionend(
                        input_ids=combined_input_ids,
                        attention_mask=combined_attn,
                        vision_start_id=int(self.config.vision_start_token_id),
                        summary_token_ids=summary_token_ids,
                        drop_the_summary_token=drop_the_summary_token,
                    )
                else:
                    keep_mask = create_keep_mask_drop_between_visionstart_and_visionend_for_timestamp(
                        input_ids=combined_input_ids,
                        attention_mask=combined_attn,
                        vision_start_id=int(self.config.vision_start_token_id),
                    )
                # Drop dummy tokens inserted for inactive samples so they don't affect cache/state.
                if not all(chunk_has_real):
                    for b in range(batch_size):
                        if not chunk_has_real[b]:
                            keep_mask[b, -max_chunk_len:] = False
                # prune cache + build new (left-padded) prompt for next stage
                past, current_attention_mask, current_input_ids = drop_positions_from_cache_variable_leftpad(
                    past,
                    keep_mask,
                    combined_input_ids,
                    pad_token_id,
                )

            # finalize prefill state
            model_kwargs["past_key_values"] = past
            model_kwargs["attention_mask"] = current_attention_mask
            input_ids = current_input_ids
            cur_len = input_ids.shape[1]


            # ---------------------------------hnx-start: update the max_length of the generation config---------------------------------
            if generation_config.max_new_tokens is not None:
                new_max_len = int(input_ids.size(1)) + int(generation_config.max_new_tokens)

                # 1) 更新 generation_config 里的 max_length（可选，但建议一起改）
                generation_config.max_length = new_max_len

                # 2) 更新 stopping_criteria 里的 MaxLengthCriteria
                for sc in stopping_criteria:
                    if isinstance(sc, MaxLengthCriteria):
                        sc.max_length = new_max_len
            #---------------------------------hnx-end---------------------------------


            # After pruning, prompt should have no <video_token> => drop mm inputs so decode doesn't re-consume
            _drop_mm_inputs_after_prefill(model_kwargs)

            # IMPORTANT: set rope_deltas so decode position_ids = cache_position + rope_deltas stays correct
            # (Qwen-style: max_pos+1 - padded_prompt_len)
            prompt_len_padded = int(input_ids.shape[1])
            rope_deltas = (max_pos_so_far + 1 - prompt_len_padded).view(batch_size, 1).to(dtype=torch.long, device=input_ids.device)
            # store under common keys (different forks use different names)
            model_kwargs["rope_deltas"] = rope_deltas
            if hasattr(self, "rope_deltas"):
                try:
                    self.rope_deltas = rope_deltas
                except Exception:
                    pass

            # reset cache_position for HF generate loop
            model_kwargs["cache_position"] = torch.arange(prompt_len_padded, device=input_ids.device, dtype=torch.long)
            # build outputs for first sampling step
            outputs = ModelOutput()
            outputs["past_key_values"] = past
            outputs["logits"] = next_logits.unsqueeze(1)

            model_kwargs.pop('video_token_id')
            model_kwargs.pop('summary_token_ids')
            model_kwargs.pop('drop_the_summary_token')
            is_prefill = False
        else:
            outputs = model_forward(**model_inputs, return_dict=True)

        # update model kwargs for generation
        model_kwargs = self._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder=self.config.is_encoder_decoder
        )
        if synced_gpus and this_peer_finished:
            continue

        # next token logits
        next_token_logits = outputs.logits[:, -1, :].clone().float().to(input_ids.device)
        next_token_scores = logits_processor(input_ids, next_token_logits)

        # store extras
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
                    (outputs.decoder_hidden_states,) if self.config.is_encoder_decoder else (outputs.hidden_states,)
                )

        # choose token
        if generation_config.do_sample:
            probs = nn.functional.softmax(next_token_scores, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            next_tokens = torch.argmax(next_token_scores, dim=-1)

        if has_eos_stopping_criteria:
            next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

        # append
        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        if streamer is not None:
            streamer.put(next_tokens.cpu())

        unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
        this_peer_finished = unfinished_sequences.max() == 0
        cur_len += 1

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


# 这个函数只在 expand_inputs_for_generation 中使用
def _get_image_nums_and_video_nums(
    self,
    input_ids: Optional[torch.LongTensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Get the number of images and videos for each sample to calculate the separation length of the sample tensor.
    These parameters are not passed through the processor to avoid unpredictable impacts from interface modifications.

    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            Indices of input sequence tokens in the vocabulary.

    Returns:
        image_nums (`torch.LongTensor` of shape `(batch_size, num_images_sample)`)
        video_nums (`torch.LongTensor` of shape `(batch_size, num_videos_sample)`)
    """
    image_token_id = self.config.image_token_id
    video_token_id = self.config.video_token_id
    vision_start_token_id = self.config.vision_start_token_id
    
    vision_start_mask = input_ids == vision_start_token_id
    vision_first_mask = torch.roll(vision_start_mask, shifts=1, dims=1)
    image_mask = input_ids == image_token_id
    video_mask = input_ids == video_token_id
    image_nums = torch.sum(vision_first_mask & image_mask, dim=1)
    video_nums = torch.sum(vision_first_mask & video_mask, dim=1)
    video_nums = torch.ones_like(video_nums) # 强制为1
    return image_nums, video_nums

def replace_sample():
    transformers.generation.utils.GenerationMixin._sample = _sample
    transformers.models.qwen2_5_vl.modeling_qwen2_5_vl.Qwen2_5_VLForConditionalGeneration._get_image_nums_and_video_nums = _get_image_nums_and_video_nums





