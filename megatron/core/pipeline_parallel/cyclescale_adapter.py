# Copyright (c) 2026, CycleScale Contributors. All rights reserved.

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn

from cyclescale.async_runtime import AsyncPipelineRuntime
from cyclescale.compiler import CompiledSchedule
from cyclescale.optimizer import CrossPPOptimizerSharder
from cyclescale.runtime import PipelineRuntime
from cyclescale.schedule import ExecutionPlan
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer


class MegatronLayerWrapper(nn.Module):
    """Thin wrapper adapting a Megatron-Core TransformerLayer to `(hidden) -> hidden`."""

    def __init__(
        self,
        layer: TransformerLayer,
        rotary_pos_emb: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        super().__init__()
        self.layer = layer
        self.rotary_pos_emb = rotary_pos_emb
        self.packed_seq_params = packed_seq_params

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out, _ = self.layer(
            hidden_states=hidden_states,
            attention_mask=None,
            rotary_pos_emb=self.rotary_pos_emb,
            packed_seq_params=self.packed_seq_params,
        )
        return out


class MegatronWGradController:
    """Bridges CycleScale B/W split actions to Megatron-Core's native `backward_dw()`."""

    def __init__(
        self,
        plan: Union[ExecutionPlan, CompiledSchedule],
        rank: int,
        local_layers: Dict[int, MegatronLayerWrapper],
    ):
        self._stage_layers: Dict[int, Tuple[int, ...]] = (
            {st.stage_id: st.layer_ids for st in plan.stages}
            if isinstance(plan, CompiledSchedule)
            else {n.node_id: n.layer_ids for n in plan.nodes}
        )
        self._rank = rank
        self._local_layers = local_layers
        self._pending: Deque[int] = deque()

    def set_delay(
        self, enabled: bool, node_id: int = -1, layer_ids: Tuple[int, ...] = ()
    ) -> None:
        if enabled and node_id >= 0:
            self._pending.append(node_id)

    def _run_layer_dw(self, wrapper: MegatronLayerWrapper) -> None:
        layer = wrapper.layer
        layer.self_attention.backward_dw()
        layer.mlp.backward_dw()

    def flush_one(self) -> None:
        if not self._pending:
            return
        node_id = self._pending.popleft()
        for lid in reversed(self._stage_layers[node_id]):
            self._run_layer_dw(self._local_layers[lid])

    def flush_coalesced(self, count: int, target_key: Tuple[int, ...] = ()) -> None:
        if not self._pending or count <= 0:
            return
        target_layers = target_key if target_key else self._stage_layers[self._pending[0]]
        remaining: Deque[int] = deque()
        taken = 0
        while self._pending:
            nid = self._pending.popleft()
            if taken < count and self._stage_layers[nid] == target_layers:
                for lid in reversed(self._stage_layers[nid]):
                    self._run_layer_dw(self._local_layers[lid])
                taken += 1
            else:
                remaining.append(nid)
        self._pending = remaining


def build_cyclescale_megatron_layers(
    plan: Union[ExecutionPlan, CompiledSchedule],
    rank: int,
    config: TransformerConfig,
    layer_spec: ModuleSpec,
    device: torch.device,
    rotary_pos_emb: Optional[torch.Tensor] = None,
    packed_seq_params: Optional[PackedSeqParams] = None,
) -> Dict[int, MegatronLayerWrapper]:
    """Instantiate Megatron-Core TransformerLayers only for physical layer_ids owned by `rank`."""
    rank_layers = plan.rank_layers[rank] if isinstance(plan, CompiledSchedule) else plan.placement.rank_layers[rank]
    local_layers: Dict[int, MegatronLayerWrapper] = {}
    for local_idx, lid in enumerate(rank_layers, start=1):
        layer = TransformerLayer(config=config, submodules=layer_spec.submodules, layer_number=local_idx)
        layer = layer.to(device=device, dtype=config.params_dtype)
        local_layers[lid] = MegatronLayerWrapper(
            layer=layer,
            rotary_pos_emb=rotary_pos_emb,
            packed_seq_params=packed_seq_params,
        )
    return local_layers


def build_cyclescale_megatron_runtime(
    plan: Union[ExecutionPlan, CompiledSchedule],
    rank: int,
    pp_group: dist.ProcessGroup,
    local_layers: Dict[int, MegatronLayerWrapper],
    tensor_shape: Tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    lr: float = 1e-4,
) -> Tuple[Union[PipelineRuntime, AsyncPipelineRuntime], CrossPPOptimizerSharder]:
    """Build paired CycleScale runtime (v1 or v2 async) and CrossPPOptimizerSharder for Megatron-Core."""
    def mse_loss(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.mse_loss(out.float(), target.float())

    if isinstance(plan, CompiledSchedule):
        wgrad_ctrl = MegatronWGradController(plan, rank, local_layers)
        runtime: Union[PipelineRuntime, AsyncPipelineRuntime] = AsyncPipelineRuntime(
            schedule=plan,
            rank=rank,
            pp_group=pp_group,
            local_layers=local_layers,
            tensor_shape=tensor_shape,
            dtype=dtype,
            device=device,
            wgrad_controller=wgrad_ctrl,
            loss_fn=mse_loss,
        )
        shards = plan.optimizer_shards
    else:
        use_dw = plan.schedule_name in ("cyclescale", "unrolled_dualpipev")
        wgrad_ctrl = MegatronWGradController(plan, rank, local_layers) if use_dw else None
        runtime = PipelineRuntime(
            plan=plan,
            rank=rank,
            pp_group=pp_group,
            local_layers=local_layers,
            tensor_shape=tensor_shape,
            dtype=dtype,
            device=device,
            wgrad_controller=wgrad_ctrl,
            loss_fn=mse_loss,
        )
        shards = plan.placement.optimizer_shards

    optimizer = CrossPPOptimizerSharder(
        rank=rank,
        pp_group=pp_group,
        local_layer_modules=local_layers,
        shards=shards,
        lr=lr,
    )
    return runtime, optimizer
