# Copyright (c) 2026, CycleScale Contributors. All rights reserved.

"""Loop-aware pipeline parallel schedule (Loop-PP) and folded sandwich layout for Megatron-Core.

Implements:
  1. The loop-aware 1F1B schedule and tick-synchronized non-blocking P2P action-stream
     execution model of Loop-PP (Xi et al., arXiv:2611.30581) on top of Megatron-Core's
     native forward_step / backward_step primitives (`schedule_mode="group_wave"`).
  2. Zero-duplication, head-tail-colocated, cut-minimal execution-weighted circular DP
     stage partitioning (`build_folded_sandwich_layout`) paired with alternating
     per-microbatch causal 1F1B scheduling (`schedule_mode="causal_1f1b"`), eliminating
     structural boundary-stage bubbles and unlocking p = 2 execution on sandwich partial-loop
     models over a single pipeline-parallel ProcessGroup.
"""

from __future__ import annotations

from collections import defaultdict
import contextlib
from dataclasses import dataclass
import heapq
from typing import Callable, Dict, Iterator, List, Literal, Optional, Sequence, Set, Tuple, Union

import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.pipeline_parallel.schedules import (
    backward_step,
    check_first_val_step,
    clear_embedding_activation_buffer,
    deallocate_output_tensor,
    finish_embedding_wgrad_compute,
    forward_step,
    get_model_config,
    get_model_type,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import get_attr_wrapped_model, nvtx_range_pop, nvtx_range_push

Phase = Literal["F", "B"]
ScheduleMode = Literal["group_wave", "causal_1f1b"]
SectionKind = Literal["pre", "core", "coda"]
OpKey = Tuple[Phase, int, int, int]  # (phase, stage, microbatch, slot)
ChannelKey = Tuple[int, int, Phase]  # (src_stage, dst_stage, phase)


@dataclass(frozen=True)
class LoopPPTransfer:
    """Single point-to-point activation or activation-gradient transfer."""

    transfer_id: int
    src_stage: int
    dst_stage: int
    phase: Phase
    microbatch: int
    src_slot: int
    dst_slot: int

    @property
    def channel(self) -> ChannelKey:
        """Directed phase-tagged communication edge."""
        return (self.src_stage, self.dst_stage, self.phase)


@dataclass(frozen=True)
class LoopPPStageOp:
    """Single forward or backward microbatch visit scheduled on one pipeline stage."""

    local_idx: int
    phase: Phase
    stage: int
    microbatch: int
    slot: int
    visit_idx: int
    is_first_visit: bool
    is_last_visit: bool
    nominal_start: float
    nominal_end: float
    recv_transfer: Optional[LoopPPTransfer]
    send_transfer: Optional[LoopPPTransfer]
    prefetch_by_prev_op: bool


@dataclass(frozen=True)
class LoopPPStageTickAction:
    """Compiled P2P and compute action bundle for one stage at one discrete schedule tick."""

    tick: int
    sync_sends: Tuple[LoopPPTransfer, ...]
    sync_recvs: Tuple[LoopPPTransfer, ...]
    async_sends: Tuple[LoopPPTransfer, ...]
    async_recvs: Tuple[LoopPPTransfer, ...]
    compute_op: Optional[LoopPPStageOp]


@dataclass(frozen=True)
class FoldedSandwichLayout:
    """Zero-duplication execution-weighted physical stage partition and visit slice map."""

    pp_size: int
    num_loops: int
    num_slots: int
    fold_head_tail: bool
    coda_on_stage0: int
    stage_layers: Tuple[Tuple[Tuple[SectionKind, int], ...], ...]
    stage_compute_visits: Tuple[int, ...]
    visit_chain: Tuple[Tuple[int, int], ...]
    visit_slices: Dict[Tuple[int, int], Tuple[int, int]]
    visit_weights: Dict[Tuple[int, int], float]


@dataclass(frozen=True)
class CompiledLoopPPSchedule:
    """Verified multi-stage Loop-PP execution schedule."""

    pp_size: int
    num_microbatches: int
    num_slots: int
    visit_chain: Tuple[Tuple[int, int], ...]
    stage_ops: Dict[int, Tuple[LoopPPStageOp, ...]]
    active_channels: Tuple[ChannelKey, ...]
    schedule_mode: ScheduleMode = "group_wave"
    max_inflight_microbatches: Optional[int] = None


def _partition_contiguous_min_max(weights: Sequence[float], k: int) -> List[Tuple[int, int]]:
    """Exact O(k * n^2) dynamic program partitioning `weights` into `k` contiguous ranges."""
    n = len(weights)
    if k <= 0 or n < k:
        raise ValueError(f"Expected 0 < k <= len(weights), got k={k}, len={n}")
    if k == 1:
        return [(0, n)]

    prefix = [0.0] * (n + 1)
    for i, w in enumerate(weights):
        prefix[i + 1] = prefix[i] + float(w)

    inf = float("inf")
    dp = [[inf] * (n + 1) for _ in range(k + 1)]
    split = [[0] * (n + 1) for _ in range(k + 1)]
    dp[0][0] = 0.0

    for parts in range(1, k + 1):
        for end in range(parts, n + 1):
            best_cost = inf
            best_prev = parts - 1
            for prev in range(parts - 1, end):
                seg = prefix[end] - prefix[prev]
                cost = max(dp[parts - 1][prev], seg)
                if cost < best_cost - 1e-12:
                    best_cost = cost
                    best_prev = prev
            dp[parts][end] = best_cost
            split[parts][end] = best_prev

    ranges_rev: List[Tuple[int, int]] = []
    cur = n
    for parts in range(k, 0, -1):
        prev = split[parts][cur]
        ranges_rev.append((prev, cur))
        cur = prev
    ranges_rev.reverse()
    return ranges_rev


def build_folded_sandwich_layout(
    pp_size: int,
    num_loops: int,
    prelude_layers: int,
    core_layers: int,
    coda_layers: int,
    fold_head_tail: bool = True,
    fixed_coda_on_stage0: Optional[int] = None,
) -> FoldedSandwichLayout:
    """Construct a zero-duplication execution-balanced stage layout for full-loop or sandwich LMs.

    When `fold_head_tail=True` and both prelude and coda are non-empty, searches circular
    contiguous cuts placing trailing coda layers `Coda[L_coda - c0 : L_coda]` together with
    leading prelude layers `Prelude[0 : ...]` on Stage 0 (co-locating token embeddings and
    output head/loss on Stage 0), minimizing lexicographically:
      1. Maximum per-stage total layer visits (`max_stage_compute`),
      2. Forward cross-stage P2P hop count (`len(visit_chain) - 1`),
      3. Variance of per-visit layer counts (`visit_size_variance`).
    """
    if pp_size < 1 or num_loops < 1 or core_layers < 1 or prelude_layers < 0 or coda_layers < 0:
        raise ValueError(
            f"Invalid layout args: pp={pp_size}, T={num_loops}, pre={prelude_layers}, "
            f"core={core_layers}, coda={coda_layers}"
        )

    pre: List[Tuple[SectionKind, int, int]] = [("pre", i, 1) for i in range(prelude_layers)]
    core: List[Tuple[SectionKind, int, int]] = [("core", i, num_loops) for i in range(core_layers)]
    coda: List[Tuple[SectionKind, int, int]] = [("coda", i, 1) for i in range(coda_layers)]

    candidates: List[Tuple[int, List[Tuple[SectionKind, int, int]]]] = []
    if not fold_head_tail or prelude_layers == 0 or coda_layers == 0:
        candidates.append((0, pre + core + coda))
    elif fixed_coda_on_stage0 is not None:
        if not (1 <= fixed_coda_on_stage0 <= coda_layers):
            raise ValueError(
                f"fixed_coda_on_stage0={fixed_coda_on_stage0} out of [1, {coda_layers}]"
            )
        c0 = fixed_coda_on_stage0
        candidates.append((c0, coda[coda_layers - c0 :] + pre + core + coda[: coda_layers - c0]))
    else:
        for c0 in range(1, coda_layers + 1):
            candidates.append(
                (c0, coda[coda_layers - c0 :] + pre + core + coda[: coda_layers - c0])
            )

    sec_rank: Dict[SectionKind, int] = {"pre": 0, "core": 1, "coda": 2}
    exec_steps: List[Tuple[SectionKind, int]] = (
        [("pre", i) for i in range(prelude_layers)]
        + [("core", i) for _ in range(num_loops) for i in range(core_layers)]
        + [("coda", i) for i in range(coda_layers)]
    )

    best_key: Optional[Tuple[float, int, float]] = None
    best_layout: Optional[FoldedSandwichLayout] = None

    for c0, items in candidates:
        ranges = _partition_contiguous_min_max([float(x[2]) for x in items], pp_size)
        if c0 > 0 and ranges[0][1] <= c0:
            # Stage 0 slice did not reach Prelude[0]; skip to preserve head-tail co-location.
            continue

        stage_phys: List[List[Tuple[SectionKind, int, int]]] = []
        owner: Dict[Tuple[SectionKind, int], int] = {}
        local_idx: Dict[Tuple[SectionKind, int], int] = {}
        for s, (start, end) in enumerate(ranges):
            canon = sorted(items[start:end], key=lambda x: (sec_rank[x[0]], x[1]))
            stage_phys.append(canon)
            for idx_in_stage, (kind, orig_i, _mult) in enumerate(canon):
                owner[(kind, orig_i)] = s
                local_idx[(kind, orig_i)] = idx_in_stage

        raw_visits: List[Tuple[int, List[Tuple[SectionKind, int]]]] = []
        for step in exec_steps:
            s = owner[step]
            if raw_visits and raw_visits[-1][0] == s:
                raw_visits[-1][1].append(step)
            else:
                raw_visits.append((s, [step]))

        slot_counts = [0] * pp_size
        visit_chain: List[Tuple[int, int]] = []
        visit_slices: Dict[Tuple[int, int], Tuple[int, int]] = {}
        visit_weights: Dict[Tuple[int, int], float] = {}
        contiguous_ok = True
        for s, step_list in raw_visits:
            sl = slot_counts[s]
            slot_counts[s] += 1
            locs = [local_idx[st] for st in step_list]
            if locs != list(range(locs[0], locs[0] + len(locs))):
                contiguous_ok = False
                break
            pair = (s, sl)
            visit_chain.append(pair)
            visit_slices[pair] = (locs[0], locs[-1] + 1)
            visit_weights[pair] = float(len(step_list))
        if not contiguous_ok:
            continue

        stage_loads = tuple(sum(x[2] for x in stage_phys[s]) for s in range(pp_size))
        max_load = float(max(stage_loads))
        hops = len(visit_chain) - 1
        mean_v = sum(visit_weights.values()) / float(len(visit_weights))
        var_v = sum((w - mean_v) ** 2 for w in visit_weights.values()) / float(len(visit_weights))
        score_key = (round(max_load, 6), hops, round(var_v, 6))
        if best_key is None or score_key < best_key:
            best_key = score_key
            best_layout = FoldedSandwichLayout(
                pp_size=pp_size,
                num_loops=num_loops,
                num_slots=max(slot_counts),
                fold_head_tail=(c0 > 0),
                coda_on_stage0=c0,
                stage_layers=tuple(
                    tuple((kind, orig_i) for (kind, orig_i, _m) in stage_phys[s])
                    for s in range(pp_size)
                ),
                stage_compute_visits=stage_loads,
                visit_chain=tuple(visit_chain),
                visit_slices=visit_slices,
                visit_weights=visit_weights,
            )

    if best_layout is None:
        raise RuntimeError(
            f"No valid head-tail-colocated contiguous layout found for pp={pp_size}, "
            f"T={num_loops}, pre={prelude_layers}, core={core_layers}, coda={coda_layers}"
        )
    return best_layout


def build_loop_visit_chain(
    pp_size: int,
    num_loops: int,
    prelude_stages: int = 0,
    coda_stages: int = 0,
) -> Tuple[int, Tuple[Tuple[int, int], ...]]:
    """Construct canonical (stage, slot) visit chain for full-loop or sandwich Loop-PP."""
    core_stages = pp_size - prelude_stages - coda_stages
    if prelude_stages < 0 or coda_stages < 0 or core_stages <= 0:
        raise ValueError(
            f"Invalid stage split: pp_size={pp_size}, prelude={prelude_stages}, coda={coda_stages}"
        )
    if num_loops < 1:
        raise ValueError(f"num_loops must be >= 1, got {num_loops}")

    chain: List[Tuple[int, int]] = []
    for s in range(prelude_stages):
        chain.append((s, 0))
    for slot in range(num_loops):
        for s in range(prelude_stages, prelude_stages + core_stages):
            chain.append((s, slot))
    last_slot = num_loops - 1
    for s in range(prelude_stages + core_stages, pp_size):
        chain.append((s, last_slot))
    return num_loops, tuple(chain)


def _synthesize_alternating_causal_1f1b(
    pp_size: int,
    num_microbatches: int,
    chain: Tuple[Tuple[int, int], ...],
    op_weight_fn: Callable[[int, int], float],
    max_inflight_microbatches: int,
) -> Dict[int, List[OpKey]]:
    """Synthesize per-stage alternating 1F1B op sequences preserving untagged (src, dst) FIFO."""
    num_visits = len(chain)
    comp_free = [0.0] * pp_size
    f_arr: Dict[Tuple[int, int], Tuple[float, Optional[Tuple[int, int, int]]]] = {
        (mb, 0): (0.0, None) for mb in range(num_microbatches)
    }
    b_arr: Dict[Tuple[int, int], Tuple[float, Optional[Tuple[int, int, int]]]] = {}
    f_end: Dict[Tuple[int, int], float] = {}
    b_end: Dict[Tuple[int, int], float] = {}
    pair_send: Dict[Tuple[int, int], int] = defaultdict(int)
    pair_recv: Dict[Tuple[int, int], int] = defaultdict(int)
    seqs: Dict[int, List[OpKey]] = {s: [] for s in range(pp_size)}
    last_phase: Dict[int, Phase] = {s: "B" for s in range(pp_size)}
    inflight = 0
    done = 0
    total_ops = 2 * num_microbatches * num_visits

    while done < total_ops:
        best: Optional[
            Tuple[
                Tuple[float, int, int],
                int,
                Tuple[float, Phase, int, int, Optional[Tuple[int, int, int]]],
            ]
        ] = None
        for s in range(pp_size):
            t_s = comp_free[s]
            cands: List[Tuple[float, Phase, int, int, Optional[Tuple[int, int, int]]]] = []
            for mb in range(num_microbatches):
                for vi in range(num_visits - 1, -1, -1):
                    if chain[vi][0] != s:
                        continue
                    if (mb, vi) in f_end and (mb, vi) not in b_end:
                        if vi == num_visits - 1:
                            cands.append((max(t_s, f_end[(mb, vi)]), "B", mb, vi, None))
                        elif (mb, vi) in b_arr:
                            at, tok = b_arr[(mb, vi)]
                            if tok is None or pair_recv[(tok[0], tok[1])] == tok[2]:
                                cands.append((max(t_s, f_end[(mb, vi)], at), "B", mb, vi, tok))
                    if (mb, vi) not in f_end and (mb, vi) in f_arr:
                        at, tok = f_arr[(mb, vi)]
                        if tok is not None and pair_recv[(tok[0], tok[1])] != tok[2]:
                            continue
                        if vi == 0 and inflight >= max_inflight_microbatches:
                            continue
                        cands.append((max(t_s, at), "F", mb, vi, tok))
            if not cands:
                continue

            want_ph: Phase = "F" if last_phase[s] == "B" else "B"

            def _cand_key(
                c: Tuple[float, Phase, int, int, Optional[Tuple[int, int, int]]],
                _t_s: float = t_s,
                _want: Phase = want_ph,
            ) -> Tuple[int, float, int, int, int, int]:
                tm, ph, mb, vi, _tok = c
                is_ready = 0 if tm <= _t_s + 1e-6 else 1
                et_key = 0.0 if is_ready == 0 else tm
                p_cls = 0 if ph == _want else 1
                sub = (-vi if vi > 0 else 100) if ph == "F" else 0
                return (is_ready, et_key, p_cls, sub, mb, -vi)

            pick = min(cands, key=_cand_key)
            b_key = (pick[0], 0 if pick[1] == want_ph else 1, s)
            if best is None or b_key < best[0]:
                best = (b_key, s, pick)

        if best is None:
            raise RuntimeError(
                f"Causal 1F1B synthesizer stalled at {done} / {total_ops} ops "
                f"(max_inflight={max_inflight_microbatches})"
            )

        _, s, (st, ph, mb, vi, tok) = best
        if tok is not None:
            pair_recv[(tok[0], tok[1])] += 1
        slot = chain[vi][1]
        dur = float(op_weight_fn(s, slot)) * (1.0 if ph == "F" else 2.0)
        et = st + dur
        comp_free[s] = et
        last_phase[s] = ph
        seqs[s].append((ph, s, mb, slot))
        done += 1

        if ph == "F":
            f_end[(mb, vi)] = et
            if vi == 0:
                inflight += 1
            if vi + 1 < num_visits:
                ns = chain[vi + 1][0]
                if ns == s:
                    f_arr[(mb, vi + 1)] = (et, None)
                else:
                    tk = pair_send[(s, ns)]
                    pair_send[(s, ns)] += 1
                    f_arr[(mb, vi + 1)] = (et, (s, ns, tk))
        else:
            b_end[(mb, vi)] = et
            if vi == 0:
                inflight -= 1
            if vi > 0:
                ps = chain[vi - 1][0]
                if ps == s:
                    b_arr[(mb, vi - 1)] = (et, None)
                else:
                    tk = pair_send[(s, ps)]
                    pair_send[(s, ps)] += 1
                    b_arr[(mb, vi - 1)] = (et, (s, ps, tk))

    return seqs


def compile_loop_pp_schedule(
    pp_size: int,
    num_microbatches: int,
    num_slots: int,
    visit_chain: Sequence[Tuple[int, int]],
    stage_weights: Optional[Dict[int, float]] = None,
    visit_weights: Optional[Dict[Tuple[int, int], float]] = None,
    schedule_mode: ScheduleMode = "group_wave",
    max_inflight_microbatches: Optional[int] = None,
) -> CompiledLoopPPSchedule:
    """Compile and statically verify a Loop-PP schedule for a given visit_chain."""
    chain = tuple(visit_chain)
    if not chain:
        raise ValueError("visit_chain must be non-empty")
    if len(set(chain)) != len(chain):
        raise ValueError(f"Each (stage, slot) pair in visit_chain must be unique, got {chain}")

    weights_by_stage = stage_weights or {s: 1.0 for s in range(pp_size)}

    def _op_weight(s: int, slot: int) -> float:
        if visit_weights is not None and (s, slot) in visit_weights:
            return float(visit_weights[(s, slot)])
        return float(weights_by_stage.get(s, 1.0))

    active_slots: Dict[int, Set[int]] = {s: set() for s in range(pp_size)}
    for stage, slot in chain:
        active_slots[stage].add(slot)

    eff_inflight: Optional[int] = None
    if schedule_mode == "group_wave":
        if num_slots > 1 and num_microbatches % pp_size != 0:
            raise ValueError(
                f"Loop-PP group_wave requires num_microbatches ({num_microbatches}) to be "
                f"divisible by pp_size ({pp_size}) when num_slots ({num_slots}) > 1."
            )
        if num_slots == 1:
            fwd_slots = [(m, 0) for m in range(num_microbatches)]
            bwd_slots = [(m, 0) for m in range(num_microbatches)]
        else:
            num_groups = num_microbatches // pp_size
            fwd_slots = [
                (g * pp_size + off, c)
                for g in range(num_groups)
                for c in range(num_slots)
                for off in range(pp_size)
            ]
            bwd_slots = [
                (g * pp_size + off, c)
                for g in range(num_groups)
                for c in reversed(range(num_slots))
                for off in range(pp_size)
            ]

        native: Dict[int, List[OpKey]] = {}
        total = num_microbatches * num_slots
        for stage in range(pp_size):
            if num_slots == 1:
                warmup = min(pp_size - stage - 1, total)
            else:
                warmup = min((pp_size - stage - 1) * 2 + (num_slots - 1) * pp_size, total)
            steady = total - warmup
            seq: List[OpKey] = []
            fi = 0
            bi = 0
            for _ in range(warmup):
                mb, slot = fwd_slots[fi]
                seq.append(("F", stage, mb, slot))
                fi += 1
            for _ in range(steady):
                mb_f, slot_f = fwd_slots[fi]
                seq.append(("F", stage, mb_f, slot_f))
                fi += 1
                mb_b, slot_b = bwd_slots[bi]
                seq.append(("B", stage, mb_b, slot_b))
                bi += 1
            for _ in range(warmup):
                mb, slot = bwd_slots[bi]
                seq.append(("B", stage, mb, slot))
                bi += 1
            native[stage] = [op for op in seq if op[3] in active_slots[stage]]
    elif schedule_mode == "causal_1f1b":
        eff_inflight = (
            int(max_inflight_microbatches)
            if max_inflight_microbatches is not None
            else len(chain)
        )
        if eff_inflight < 1:
            raise ValueError(f"max_inflight_microbatches must be >= 1, got {eff_inflight}")
        native = _synthesize_alternating_causal_1f1b(
            pp_size=pp_size,
            num_microbatches=num_microbatches,
            chain=chain,
            op_weight_fn=_op_weight,
            max_inflight_microbatches=eff_inflight,
        )
    else:
        raise ValueError(f"Unsupported schedule_mode={schedule_mode!r}")

    # Verify per-(stage, slot) forward microbatch sequence is strictly 0 .. num_microbatches-1
    expected_mbs = list(range(num_microbatches))
    for s, sl in chain:
        f_mbs = [op[2] for op in native[s] if op[0] == "F" and op[3] == sl]
        if f_mbs != expected_mbs:
            raise RuntimeError(
                f"Non-sequential forward microbatch order on stage={s}, slot={sl}: {f_mbs[:10]}"
            )

    # Step 2: Priority Kahn topological sort to verify global DAG acyclicity
    all_ops: List[OpKey] = []
    r_nat: Dict[OpKey, int] = {}
    dag_edges: Set[Tuple[OpKey, OpKey]] = set()
    for stage in range(pp_size):
        seq = native[stage]
        for idx, op in enumerate(seq):
            all_ops.append(op)
            r_nat[op] = idx
            if idx > 0:
                dag_edges.add((seq[idx - 1], op))
    for mb in range(num_microbatches):
        for (s1, c1), (s2, c2) in zip(chain[:-1], chain[1:]):
            dag_edges.add((("F", s1, mb, c1), ("F", s2, mb, c2)))
            dag_edges.add((("B", s2, mb, c2), ("B", s1, mb, c1)))
        for s, c in chain:
            dag_edges.add((("F", s, mb, c), ("B", s, mb, c)))

    indeg = {op: 0 for op in all_ops}
    adj: Dict[OpKey, List[OpKey]] = {op: [] for op in all_ops}
    for u, w in dag_edges:
        adj[u].append(w)
        indeg[w] += 1

    heap: List[Tuple[int, int, int, int, int, OpKey]] = []
    for op in all_ops:
        if indeg[op] == 0:
            ph, s, mb, c = op
            heapq.heappush(heap, (r_nat[op], 0 if ph == "F" else 1, mb, c, s, op))

    topo_count = 0
    while heap:
        *_, u = heapq.heappop(heap)
        topo_count += 1
        for w in adj[u]:
            indeg[w] -= 1
            if indeg[w] == 0:
                ph, s, mb, c = w
                heapq.heappush(heap, (r_nat[w], 0 if ph == "F" else 1, mb, c, s, w))
    if topo_count != len(all_ops):
        raise RuntimeError(f"Cycle detected in Loop-PP DAG ({topo_count} / {len(all_ops)} ops)")

    # Step 3: Build P2P transfers & verify strict FIFO matching per (src, dst, phase) channel
    visit_idx_map = {pair: i for i, pair in enumerate(chain)}
    first_pair = chain[0]
    last_pair = chain[-1]
    next_f = {chain[i]: chain[i + 1] for i in range(len(chain) - 1)}
    next_b = {chain[i + 1]: chain[i] for i in range(len(chain) - 1)}

    tid = 0
    send_map: Dict[OpKey, LoopPPTransfer] = {}
    recv_map: Dict[OpKey, LoopPPTransfer] = {}
    sends_per_channel: Dict[ChannelKey, List[int]] = {}
    recvs_per_channel: Dict[ChannelKey, List[int]] = {}

    for s in range(pp_size):
        for op in native[s]:
            ph, _, mb, c = op
            nxt = next_f.get((s, c)) if ph == "F" else next_b.get((s, c))
            if nxt is not None and nxt[0] != s:
                dst_op: OpKey = (ph, nxt[0], mb, nxt[1])
                tr = LoopPPTransfer(
                    transfer_id=tid,
                    src_stage=s,
                    dst_stage=nxt[0],
                    phase=ph,
                    microbatch=mb,
                    src_slot=c,
                    dst_slot=nxt[1],
                )
                tid += 1
                send_map[op] = tr
                recv_map[dst_op] = tr
                sends_per_channel.setdefault(tr.channel, []).append(tr.transfer_id)

    for s in range(pp_size):
        for op in native[s]:
            tr = recv_map.get(op)
            if tr is not None:
                recvs_per_channel.setdefault(tr.channel, []).append(tr.transfer_id)

    for channel, send_ids in sends_per_channel.items():
        recv_ids = recvs_per_channel.get(channel, [])
        if send_ids != recv_ids:
            raise RuntimeError(
                f"Non-FIFO P2P ordering on channel {channel}: sends={send_ids[:8]} vs recvs={recv_ids[:8]}"
            )

    # Step 4: Nominal ideal timeline simulation for causal P2P action-stream scheduling
    nom_start: Dict[OpKey, float] = {}
    nom_end: Dict[OpKey, float] = {}
    stage_clock = {s: 0.0 for s in range(pp_size)}
    ptrs = {s: 0 for s in range(pp_size)}
    done = 0
    while done < len(all_ops):
        progressed = False
        for s in range(pp_size):
            idx = ptrs[s]
            if idx >= len(native[s]):
                continue
            op = native[s][idx]
            ph, _, mb, c = op
            dep_ready = 0.0
            tr_in = recv_map.get(op)
            if tr_in is not None:
                prod_op: OpKey = (ph, tr_in.src_stage, mb, tr_in.src_slot)
                if prod_op not in nom_end:
                    continue
                dep_ready = max(dep_ready, nom_end[prod_op])
            if ph == "B":
                fwd_op: OpKey = ("F", s, mb, c)
                if fwd_op not in nom_end:
                    continue
                dep_ready = max(dep_ready, nom_end[fwd_op])
            st = max(stage_clock[s], dep_ready)
            dur = _op_weight(s, c) * (1.0 if ph == "F" else 2.0)
            nom_start[op] = st
            nom_end[op] = st + dur
            stage_clock[s] = st + dur
            ptrs[s] += 1
            done += 1
            progressed = True
        if not progressed:
            raise RuntimeError("Nominal Loop-PP timeline simulation stalled unexpectedly")

    stage_ops: Dict[int, Tuple[LoopPPStageOp, ...]] = {}
    for s in range(pp_size):
        seq = native[s]
        compiled_seq: List[LoopPPStageOp] = []
        for idx, op in enumerate(seq):
            ph, _, mb, c = op
            tr_in = recv_map.get(op)
            prefetch = False
            if idx > 0 and tr_in is not None:
                prev_op = seq[idx - 1]
                prod_op = (ph, tr_in.src_stage, mb, tr_in.src_slot)
                prefetch = nom_start[prod_op] < nom_end[prev_op]
            compiled_seq.append(
                LoopPPStageOp(
                    local_idx=idx,
                    phase=ph,
                    stage=s,
                    microbatch=mb,
                    slot=c,
                    visit_idx=visit_idx_map[(s, c)],
                    is_first_visit=((s, c) == first_pair),
                    is_last_visit=((s, c) == last_pair),
                    nominal_start=nom_start[op],
                    nominal_end=nom_end[op],
                    recv_transfer=tr_in,
                    send_transfer=send_map.get(op),
                    prefetch_by_prev_op=prefetch,
                )
            )
        stage_ops[s] = tuple(compiled_seq)

    compiled = CompiledLoopPPSchedule(
        pp_size=pp_size,
        num_microbatches=num_microbatches,
        num_slots=num_slots,
        visit_chain=chain,
        stage_ops=stage_ops,
        active_channels=tuple(sorted(sends_per_channel.keys())),
        schedule_mode=schedule_mode,
        max_inflight_microbatches=eff_inflight,
    )
    # Statically verify untagged (src_stage, dst_stage) chronological posting order
    _verify_untagged_tick_fifo(compiled)
    return compiled


def _verify_untagged_tick_fifo(schedule: CompiledLoopPPSchedule) -> None:
    """Verify untagged (src_stage, dst_stage) P2P posting order matches under sync & prefetch."""
    p = schedule.pp_size
    for prefetch in (False, True):
        per_stage = {
            s: _build_stage_tick_actions(
                schedule=schedule, stage=s, forward_only=False, allow_p2p_prefetch=prefetch
            )
            for s in range(p)
        }
        sends_pair: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        recvs_pair: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for s in range(p):
            for act in per_stage[s]:
                for tr in act.sync_sends + act.async_sends:
                    sends_pair[(tr.src_stage, tr.dst_stage)].append(tr.transfer_id)
                for tr in act.sync_recvs + act.async_recvs:
                    recvs_pair[(tr.src_stage, tr.dst_stage)].append(tr.transfer_id)
        for pair, s_ids in sends_pair.items():
            r_ids = recvs_pair[pair]
            if s_ids != r_ids:
                raise RuntimeError(
                    f"Untagged P2P FIFO mismatch on pair {pair} (prefetch={prefetch}): "
                    f"sends={s_ids[:8]} vs recvs={r_ids[:8]}"
                )


def _build_stage_tick_actions(
    schedule: CompiledLoopPPSchedule,
    stage: int,
    forward_only: bool,
    allow_p2p_prefetch: bool,
) -> Tuple[LoopPPStageTickAction, ...]:
    """Compile causal dual-stream (compute + single-pp_group batch_isend_irecv) tick actions."""
    p = schedule.pp_size
    filtered_ops = {
        s: tuple(op for op in schedule.stage_ops[s] if (not forward_only or op.phase == "F"))
        for s in range(p)
    }
    times = sorted(
        {round(op.nominal_start, 6) for s in range(p) for op in filtered_ops[s]}
        | {round(op.nominal_end, 6) for s in range(p) for op in filtered_ops[s]}
    )
    if not times:
        return ()

    t2k = {tm: idx for idx, tm in enumerate(times)}
    num_ticks = len(times) - 1
    prod_et: Dict[int, Tuple[int, LoopPPTransfer]] = {}
    cons_st: Dict[int, Tuple[int, LoopPPTransfer]] = {}
    op_start: Dict[int, Dict[int, LoopPPStageOp]] = {s: {} for s in range(p)}
    mid_op: Dict[int, Set[int]] = {s: set() for s in range(p)}

    for s in range(p):
        for op in filtered_ops[s]:
            st = t2k[round(op.nominal_start, 6)]
            et = t2k[round(op.nominal_end, 6)]
            op_start[s][st] = op
            for tk in range(st + 1, et):
                mid_op[s].add(tk)
            if op.send_transfer is not None and (not forward_only or op.send_transfer.phase == "F"):
                prod_et[op.send_transfer.transfer_id] = (et, op.send_transfer)
            if op.recv_transfer is not None and (not forward_only or op.recv_transfer.phase == "F"):
                cons_st[op.recv_transfer.transfer_id] = (st, op.recv_transfer)

    sync_sends: Dict[int, List[LoopPPTransfer]] = {tk: [] for tk in range(num_ticks + 1)}
    sync_recvs: Dict[int, List[LoopPPTransfer]] = {tk: [] for tk in range(num_ticks + 1)}
    async_sends: Dict[int, List[LoopPPTransfer]] = {tk: [] for tk in range(num_ticks + 1)}
    async_recvs: Dict[int, List[LoopPPTransfer]] = {tk: [] for tk in range(num_ticks + 1)}

    for tid in sorted(prod_et):
        et, tr = prod_et[tid]
        st, _ = cons_st[tid]
        rtk = et
        while rtk in mid_op[tr.dst_stage]:
            rtk -= 1
        if et == st or (not allow_p2p_prefetch and rtk == et):
            if tr.src_stage == stage:
                sync_sends[et].append(tr)
            if tr.dst_stage == stage:
                sync_recvs[et].append(tr)
        else:
            if tr.src_stage == stage:
                async_sends[et].append(tr)
            if tr.dst_stage == stage:
                async_recvs[rtk].append(tr)

    actions: List[LoopPPStageTickAction] = []
    for tk in range(num_ticks + 1):
        if tk in mid_op[stage]:
            continue
        ss = tuple(sync_sends[tk])
        sr = tuple(sync_recvs[tk])
        as_s = tuple(async_sends[tk])
        as_r = tuple(async_recvs[tk])
        cop = op_start[stage].get(tk)
        if ss or sr or as_s or as_r or cop is not None:
            actions.append(
                LoopPPStageTickAction(
                    tick=tk,
                    sync_sends=ss,
                    sync_recvs=sr,
                    async_sends=as_s,
                    async_recvs=as_r,
                    compute_op=cop,
                )
            )
    return tuple(actions)


class LoopPPChannelCommunicator:
    """Single-pp_group batch_isend_irecv P2P communicator for Loop-PP topologies."""

    def __init__(
        self,
        pp_group: dist.ProcessGroup,
        stage_to_global_rank: Dict[int, int],
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.pp_group = pp_group
        self.pp_size = pp_group.size()
        self.pp_rank = pp_group.rank()
        self.stage_to_global_rank = dict(stage_to_global_rank)
        self.dtype = dtype
        self.device = device

    @classmethod
    def from_rank_grid(
        cls,
        pp_group: dist.ProcessGroup,
        rank_grid: Sequence[Sequence[int]],
        active_channels: Sequence[ChannelKey],
        dtype: torch.dtype,
        device: torch.device,
    ) -> "LoopPPChannelCommunicator":
        """Map stage indices to global ranks and pre-warm directed P2P edges on pp_group."""
        my_rank = dist.get_rank()
        my_stage_map: Dict[int, int] = {}
        for pp_ranks in rank_grid:
            if my_rank in pp_ranks:
                my_stage_map = {stage: r for stage, r in enumerate(pp_ranks)}
                break
        if not my_stage_map:
            raise ValueError(f"Rank {my_rank} not found in rank_grid {rank_grid}")

        my_stage = pp_group.rank()
        unique_edges = sorted({(src_s, dst_s) for (src_s, dst_s, _ph) in active_channels})
        send_dummy = torch.zeros((1,), dtype=dtype, device=device)
        recv_dummies: List[torch.Tensor] = []
        warmup_ops: List[dist.P2POp] = []
        for src_s, dst_s in unique_edges:
            if src_s == my_stage:
                warmup_ops.append(
                    dist.P2POp(dist.isend, send_dummy, my_stage_map[dst_s], pp_group)
                )
            elif dst_s == my_stage:
                rb = torch.empty((1,), dtype=dtype, device=device)
                recv_dummies.append(rb)
                warmup_ops.append(
                    dist.P2POp(dist.irecv, rb, my_stage_map[src_s], pp_group)
                )
        if warmup_ops:
            for req in dist.batch_isend_irecv(warmup_ops):
                req.wait()

        torch.cuda.synchronize(device)
        dist.barrier()
        return cls(
            pp_group=pp_group,
            stage_to_global_rank=my_stage_map,
            dtype=dtype,
            device=device,
        )


def forward_backward_pipelining_loop_pp(
    *,
    forward_step_func: Callable,
    data_iterator: Union[Iterator, List[Iterator], None],
    model: Union[torch.nn.Module, List[torch.nn.Module]],
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    schedule: CompiledLoopPPSchedule,
    channel_communicator: LoopPPChannelCommunicator,
    decoder_seq_length: Optional[int] = None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step: Optional[bool] = None,
    is_first_fwd_bwd_per_step: bool = True,
    p2p_communicator: Optional[P2PCommunicator] = None,
    pg_collection: Optional[ProcessGroupCollection] = None,
    allow_p2p_prefetch: bool = True,
    op_hook: Optional[Callable[[str, LoopPPStageOp], None]] = None,
):
    """Execute one training or evaluation step under the Loop-PP pipeline schedule."""
    shared_module = model[0] if isinstance(model, list) else model
    config = get_model_config(shared_module)

    if p2p_communicator is None and pg_collection is None:
        p2p_communicator = P2PCommunicator(
            pp_group=parallel_state.get_pipeline_model_parallel_group(), config=config
        )
        tp_size = parallel_state.get_tensor_model_parallel_world_size()
        cp_size = parallel_state.get_context_parallel_world_size()
        tp_group = parallel_state.get_tensor_model_parallel_group()
    elif p2p_communicator is not None and pg_collection is not None:
        _ = get_model_type(shared_module)
        tp_group = pg_collection.tp
        cp_group = pg_collection.cp
        tp_size = tp_group.size()
        cp_size = cp_group.size()
    else:
        raise ValueError("Provide both p2p_communicator and pg_collection, or neither.")

    effective_seq_len = (
        decoder_seq_length if decoder_seq_length is not None else seq_length
    ) // cp_size
    if config.sequence_parallel:
        effective_seq_len = effective_seq_len // tp_size
    tensor_shape = (effective_seq_len, micro_batch_size, config.hidden_size)

    stage = channel_communicator.pp_rank
    pp_group = channel_communicator.pp_group
    stage_to_global = channel_communicator.stage_to_global_rank
    device = channel_communicator.device
    dtype = channel_communicator.dtype

    tick_actions = _build_stage_tick_actions(
        schedule=schedule,
        stage=stage,
        forward_only=forward_only,
        allow_p2p_prefetch=allow_p2p_prefetch,
    )

    last_stage_idx = schedule.visit_chain[-1][0]
    if config.finalize_model_grads_func is not None and not forward_only:
        embedding_module = clear_embedding_activation_buffer(
            config, [shared_module], stage == last_stage_idx
        )

    no_sync_func = config.no_sync_func
    if isinstance(no_sync_func, list):
        no_sync_func = no_sync_func[0]
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext

    forward_data_store: List = []
    saved_io: Dict[Tuple[int, int], Tuple[Optional[torch.Tensor], torch.Tensor]] = {}
    out_box: Dict[int, torch.Tensor] = {}
    recv_box: Dict[int, torch.Tensor] = {}
    recv_reqs: Dict[int, List[dist.Work]] = {}
    pending_sends: List[Tuple[List[dist.Work], List[torch.Tensor]]] = []
    seen_slots: Set[int] = set()

    def _prune_completed_sends() -> None:
        if pending_sends:
            pending_sends[:] = [
                (reqs, bufs)
                for (reqs, bufs) in pending_sends
                if not all(r.is_completed() for r in reqs)
            ]

    set_loop_slot_fn = getattr(shared_module, "set_loop_slot", None)
    if set_loop_slot_fn is None:
        try:
            set_loop_slot_fn = get_attr_wrapped_model(shared_module, "set_loop_slot")
        except RuntimeError:
            set_loop_slot_fn = None

    def _iterator_for_slot(slot_idx: int):
        if isinstance(data_iterator, list):
            return data_iterator[slot_idx] if slot_idx < len(data_iterator) else data_iterator[0]
        return data_iterator

    nvtx_range_push(suffix="loop_pp_step")
    with no_sync_func():
        for action in tick_actions:
            torch.cuda.current_stream(device).synchronize()
            _prune_completed_sends()

            # Phase A: synchronous boundary P2P transfers consumed immediately at this tick
            if action.sync_sends or action.sync_recvs:
                ops_a: List[dist.P2POp] = []
                bufs_a: List[torch.Tensor] = []
                for tr in action.sync_sends:
                    t_send = out_box.pop(tr.transfer_id)
                    ops_a.append(
                        dist.P2POp(dist.isend, t_send, stage_to_global[tr.dst_stage], pp_group)
                    )
                    bufs_a.append(t_send)
                for tr in action.sync_recvs:
                    t_recv = torch.empty(
                        tensor_shape,
                        dtype=dtype,
                        device=device,
                        requires_grad=(tr.phase == "F"),
                    )
                    recv_box[tr.transfer_id] = t_recv
                    ops_a.append(
                        dist.P2POp(dist.irecv, t_recv, stage_to_global[tr.src_stage], pp_group)
                    )
                for req in dist.batch_isend_irecv(ops_a):
                    req.wait()
                torch.cuda.current_stream(device).synchronize()
                del bufs_a

            # Phase B: compute-overlapped background P2P transfers
            if action.async_sends or action.async_recvs:
                ops_b: List[dist.P2POp] = []
                send_bufs_b: List[torch.Tensor] = []
                for tr in action.async_sends:
                    t_send = out_box.pop(tr.transfer_id)
                    ops_b.append(
                        dist.P2POp(dist.isend, t_send, stage_to_global[tr.dst_stage], pp_group)
                    )
                    send_bufs_b.append(t_send)
                for tr in action.async_recvs:
                    t_recv = torch.empty(
                        tensor_shape,
                        dtype=dtype,
                        device=device,
                        requires_grad=(tr.phase == "F"),
                    )
                    recv_box[tr.transfer_id] = t_recv
                    ops_b.append(
                        dist.P2POp(dist.irecv, t_recv, stage_to_global[tr.src_stage], pp_group)
                    )
                reqs_b = dist.batch_isend_irecv(ops_b)
                for tr in action.async_recvs:
                    recv_reqs[tr.transfer_id] = reqs_b
                if send_bufs_b:
                    pending_sends.append((reqs_b, send_bufs_b))

            op = action.compute_op
            if op is None:
                continue

            recv_tensor: Optional[torch.Tensor] = None
            if op.recv_transfer is not None:
                if op_hook is not None:
                    op_hook("pre_recv_wait", op)
                tid = op.recv_transfer.transfer_id
                for req in recv_reqs.pop(tid, ()):
                    req.wait()
                recv_tensor = recv_box.pop(tid)
                if op_hook is not None:
                    op_hook("post_recv_wait", op)

            if set_loop_slot_fn is not None:
                set_loop_slot_fn(op.slot, op.visit_idx)

            if op_hook is not None:
                op_hook("pre_compute", op)

            if op.phase == "F":
                is_first_for_slot = op.slot not in seen_slots
                seen_slots.add(op.slot)
                input_tensor = None if op.is_first_visit else recv_tensor
                output_tensor, _num_tokens = forward_step(
                    forward_step_func,
                    _iterator_for_slot(op.slot),
                    shared_module,
                    num_microbatches,
                    input_tensor,
                    forward_data_store,
                    config,
                    cp_group_size=cp_size,
                    collect_non_loss_data=collect_non_loss_data,
                    checkpoint_activations_microbatch=None,
                    is_first_microbatch=check_first_val_step(
                        first_val_step,
                        forward_only,
                        is_first_for_slot,
                        is_first_fwd_bwd_per_step,
                    ),
                    current_microbatch=op.microbatch,
                    vp_stage=None,
                    is_last_stage=op.is_last_visit,
                )
                if op_hook is not None:
                    op_hook("post_compute", op)

                if op.send_transfer is not None:
                    out_box[op.send_transfer.transfer_id] = output_tensor.detach().contiguous()

                if not forward_only:
                    saved_io[(op.microbatch, op.slot)] = (input_tensor, output_tensor)
                    if not op.is_last_visit:
                        deallocate_output_tensor(output_tensor, config.deallocate_pipeline_outputs)
            else:
                input_tensor, output_tensor = saved_io.pop((op.microbatch, op.slot))
                output_tensor_grad = None if op.is_last_visit else recv_tensor
                input_tensor_grad = backward_step(
                    input_tensor, output_tensor, output_tensor_grad, config
                )
                if op_hook is not None:
                    op_hook("post_compute", op)

                if op.send_transfer is not None:
                    if input_tensor_grad is None:
                        raise RuntimeError(
                            f"Expected non-None input_tensor_grad for backward transfer {op.send_transfer}"
                        )
                    out_box[op.send_transfer.transfer_id] = input_tensor_grad.contiguous()

        for reqs, _bufs in pending_sends:
            for req in reqs:
                req.wait()
        pending_sends.clear()

    if out_box or recv_box or recv_reqs:
        raise RuntimeError(
            f"Unconsumed Loop-PP P2P state: out={len(out_box)}, recv={len(recv_box)}, reqs={len(recv_reqs)}"
        )

    if not forward_only and config.grad_sync_func is not None:
        grad_sync = (
            config.grad_sync_func[0]
            if isinstance(config.grad_sync_func, list)
            else config.grad_sync_func
        )
        grad_sync(shared_module.parameters())

    if config.finalize_model_grads_func is not None and not forward_only:
        finish_embedding_wgrad_compute(
            config, embedding_module, stage == last_stage_idx, tp_group
        )
        config.finalize_model_grads_func([shared_module], None)

    nvtx_range_pop(suffix="loop_pp_step")
    return forward_data_store
