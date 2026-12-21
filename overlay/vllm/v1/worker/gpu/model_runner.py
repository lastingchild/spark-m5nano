# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
NOTE: Coding style guide for this file:
This model runner is shared by all models: text and multimodal, generative
and embedding, public and private. As a result, this file must only contain
code that is common to every model. Model-specific behavior belongs in the
appropriate model-specific files.

In other words:
* Be paranoid about changing this file. It should remain stable.
* Be even more paranoid about adding new lines. It should remain minimal.

Even for shared features (for example, different parallelism modes), keep the
complexity out of this path. The less common the feature, the more it should be
hidden. Prefer utility functions defined elsewhere and call them from here,
instead of embedding feature-specific logic directly.
"""

import functools
import gc
import inspect
import os
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from copy import deepcopy
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.compilation.counter import compilation_counter
from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.distributed.communication_op import tensor_model_parallel_all_to_all_rows
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import (
    BatchDescriptor,
    MoEPrefillMetadata,
    set_forward_context,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsCapturer,
    bind_routed_experts_capturer,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    initialize_mamba_ssu_backend,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.offloader import (
    create_offloader,
    get_offloader,
    set_offloader,
)
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import (
    MultiModalBudget,
    get_dummy_encoder_profile_inputs,
)
from vllm.sequence import IntermediateTensors
from vllm.tasks import SupportedTask
from vllm.utils.gc_utils import freeze_gc_for_cudagraph_capture
from vllm.utils.math_utils import cdiv
from vllm.utils.mem_utils import (
    DeviceMemoryProfiler,
    format_gib,
    reclaim_uma_memory,
    trim_host_heap,
)
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE, async_tensor_h2d
from vllm.v1.core.boundary_checkpoint import NUM_BOUNDARY_CHECKPOINT_SLOTS
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
    iter_layer_specs,
)
from vllm.v1.outputs import (
    DraftTokenIds,
    ECConnectorOutput,
    ModelRunnerOutput,
    RoutedExpertsTensors,
)
from vllm.v1.sample.sink import SinkConfig, SinkOutcome
from vllm.v1.watermarking import create_watermarker
from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler
from vllm.v1.watermarking.spec_decode import (
    create_speculative_target_watermarker,
    speculative_target_watermark_key,
)
from vllm.v1.worker import display_carveout
from vllm.v1.worker.block_table import get_block_table_width
from vllm.v1.worker.cp_utils import check_attention_cp_compatibility
from vllm.v1.worker.gpu import pcp_manager as pcp
from vllm.v1.worker.gpu import tilelang_inputs
from vllm.v1.worker.gpu.async_utils import (
    AsyncOutput,
    AsyncPoolingOutput,
    StepTimingCollector,
)
from vllm.v1.worker.gpu.attn_utils import (
    FastPrefillHelper,
    build_slot_mappings_by_layer,
    get_kv_cache_spec,
    get_shared_kv_cache_layers,
    init_attn_backend,
    init_kv_cache,
    select_kernel_block_sizes,
)
from vllm.v1.worker.gpu.block_table import (
    BlockTables,
    declare_block_table_kernels,
    slot_mapping_mode,
)
from vllm.v1.worker.gpu.boundary_checkpoint import BoundaryCheckpointState
from vllm.v1.worker.gpu.buffer_utils import (
    declare_staged_write_kernels,
    set_default_max_concurrency,
)
from vllm.v1.worker.gpu.cp_utils import maybe_prepare_dcp_local_seq_lens
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    ModelCudaGraphManager,
    _init_minimal_kv_cache_for_profiling,
    _teardown_profiling_state,
    has_compiled_submodule,
    make_cudagraph_stats,
    normalize_model_token_inputs,
)
from vllm.v1.worker.gpu.cudagraph_utils import (
    profile_cudagraph_memory as _profile_cudagraph_memory,
)
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.ec_connector import get_ec_connector
from vllm.v1.worker.gpu.eplb_utils import EPLBController, step_eplb_after
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    InputBuffers,
    assign_dummy_blocks,
    combine_sampled_and_draft_tokens,
    declare_input_batch_kernels,
    expand_idx_mapping,
    get_num_sampled_and_rejected,
    logits_rows,
    post_update,
    post_update_num_computed_tokens,
    prepare_pos_seq_lens,
    prepare_prefill_inputs,
    register_input_batch_warmups,
    set_dummy_context,
)
from vllm.v1.worker.gpu.kv_connector import (
    NO_OP_KV_CONNECTOR,
    KVConnector,
    get_kv_connector,
)
from vllm.v1.worker.gpu.late_admission import LayerProgress
from vllm.v1.worker.gpu.lora_utils import (
    LoraState,
    create_lora_capture_hook,
    get_lora_capture_cases,
    get_num_active_loras_for_dispatch,
)
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.lora import set_active_mm_loras
from vllm.v1.worker.gpu.model_states import init_model_state
from vllm.v1.worker.gpu.pool.pooling_runner import PoolingRunner
from vllm.v1.worker.gpu.pp_utils import PPHandler
from vllm.v1.worker.gpu.sample.batch_shard import (
    BatchSharder,
    all_to_all_logits,
    gather_sampler_output,
)
from vllm.v1.worker.gpu.sample.gumbel import register_drafting_warmups
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.sink import SinkAlternates, SinkSampler
from vllm.v1.worker.gpu.shutdown import free_before_shutdown
from vllm.v1.worker.gpu.spec_decode import init_speculator
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
    dead_rows_enabled,
    maybe_create_adaptive_verification_manager,
    resolve_adaptive_cudagraph_mode,
)
from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
    AutoRegressiveSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.copy_drafts import CopyDrafter
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
    DFlashSpeculator,
    DraftBlockTableLayout,
)
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    set_eagle3_aux_hidden_state_layers,
    verify_supports_aux_hidden_states_over_pp,
)
from vllm.v1.worker.gpu.spec_decode.greedy_verification import (
    greedy_rejection_sample,
    register_greedy_verification_warmups,
    register_sampled_verification_warmups,
    sample_tokens_from_shards,
    sampled_rejection_sample_from_shards,
    vocab_parallel_pairs,
    vocab_parallel_pairs_from_head,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    get_max_chunk_logits,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.utils import (
    DraftTokensHandler,
    limit_draft_tokens,
)
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker
from vllm.v1.worker.gpu.ubatch_utils import (
    UBatchRunner,
    UBatchState,
    maybe_build_ubatch_runner,
)
from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin
from vllm.v1.worker.utils import (
    KVBlockZeroer,
    add_kv_sharing_layers_to_kv_cache_groups,
    clear_layer_kv_caches,
    copy_kv_cache_blocks_inplace,
    declare_zero_kv_blocks_kernel,
    get_uniform_decode_token_count,
)
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    lock_workspace,
    use_workspace_lane,
)

logger = init_logger(__name__)


def _mtp_target_states(model, hidden_states: torch.Tensor) -> torch.Tensor:
    """The hidden states the drafter takes: the target's override buffer
    (``get_mtp_target_hidden_states``, e.g. DeepSeek V4 MTP's pre-hc_head
    residual) cut to the step's rows, or ``hidden_states`` where the target
    defines none or returns None."""
    get_states = getattr(model, "get_mtp_target_hidden_states", None)
    states = None if get_states is None else get_states()
    return hidden_states if states is None else states[: hidden_states.shape[0]]


class GPUModelRunner(LoRAModelRunnerMixin):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.cudagraph_native_memory_profile: tuple[int, int, int] | None = None
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.compilation_config = vllm_config.compilation_config
        self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.speculative_config = vllm_config.speculative_config
        self._draft_workspace_lane = int(
            self.speculative_config is not None and self.speculative_config.use_dspark()
        )
        self.observability_config = vllm_config.observability_config
        kernel_config = getattr(vllm_config, "kernel_config", None)
        if getattr(kernel_config, "moe_backend", None) == "tilelang":
            self._b12x_a4_prefill_enabled = False
        else:
            from vllm.utils.b12x import is_b12x_a4_prefill_enabled

            self._b12x_a4_prefill_enabled = is_b12x_a4_prefill_enabled()
        self.jit_warmup_registry = JitWarmupRegistry(vllm_config)

        self.device = device
        self.dtype = self.model_config.dtype
        self.kv_cache_dtype = self.dtype
        if self.cache_config.cache_dtype != "auto":
            # Quantized KV cache.
            self.kv_cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[
                self.cache_config.cache_dtype
            ]

        # Lazily initialized in _init_kv_zero_meta() when the KV cache needs
        # zeroing (e.g. hybrid models with fp8 KV cache).
        self.kv_block_zeroer: KVBlockZeroer | None = None

        self.vocab_size = self.model_config.get_vocab_size()
        self.max_model_len = self.model_config.max_model_len
        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.is_encoder_decoder = self.model_config.is_encoder_decoder

        self.output_copy_stream = torch.cuda.Stream(self.device)

        # Pipeline parallelism.
        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        self.is_first_pp_rank = get_pp_group().is_first_rank
        self.is_last_pp_rank = get_pp_group().is_last_rank

        # Size the UVA buffer pools to the max number of concurrent in-flight
        # steps. Must run before any pooled buffer is constructed
        set_default_max_concurrency(vllm_config.max_concurrent_batches)

        # PP broadcast/recv helper. Runs the collective on a side stream.
        self.pp_handler: PPHandler | None = None

        # Persistent buffer for intermediate tensors (non-first PP ranks).
        self.intermediate_tensors: IntermediateTensors | None = None

        # Data parallelism.
        self.dp_size = self.parallel_config.data_parallel_size
        self.dp_rank = self.parallel_config.data_parallel_rank

        # Dual batch overlap. Created in initialize_kv_cache(), once everything
        # it runs the microbatched forward with exists.
        self.ubatch_runner: UBatchRunner | None = None

        # Detect EP all2all peer faults to prevent emitting corrupted output.
        # Only meaningful for MoE + DP with an FT-capable all2all backend.
        self.check_ep_fault = False
        if self.dp_size > 1 and self.model_config.is_moe:
            self.check_ep_fault = get_ep_all2all_manager().support_fault_tolerance

        # Decode context parallelism.
        self.dcp_size = self.parallel_config.decode_context_parallel_size
        self.use_dcp = self.dcp_size > 1
        self.dcp_rank = get_dcp_group().rank_in_group if self.use_dcp else 0
        self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size

        # Multimodal
        self.mm_registry = MULTIMODAL_REGISTRY
        self.supports_mm_inputs = self.mm_registry.supports_multimodal_inputs(
            self.model_config
        )
        self.uses_inputs_embeds = (
            self.supports_mm_inputs or self.model_config.enable_prompt_embeds
        )
        self.encoder_cache = None
        if self.supports_mm_inputs and self.is_first_pp_rank:
            self.encoder_cache = EncoderCache()
        self.ec_connector = get_ec_connector(vllm_config, self.encoder_cache)

        # Speculative decoding.
        self.speculator = None
        self.use_aux_hidden_state_outputs = False
        # The most drafts a request verifies in a step, which sizes every buffer
        # a verified row touches; copy drafts widen it past the drafter's block
        # (num_draft_steps), which stays the speculator's.
        self.num_speculative_steps = vllm_config.num_verification_tokens
        self.num_draft_steps = vllm_config.num_speculative_tokens
        self.copy_drafter: CopyDrafter | None = None
        if self.speculative_config is not None:
            if self.is_last_pp_rank:
                self.speculator = init_speculator(self.vllm_config, self.device)

            if self.speculative_config.method in (
                "eagle3",
                "dflash",
                "dspark",
                "extract_hidden_states",
            ):
                # Drafting may require auxiliary hidden states from target model outputs
                self.use_aux_hidden_state_outputs = True

        # Attention-sink detector and draft-zero rejection
        # (vllm.v1.sample.sink); its sampling state is built in load_model.
        self.sink_config = SinkConfig.for_model(vllm_config)
        self.sink: SinkSampler | None = None
        # Per batch index: the request was decoding (with rejection on, its
        # row 0's input is draft zero).
        self._sink_decoding = torch.zeros(
            self.max_num_reqs, dtype=torch.int8, device=self.device
        )

        # Draft tokens propagation - for spec-dec + struct outputs.
        self.draft_tokens_handler = DraftTokensHandler(
            self.device,
            track_consumed_drafts=bool(self.scheduler_config.async_scheduling)
            and self.speculative_config is not None
            and self.is_last_pp_rank,
        )

        self.pcp_manager: pcp.PCPManager | None = None

        # Pooling models.
        self.is_pooling_model = self.model_config.runner_type == "pooling"
        self.pooling_runner: PoolingRunner | None = None

        num_prefill_lookahead = max(1, vllm_config.num_prefill_lookahead_tokens)

        self.step_timing = StepTimingCollector()

        # General request states.
        self.req_states = RequestState(
            max_num_reqs=self.max_num_reqs,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_tokens,
            num_speculative_steps=self.num_speculative_steps,
            vocab_size=self.vocab_size,
            device=self.device,
            num_prefill_lookahead=num_prefill_lookahead,
        )
        if self.speculator is not None and hasattr(self.speculator, "bind_req_states"):
            self.speculator.bind_req_states(self.req_states)
        copy_drafts = (
            self.speculative_config.copy_drafts
            if self.speculative_config is not None
            else None
        )
        self._copy_multi_max_drafts = int(
            os.environ.get("SPARK_M5_COPY_MULTI_MAX_DRAFTS", "15")
        )
        self._copy_multi_min_reqs = max(
            2, int(os.environ.get("SPARK_M5_COPY_MULTI_MIN_REQS", "4"))
        )
        if copy_drafts is not None and self.speculator is not None:
            self.copy_drafter = CopyDrafter(
                copy_drafts,
                self.req_states,
                num_draft_steps=self.num_draft_steps,
                device=self.device,
            )
        self.adaptive_verification: AdaptiveVerificationManager | None = None
        self.tree_kv_compactor = None
        self.ytree_manager = None
        self.ml5_ytree_manager = None
        self.ml5_tree_compactor = None
        self._ml5_ytree_verdict = None
        self._sampler_out_dtype = torch.int32
        self._sampler_out_2d = True
        self._greedy_out_dtype = torch.int32
        if self.speculator is not None and self.num_draft_steps > 0:
            from vllm.v1.worker.gpu.spec_decode.ytree import (
                YTreeManager,
                spark_ytree_enabled,
            )

            if spark_ytree_enabled():
                self.ytree_manager = YTreeManager(
                    max_num_reqs=self.max_num_reqs,
                    max_num_tokens=self.max_num_tokens,
                    num_draft_steps=self.num_draft_steps,
                    device=self.device,
                )
                self.ytree_manager._req_states_ref = self.req_states
                self.speculator._ytree_manager = self.ytree_manager
        self.input_buffers = InputBuffers(
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            device=self.device,
        )
        self.fast_prefill: FastPrefillHelper | None = None
        if self.use_pp:
            self.pp_handler = PPHandler(
                max_num_reqs=self.max_num_reqs,
                num_speculative_steps=self.num_speculative_steps,
                device=self.device,
            )

        # Samplers and decode_query_len created in load_model() after
        # model_state exists (num_new_sampled_tokens_per_step from ModelState).
        self.sampler: Sampler | None = None
        self.rejection_sampler: RejectionSampler | None = None
        self.batch_sharder: BatchSharder | None = None
        self.prompt_logprobs_worker: PromptLogprobsWorker | None = None
        self.structured_outputs_worker: StructuredOutputsWorker | None = None
        self.cudagraph_manager: ModelCudaGraphManager | None = None

        # LoRA-related workers.
        self.lora_state = LoraState(max_num_reqs=self.max_num_reqs)
        self.lora_capture_cases = [0]
        if self.lora_config:
            self.lora_capture_cases = get_lora_capture_cases(
                self.lora_config, self.compilation_config
            )

        # KV Connector if configured.
        self.kv_connector: KVConnector = NO_OP_KV_CONNECTOR

        # For transferring state from execute_model to subsequent sample_tokens call.
        self.execute_model_state: ExecuteModelState | None = None
        self._pending_post_prefill_cache_flush: bool = False
        self._last_batch_cg_mode: CUDAGraphMode = CUDAGraphMode.NONE
        # Suppress immediate empty </ernie:think> at Token 0 when an ERNIE 5.5
        # prompt opens a thinking block (<ernie:think>) so stochastic sampling
        # does not collapse multi-turn tool/reasoning sessions to zero thinking.
        self._think_start_id: int | None = None
        self._think_end_id: int | None = None
        self._no_empty_think_tok0 = np.zeros(self.max_num_reqs, dtype=bool)
        self._weightless_steered_reqs: set[str] = set()
        self._weightless_glp_dirty_len: int = 0
        self._weightless_glp_cached: object = False
        self._weightless_glp_cpu: torch.Tensor | None = None
        if (
            os.environ.get("SPARK_ERNIE_NO_EMPTY_THINK", "1") == "1"
            and getattr(self.model_config.hf_config, "model_type", "") == "ernie5_5_moe"
            and self.vllm_config.reasoning_config is not None
        ):
            rc = self.vllm_config.reasoning_config
            s_ids = rc.reasoning_start_token_ids or []
            e_ids = rc.reasoning_end_token_ids or []
            if len(s_ids) == 1 and len(e_ids) == 1 and e_ids[0] < self.vocab_size:
                self._think_start_id = int(s_ids[0])
                self._think_end_id = int(e_ids[0])
                logger.info(
                    "ERNIE Token-0 empty-think guard active (start=%d, end=%d)",
                    self._think_start_id,
                    self._think_end_id,
                )
        # Late admission: the event each step records at VLLM_LATE_ADMISSION_LAYER.
        self.layer_progress: LayerProgress | None = None

        # Expert parallelism load balancer.
        self.eplb = EPLBController(self.parallel_config, self.device)
        self.routed_experts_capturer: RoutedExpertsCapturer | None = None

        set_offloader(create_offloader(self.vllm_config.offload_config))

    def update_max_model_len(self, max_model_len: int) -> None:
        self.max_model_len = max_model_len
        self.req_states.max_model_len = max_model_len
        update_model_len = getattr(
            getattr(self, "model", None), "update_max_model_len", None
        )
        if update_model_len is not None:
            update_model_len(max_model_len)
        if isinstance(self.speculator, DraftModelSpeculator):
            self.speculator.update_max_model_len(max_model_len)

    def init_routed_experts_capturer(self) -> None:
        """Initialize target-model capture on every participating worker."""
        self.routed_experts_capturer = RoutedExpertsCapturer(
            max_num_batched_tokens=self.max_num_tokens,
            vllm_config=self.vllm_config,
            kv_cache_config=self.kv_cache_config,
        )
        bind_routed_experts_capturer(self.model, self.routed_experts_capturer)

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        tasks: list[SupportedTask] = []
        if self.model_config.runner_type == "generate":
            tasks.extend(self.model_state.get_supported_generation_tasks())
        if self.is_pooling_model:
            # Do not rely on pooling_runner here, since this information is needed
            # on the first PP rank, while pooling_runner is only initialized
            # on the last PP rank.
            tasks.extend(PoolingRunner.get_supported_tasks(self.model))
        return tuple(tasks)

    def load_model(self, load_dummy_weights: bool = False, *args, **kwargs) -> None:
        time_before_load = time.perf_counter()
        if load_dummy_weights:
            self.load_config.load_format = "dummy"
        self.eplb.prepare_load()
        eplb_models_added = False
        with DeviceMemoryProfiler() as m:
            model_loader = get_model_loader(self.vllm_config.load_config)
            logger.info_once("Loading model from scratch...")

            from vllm.model_executor.model_loader.direct_loader import (
                hold_weight_arena_sponge,
                trim_held_weight_arena_sponges,
            )

            with hold_weight_arena_sponge(self.device):
                # Capture warmup providers selected while constructing the model.
                with self.jit_warmup_registry.activate():
                    self.model = model_loader.load_model(
                        vllm_config=self.vllm_config,
                        model_config=self.vllm_config.model_config,
                    )
                if self.lora_config:
                    self.model = self.load_lora_model(
                        self.model, self.vllm_config, self.device
                    )

                if self.use_aux_hidden_state_outputs:
                    assert self.speculative_config is not None
                    set_eagle3_aux_hidden_state_layers(
                        self.model, self.speculative_config
                    )
                    if self.use_pp:
                        assert self.speculative_config.method is not None
                        verify_supports_aux_hidden_states_over_pp(
                            self.model, self.speculative_config.method
                        )
                        assert self.pp_handler is not None
                        self.pp_handler.configure_aux_hidden_state_relay(self.model)
                if isinstance(self.speculator, DraftModelSpeculator):
                    trim_held_weight_arena_sponges(self.device)
                    with use_workspace_lane(self._draft_workspace_lane):
                        self.speculator.load_model(self.model)
                        eplb_models_added = self.eplb.maybe_register_speculator(
                            self.speculator,
                            self.speculative_config,
                            load_dummy_weights,
                        )
            # Before any kernel plan or graph sees the weights; the drafter
            # aliases the target's embedding and head, which loaded in place.
            if display_carveout.required():
                display_carveout.confirm_streamed_weights(
                    self.model,
                    self.device,
                    getattr(self.speculator, "model", None),
                )
            if self.is_last_pp_rank and hasattr(
                self.model, "ensure_lm_head_exact_screen"
            ):
                self.model.ensure_lm_head_exact_screen()
        time_after_load = time.perf_counter()

        self.model_memory_usage = m.consumed_memory
        logger.info(
            "Model loading took %s GiB memory and %.6f seconds",
            format_gib(m.consumed_memory),
            time_after_load - time_before_load,
        )

        if envs.VLLM_LATE_ADMISSION_LAYER >= 0 and not self.use_pp:
            # Before graph capture, so every captured graph records the event.
            self.layer_progress = LayerProgress(
                self.model, envs.VLLM_LATE_ADMISSION_LAYER
            )

        # Initialize the components that require the model. Model states select
        # input-preparation kernels that need JIT warmup.
        with self.jit_warmup_registry.activate():
            self.model_state = init_model_state(
                self.vllm_config, self.model, self.encoder_cache, self.device
            )

        # A decoding request's rows at most (its verification), and the rows of
        # a request at the drafter's block, every request's width without copy
        # drafts (the uniform decode batch).
        self.decode_query_len = (
            self.num_speculative_steps
            + self.model_state.num_new_sampled_tokens_per_step
        )
        self.uniform_decode_query_len = (
            self.num_draft_steps + self.model_state.num_new_sampled_tokens_per_step
        )

        if self.parallel_config.enable_batch_sharded_sampling:
            if hasattr(self.model, "compute_logits_local"):
                self.batch_sharder = BatchSharder(
                    max_num_reqs=self.max_num_reqs,
                    max_num_logits_per_req=self.decode_query_len,
                    device=self.device,
                )
                logger.info("Batch-sharded sampling enabled.")
            else:
                logger.warning_once(
                    "Disabling batch-sharded sampling: %s does not implement "
                    "compute_logits_local",
                    type(self.model).__name__,
                )

        # Initialize samplers. Model states may override via custom_sampler().
        if self.is_last_pp_rank and not self.is_pooling_model:
            # Top-k / top-p filtering is TileLang's (Sampler.register_warmups).
            sampler_kwargs: dict[str, Any] = {
                "max_num_reqs": self.max_num_reqs,
                "vocab_size": self.vocab_size,
                "device": self.device,
                "req_states": self.req_states,
                "logprobs_mode": self.model_config.logprobs_mode,
                "num_speculative_tokens": self.decode_query_len,
                "use_fp64_gumbel": self.model_config.use_fp64_gumbel,
                "enable_trace_replay": self.model_config.enable_trace_replay,
                "reasoning_config": self.vllm_config.reasoning_config,
                "return_sampling_mask": self.model_config.return_sampling_mask,
                # The seed the worker passes to set_random_seed: unseeded
                # requests' seeds follow it, identically on every TP rank.
                "seed": self.model_config.seed,
            }
            if self.vllm_config.watermark_config is None:
                self.sampler = Sampler(**sampler_kwargs)
            else:
                wm_config = self.vllm_config.watermark_config
                watermarker = create_watermarker(wm_config)
                if self.speculative_config is not None:
                    watermarker = create_speculative_target_watermarker(watermarker)
                self.sampler = GPUWatermarkSampler(
                    watermarker,
                    deduplicate_contexts=wm_config.deduplicate_contexts,
                    deduplicate_contexts_max_history=(
                        wm_config.deduplicate_contexts_max_history
                    ),
                    **sampler_kwargs,
                )
            custom = self.model_state.custom_sampler(self.sampler)

            if custom:
                self.vllm_config._check_watermarking_unsupported(custom_sampler=True)
                self.sampler, self.rejection_sampler = custom
            elif self.speculative_config is not None:
                self.rejection_sampler = RejectionSampler(
                    self.sampler,
                    self.speculative_config,
                    self.device,
                    watermark_key=speculative_target_watermark_key(
                        self.vllm_config.watermark_config
                    ),
                )
            self.prompt_logprobs_worker = PromptLogprobsWorker(
                self.max_num_reqs,
                logprobs_mode=self.model_config.logprobs_mode,
            )
            self.structured_outputs_worker = StructuredOutputsWorker(
                max_num_logits=self.max_num_reqs * self.decode_query_len,
                vocab_size=self.vocab_size,
                device=self.device,
                mask_stride=self.decode_query_len,
                num_bonus_tokens=self.model_state.num_new_sampled_tokens_per_step,
            )
            if self.sink_config is not None:
                self._init_sink(self.sink_config, custom_sampler=bool(custom))

        if self.is_pooling_model and self.is_last_pp_rank:
            self.pooling_runner = PoolingRunner(self.model, self.vllm_config)
        eplb_models_added |= self.eplb.maybe_register_model(
            self.model,
            self.model_config,
            load_dummy_weights,
        )
        self.eplb.maybe_start_async_loop(eplb_models_added)

        if not self.is_first_pp_rank:
            # For non-first PP ranks, create intermediate tensors sized
            # for the max capture size so they can be sliced per batch.
            # Save as persistent member so runtime can copy received data
            # into the same addresses that the CUDA graphs captured.
            self.intermediate_tensors = self.model.make_empty_intermediate_tensors(
                batch_size=self.max_num_tokens,
                dtype=self.model_config.dtype,
                device=self.device,
            )

        get_offloader().post_init()

    def get_model(self) -> nn.Module:
        return self.model

    def get_draft_model(self) -> nn.Module | None:
        speculator = self.speculator
        if not isinstance(speculator, DraftModelSpeculator):
            return None
        return speculator.model

    def reload_weights(self, *args, **kwargs) -> None:
        # TODO(Wentao): Use full version instead of import when fully migrated to v2
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner as GPUModelRunnerV1

        GPUModelRunnerV1.reload_weights(self, *args, **kwargs)  # type: ignore[arg-type]

    def update_config(self, *args, **kwargs) -> None:
        # TODO(Wentao): Use full version instead of import when fully migrated to v2
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner as GPUModelRunnerV1

        GPUModelRunnerV1.update_config(self, *args, **kwargs)  # type: ignore[arg-type]

        # v2 reads config via self.vllm_config (e.g. in load_model), so keep it
        # in sync with the attributes the v1 helper just replaced.
        self.vllm_config.model_config = self.model_config
        self.vllm_config.load_config = self.load_config

    @functools.cached_property
    def main_stream(self) -> torch.cuda.Stream:
        # Cache the default CUDA stream to avoid lookup overhead.
        return torch.cuda.current_stream(self.device)

    def get_encoder_timing_stats(self) -> dict[str, dict[str, float | int]]:
        encoder_runner = getattr(self.model_state, "encoder_runner", None)
        if encoder_runner is None:
            return {}
        return encoder_runner.get_encoder_timing_stats()

    def get_kv_cache_spec(self):
        return get_kv_cache_spec(self.vllm_config)

    def _block_table_max_model_len(self) -> int:
        """The longest sequence a block-table row must index."""
        if not self.is_encoder_decoder:
            return self.max_model_len
        # Cross-attention block tables need to index encoder tokens, which
        # can exceed the decoder's max_model_len.
        return max(
            self.max_model_len,
            self.scheduler_config.max_num_encoder_input_tokens,
            getattr(self.model_config.hf_config, "max_source_positions", 0),
        )

    def _block_table_width(self, spec: KVCacheSpec, max_len: int) -> int:
        """A KV cache group's block-table row length, in KV cache blocks."""
        # Let each cache type account for CP. Attention KV is DCP-sharded,
        # while Mamba/GDN recurrent state is replicated across DCP ranks.
        max_num_blocks = spec.max_num_blocks_per_req(self.vllm_config, max_len)
        # Preserve each cache type's alignment requirements after applying
        # its topology-aware block-table width.
        return get_block_table_width(
            max_num_blocks,
            spec.block_size,
            token_alignment=spec.block_table_token_alignment,
        )

    def _group_cp_size(self, layer_spec: KVCacheSpec) -> int:
        return 1 if getattr(layer_spec, "dcp_replicated", False) else self.dcp_size

    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        is_profiling: bool = False,
        kv_cache_allocation_context: AbstractContextManager | None = None,
    ) -> None:
        # GPUWorker finalizes the PD interleave before KV cache initialization.
        self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size
        kv_cache_config = deepcopy(kv_cache_config)
        self.kv_cache_config = kv_cache_config

        block_table_max_model_len = self._block_table_max_model_len()

        block_sizes = []
        max_num_blocks_per_group = []
        slot_mapping_enabled = []
        slot_mapping_circular = []
        group_cp_sizes = []
        for kv_cache_group in kv_cache_config.kv_cache_groups:
            spec = kv_cache_group.kv_cache_spec
            block_sizes.append(spec.block_size)
            layer_spec = (
                spec.first_spec if isinstance(spec, UniformTypeKVCacheSpecs) else spec
            )
            mapping_enabled, mapping_circular = slot_mapping_mode(layer_spec)
            slot_mapping_enabled.append(mapping_enabled)
            slot_mapping_circular.append(mapping_circular)
            group_cp_sizes.append(self._group_cp_size(layer_spec))
            max_num_blocks_per_group.append(
                self._block_table_width(spec, block_table_max_model_len)
            )

        target_attn_layer_names = None
        layer_vllm_configs = {}
        if isinstance(self.speculator, DraftModelSpeculator):
            # Adaptive verification validates target attention separately.
            target_attn_layer_names = {
                layer_name
                for group in self.kv_cache_config.kv_cache_groups
                for layer_name in group.layer_names
            } - self.speculator.draft_attn_layer_names
            if (
                self.speculator.draft_model_config.hf_config.model_type
                == "glm53_dspark"
            ):
                draft_attn_config = self.speculator.attn_vllm_config
                layer_vllm_configs = dict.fromkeys(
                    self.speculator.draft_attn_layer_names, draft_attn_config
                )
        draft_attn_layer_names = None
        if isinstance(self.speculator, DraftModelSpeculator):
            draft_attn_layer_names = self.speculator.draft_attn_layer_names
        # Metadata builders select attention kernels that need JIT warmup.
        with self.jit_warmup_registry.activate():
            (
                self.attn_groups,
                attn_cg_support,
                self.kernel_block_sizes,
            ) = init_attn_backend(
                self.kv_cache_config,
                self.vllm_config,
                self.device,
                draft_layer_names=draft_attn_layer_names,
                layer_vllm_configs=layer_vllm_configs,
            )
        additional_attn_cg_support = self.model_state.get_additional_cg_support()
        attn_cg_support = attn_cg_support.narrow(*additional_attn_cg_support)
        # The speculator clears the flag at load time when the checkpoint has
        # no confidence head, so it holds the effective value.
        self.adaptive_verification = maybe_create_adaptive_verification_manager(
            enable_adaptive_verification=getattr(
                self.speculator, "enable_adaptive_verification", False
            ),
            attn_groups=self.attn_groups,
            attn_cg_support=attn_cg_support,
            req_states=self.req_states,
            query_start_loc=self.input_buffers.query_start_loc,
            num_bonus_tokens=self.model_state.num_new_sampled_tokens_per_step,
            max_total_logits=get_max_chunk_logits(self.vocab_size),
            vllm_config=self.vllm_config,
            adaptive_verification_row_cost=(
                self.speculative_config.adaptive_verification_row_cost
                if self.speculative_config is not None
                else 0.02
            ),
            adaptive_verification_single_req_row_cost_scale=(
                self.speculative_config.adaptive_verification_single_req_row_cost_scale
                if self.speculative_config is not None
                else 2.5
            ),
            adaptive_verification_high_row_cost_scale=(
                self.speculative_config.adaptive_verification_high_row_cost_scale
                if self.speculative_config is not None
                else 0.65
            ),
            adaptive_verification_wide_row_cost_knee=(
                self.speculative_config.adaptive_verification_wide_row_cost_knee
                if self.speculative_config is not None
                else 32
            ),
            adaptive_verification_wide_row_cost_scale=(
                self.speculative_config.adaptive_verification_wide_row_cost_scale
                if self.speculative_config is not None
                else 0.50
            ),
            target_layer_names=target_attn_layer_names,
            additional_attn_cg_support=additional_attn_cg_support,
            planned_confidences=self.copy_drafter is not None,
            tp_invariant_confidence=(
                os.environ.get("SPARK_M5_TP_INVARIANT_CONFIDENCE", "0") == "1"
                and getattr(self.speculator, "tp_invariant_confidence", False)
            ),
            temperatures_np=getattr(
                getattr(
                    getattr(self.sampler, "sampling_states", None),
                    "temperature",
                    None,
                ),
                "np",
                None,
            ),
            calibrated_confidence=lambda: (
                (
                    getattr(
                        getattr(self.speculator, "acceptance_estimator", None),
                        "is_calibrated",
                        False,
                    )
                    or getattr(
                        getattr(self.speculator, "acceptance_estimator", None),
                        "_refits",
                        0,
                    )
                    > 0
                )
                and getattr(self.speculator, "use_confidence_head", False)
            ),
        )
        if self.speculator is not None:
            self.speculator._av_ref = self.adaptive_verification
            if self.sampler is not None and hasattr(self.speculator, "bind_sampling_states"):
                self.speculator.bind_sampling_states(
                    self.sampler.sampling_states,
                    max_spec_steps=self.num_speculative_steps,
                )
        self._init_safeprefix_topp_buffers()
        if self.copy_drafter is not None and self.adaptive_verification is None:
            # The draft budget decides how many of a copy's drafts a step
            # verifies: a drafter whose checkpoint has no confidence head has
            # no adaptive verification, and DSpark drafts alone.
            logger.info(
                "Copy drafts are off: the drafter's checkpoint has no confidence "
                "head for adaptive verification."
            )
            self.copy_drafter = None

        self.block_tables = BlockTables(
            block_sizes=block_sizes,
            max_num_reqs=self.max_num_reqs,
            max_num_batched_tokens=self.max_num_tokens,
            max_num_blocks_per_group=max_num_blocks_per_group,
            device=self.device,
            kernel_block_sizes=self.kernel_block_sizes,
            slot_mapping_enabled=slot_mapping_enabled,
            slot_mapping_circular=slot_mapping_circular,
            cp_size=self.dcp_size,
            cp_rank=self.dcp_rank,
            cp_interleave=self.cp_interleave,
            group_cp_sizes=group_cp_sizes,
        )
        self.pcp_manager = pcp.maybe_build_pcp_manager(
            self.vllm_config,
            self.device,
            self.supports_mm_inputs,
            self.block_tables,
            cls=self.pcp_manager_cls,
        )
        self.ubatch_runner = maybe_build_ubatch_runner(
            self.vllm_config,
            self.device,
            self.model_state,
            self.attn_groups,
            self.kv_cache_config,
            self.max_num_reqs,
        )
        if self.speculator is not None:
            self.speculator.pcp_manager = self.pcp_manager
        initialize_mamba_ssu_backend(
            self.vllm_config.mamba_config,
            self.kv_cache_config,
            use_replayssm=bool(self.cache_config.use_replayssm),
        )
        piecewise_capture_available = bool(
            envs.VLLM_USE_BREAKABLE_CUDAGRAPH or has_compiled_submodule(self.model)
        )
        if self.adaptive_verification is not None:
            self.compilation_config.cudagraph_mode = resolve_adaptive_cudagraph_mode(
                self.compilation_config.cudagraph_mode,
                piecewise_capture_available=piecewise_capture_available,
            )
        cudagraph_mode = self.compilation_config.resolve_cudagraph_mode_and_sizes(
            attn_cg_support.min_cg_support,
            attn_cg_support.min_cg_attn_backend,
            self.decode_query_len,
            use_v2_model_runner=True,
            tensor_parallel_size=self.parallel_config.tensor_parallel_size,
            kv_cache_config=self.kv_cache_config,
            max_num_reqs=self.max_num_reqs,
            is_profiling=is_profiling,
            piecewise_capture_available=piecewise_capture_available,
        )
        self.cudagraph_manager = ModelCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            decode_query_len=self.decode_query_len,
            lora_capture_cases=self.lora_capture_cases,
            varlen_decode=self.adaptive_verification is not None,
            ubatch_runner=self.ubatch_runner,
            specialize_full_decode=self.model_state.specialize_full_decode_graphs,
            single_request_prefill_tokens=(
                self.model_state.single_request_prefill_cudagraph_tokens
            ),
        )
        if self.cache_config.kv_sharing_fast_prefill and self.pcp_manager is None:
            self.fast_prefill = FastPrefillHelper(
                self.cudagraph_manager, self.max_num_tokens
            )
        check_attention_cp_compatibility(self.vllm_config, target_attn_layer_names)
        if isinstance(self.speculator, DraftModelSpeculator):
            # HACK(woosuk)
            self.speculator.set_attn(
                self.model_state,
                self.kv_cache_config,
                self.block_tables,
                self.input_buffers,
                self.attn_groups,
            )
        if self.speculator is not None:
            # After set_attn, so the speculator can size its cudagraph mode
            # to its own attention support.
            self.speculator.init_cudagraph_manager(cudagraph_mode)

        # Capture warmup providers that depend on allocated KV-cache strides.
        with self.jit_warmup_registry.activate():
            kv_caches_dict = init_kv_cache(
                self.compilation_config.static_forward_context,
                self.kv_cache_config,
                self.device,
                self.kernel_block_sizes,
                self.vllm_config,
                kv_cache_allocation_context=kv_cache_allocation_context,
                block_tables=self.block_tables,
            )
        self.kv_caches = [
            cache for cache in kv_caches_dict.values() if cache.device == self.device
        ]
        if (
            self.ytree_manager is not None
            and not is_profiling
            and self.model_config.hf_config.model_type in ("ernie5_5", "ernie4_5_moe", "ernie5")
            or (
                self.ytree_manager is not None
                and not is_profiling
                and "ernie" in str(getattr(self.model_config.hf_config, "model_type", "")).lower()
            )
        ):
            from vllm.models.ernie5_5.nvidia.tree_kv_compact import (
                ErnieTreeKVCompactor,
            )

            draft_layers = (
                self.speculator.draft_attn_layer_names
                if isinstance(self.speculator, DraftModelSpeculator)
                else None
            )
            self.tree_kv_compactor = ErnieTreeKVCompactor(
                self.compilation_config.static_forward_context,
                self.cache_config.block_size,
                self.device,
                kv_cache_config=self.kv_cache_config,
                draft_layer_names=draft_layers,
                kernel_block_sizes=self.kernel_block_sizes,
            )
        if (
            not is_profiling
            and self.is_last_pp_rank
            and self.ytree_manager is None
            and self.speculator is not None
            and self.num_draft_steps > 0
            and not self.use_dcp
            and self.pcp_manager is None
            and self.batch_sharder is None
        ):
            hf_text_cfg = getattr(
                self.model_config, "hf_text_config", self.model_config.hf_config
            )
            model_type_str = str(getattr(hf_text_cfg, "model_type", "")).lower()
            if "mistral_large5" in model_type_str:
                from vllm.models.mistral.mistral_large5.nvidia.ytree import (
                    ML5HybridTreeCompactor,
                    ML5YTreeManager,
                    spark_m5_tree_verify_enabled,
                )

                head = getattr(self._language_model(), "lm_head", None)
                si = getattr(head, "shard_indices", None)
                index_topk = int(getattr(hf_text_cfg, "index_topk", 0) or 0)
                if (
                    spark_m5_tree_verify_enabled()
                    and si is not None
                    and index_topk > 0
                    and int(si.num_org_vocab_padding) == 0
                    and int(si.num_added_elements) == 0
                ):
                    draft_layers = (
                        self.speculator.draft_attn_layer_names
                        if isinstance(self.speculator, DraftModelSpeculator)
                        else None
                    )
                    self.ml5_tree_compactor = ML5HybridTreeCompactor(
                        self.compilation_config.static_forward_context,
                        draft_layers,
                        self.kv_cache_config,
                        self.device,
                    )
                    self.ml5_ytree_manager = ML5YTreeManager(
                        max_num_reqs=self.max_num_reqs,
                        num_draft_steps=self.num_draft_steps,
                        num_speculative_steps=self.num_speculative_steps,
                        index_topk=index_topk,
                        local_vocab=int(si.num_org_elements),
                        vocab_start=int(si.org_vocab_start_index),
                        tp_size=get_tensor_model_parallel_world_size(),
                        device=self.device,
                    )
                    self.ml5_ytree_manager.bind_hybrid_block_size(
                        self.ml5_tree_compactor.hybrid_block_size
                    )
        self.boundary_checkpoint_state = (
            BoundaryCheckpointState(
                self.model_state,
                self.kv_cache_config,
                self.compilation_config.static_forward_context,
                self.speculator.model if self.speculator is not None else None,
            )
            if self.vllm_config.use_request_boundary_checkpoints and not is_profiling
            else None
        )
        if is_profiling:
            self.kv_connector = NO_OP_KV_CONNECTOR
        else:
            self.kv_connector = get_kv_connector(self.vllm_config, kv_caches_dict)
        if self.boundary_checkpoint_state is not None:
            self.kv_connector.bind_boundary_checkpoint_state(
                self.boundary_checkpoint_state
            )

    def _init_kv_zero_meta(self) -> None:
        """Build KV-block zeroing metadata; invoked from gpu_worker."""
        self.kv_block_zeroer = KVBlockZeroer(
            self.device,
            attn_groups_iter=(g for groups in self.attn_groups for g in groups),
            kernel_block_sizes=self.kernel_block_sizes,
            static_forward_context=self.compilation_config.static_forward_context,
            num_blocks=self.kv_cache_config.num_blocks,
        )

    @torch.inference_mode()
    def engine_grid(self, spec: dict) -> dict:
        """Time dummy steps at fixed shapes: the engine cost grid servebench reads.

        ``spec`` holds ``shapes`` (each ``num_tokens``, optional ``num_reqs``,
        ``context_len`` and ``prefill`` for a single request's chunk), ``replays``,
        ``warmup`` and ``settle``. Every shape runs ``warmup`` times untimed, then
        ``replays`` timed rounds alternate the shape order, as the cost profile does,
        so drift spreads over every shape. Each timed run follows ``settle`` untimed
        runs of the same shape (default 1): switching shapes rebuilds the dummy
        metadata (an 11 ms step after a jump between 1M and no context), which is the
        harness's cost, not the engine's. Returns each shape's whole-step
        milliseconds (events around the dummy run) and, when every run reached the
        drafter, the target forward and drafter split, step by step.

        The steps are the cost profile's dummy runs: identical work on every build,
        with no text, acceptance or scheduling in them. Run only on an idle server,
        and reset the prefix cache afterwards, since dummy steps write KV slots.

        A dummy row is a padding row with no cache slot: the MoE routers skip it
        and it sees no compressed context, whatever ``context_len`` is. A shape
        with ``real_rows`` runs its rows as real ones instead (``_real_dummy_rows``):
        they route, and they read ``context_len`` of context that real-row prefill
        chunks wrote before the first timed step (``_fill_real_context``, about
        the time of a real prefill of the longest such context; a spec with
        ``fill_real_context`` false skips it, for a call that follows one which
        filled the same context on a server idle since). The answer repeats
        ``real_rows`` for each shape that ran so.
        """
        shapes = spec["shapes"]
        replays = int(spec.get("replays", 30))
        warmup = int(spec.get("warmup", 2))
        settle = int(spec.get("settle", 1))
        fill_real_context = bool(spec.get("fill_real_context", True))
        real_depths = sorted(
            {
                int(shape.get("context_len", 0))
                for shape in shapes
                if shape.get("real_rows")
            }
        )
        if not fill_real_context and real_depths:
            saved_depths = getattr(self, "_real_context_depths", set())
            missing = [d for d in real_depths if d not in saved_depths]
            if missing:
                raise ValueError(
                    "fill_real_context=False requires prior real-context "
                    f"initialization for depths {missing}"
                )
        if (
            getattr(self, "kv_block_zeroer", None) is not None
            and getattr(self, "kv_cache_config", None) is not None
            and self.kv_cache_config.num_blocks > 0
        ):
            # Zero null block and circular SWA dummy-block slices once so
            # prior target traffic cannot leave NaN in dummy drafter blocks.
            # Preserve saved per-depth ring snapshots when fill_real_context=False.
            bt = self.block_tables
            num_groups = len(bt.input_block_tables)
            usable = self.kv_cache_config.num_blocks - 1
            preserved: set[int] = set()
            if not fill_real_context:
                for group_snaps in getattr(
                    self, "_real_context_ring_snapshots", {}
                ).values():
                    preserved.update(group_snaps.values())
            ring_blocks: set[int] = {0}
            if num_groups > 0 and usable >= 1:
                share = max(usable // num_groups, 1)
                for group, is_ring in enumerate(bt._slot_mapping_circular):
                    if is_ring:
                        for off in range(share):
                            bid = (group * share + off) % usable + 1
                            if bid not in preserved:
                                ring_blocks.add(bid)
            self.kv_block_zeroer._fill_block_ids(sorted(ring_blocks), 0)
        if fill_real_context:
            if real_depths:
                self._fill_real_context(max(real_depths), depths=real_depths)
            else:
                self._fill_real_context(0)

        def prepare_ring(shape: dict) -> bool:
            if not shape.get("real_rows"):
                return False
            prep = getattr(self, "_prepare_real_row_ring_blocks", None)
            if prep is None:
                return False
            n_reqs = (
                1
                if shape.get("prefill")
                else int(shape.get("num_reqs") or 1)
            )
            ctx = int(shape.get("context_len", 0))
            prep([ctx] * n_reqs)
            return True

        def run(shape: dict, *, ring_prepared: bool = False) -> None:
            kwargs: dict[str, Any] = {
                "num_tokens": int(shape["num_tokens"]),
                "context_len": int(shape.get("context_len", 0)),
            }
            if shape.get("prefill"):
                kwargs["single_request_prefill"] = True
            elif shape.get("num_reqs") is not None:
                kwargs["profile_num_reqs"] = int(shape["num_reqs"])
            if shape.get("real_rows"):
                kwargs["real_rows"] = True
            if ring_prepared:
                self._real_ring_prepared = True
            try:
                self._dummy_run(**kwargs)
            finally:
                if ring_prepared:
                    self._real_ring_prepared = False

        for shape in shapes:
            for _ in range(warmup):
                run(shape)
        torch.cuda.synchronize()
        gc.collect()
        if (
            get_tensor_model_parallel_world_size() > 1
            and torch.distributed.is_initialized()
        ):
            tp_group = get_tp_group()
            cpu_group = getattr(tp_group, "cpu_group", None)
            if cpu_group is not None:
                torch.distributed.barrier(group=cpu_group)
        order: list[int] = []
        events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            with self.step_timing.collect() as timings:
                for replay in range(replays):
                    indices = range(len(shapes))
                    for index in indices if replay % 2 == 0 else reversed(indices):
                        for _ in range(settle):
                            run(shapes[index])
                        ring_ready = prepare_ring(shapes[index])
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        run(shapes[index], ring_prepared=ring_ready)
                        end.record()
                        events.append((start, end))
                        order.append(index)
            torch.cuda.synchronize()
        finally:
            if gc_was_enabled:
                gc.enable()
        results = [
            {
                "shape": shape,
                "real_rows": bool(shape.get("real_rows")),
                "step_ms": [],
                "forward_ms": [],
                "drafter_ms": [],
                "modes": [],
            }
            for shape in shapes
        ]
        for index, (start, end) in zip(order, events):
            # The whole dummy run on the stream: target, drafter and every gap
            # between their kernels.
            results[index]["step_ms"].append(start.elapsed_time(end))
        # The target/drafter split exists only when every run reached the drafter;
        # each timed run's sample follows its settle runs' samples.
        if len(timings) == len(order) * (settle + 1):
            for index, sample in zip(order, timings[settle :: settle + 1]):
                results[index]["forward_ms"].append(sample.forward_ms)
                results[index]["drafter_ms"].append(sample.drafter_ms)
                results[index]["modes"].append(
                    [sample.full_cudagraph, sample.num_target_tokens, sample.num_reqs]
                )
        return {
            "replays": replays,
            "warmup": warmup,
            "settle": settle,
            "shapes": results,
        }

    # A real-row prefill chunk of the context fill: the engine grid's prefill size.
    _REAL_CONTEXT_CHUNK = 8192
    # Real-row contexts are whole multiples of this, so every cache group's
    # blocks before the context's end are whole.
    _REAL_CONTEXT_ALIGN = 4096

    def _real_context_pool_layout(self) -> tuple[int, int]:
        bt = self.block_tables
        num_groups = len(bt.input_block_tables)
        usable = self.kv_cache_config.num_blocks - 1
        if usable < 1 or num_groups < 1:
            raise ValueError(
                "real_rows requires at least one KV cache group and non-null block"
            )
        share = max(usable // num_groups, 1)
        return usable, share

    @staticmethod
    def _real_context_pool_block(
        group: int, off: int, usable: int, share: int
    ) -> int:
        if off < 0 or off >= share:
            raise ValueError(
                f"real_rows KV block offset {off} exceeds group {group} share {share}"
            )
        return (group * share + off) % usable + 1

    def _snapshot_real_context_ring(self, depth: int) -> None:
        bt = getattr(self, "block_tables", None)
        if bt is None or getattr(self, "kv_cache_config", None) is None:
            return
        usable, share = self._real_context_pool_layout()
        snapshots: dict[int, dict[int, int]] = getattr(
            self, "_real_context_ring_snapshots", {}
        )
        offsets: dict[int, int] = getattr(self, "_real_context_ring_offsets", {})
        if depth in offsets:
            snap_off = offsets[depth]
        else:
            snap_off = 1 + len(offsets)
            offsets[depth] = snap_off
        group_map: dict[int, int] = {}
        copies: list[tuple[int, int]] = []
        for group, is_ring in enumerate(bt._slot_mapping_circular):
            if not is_ring:
                continue
            src = self._real_context_pool_block(group, 0, usable, share)
            dst = self._real_context_pool_block(group, snap_off, usable, share)
            group_map[group] = dst
            copies.append((src, dst))
        if copies and getattr(self, "kv_caches", None):
            copy_kv_cache_blocks_inplace(
                self.kv_caches, self.kv_cache_config.num_blocks, copies
            )
        snapshots[depth] = group_map
        self._real_context_ring_snapshots = snapshots
        self._real_context_ring_offsets = offsets

    def _prepare_real_row_ring_blocks(
        self, depths: list[int] | tuple[int, ...]
    ) -> None:
        bt = getattr(self, "block_tables", None)
        if bt is None or getattr(self, "kv_cache_config", None) is None:
            return
        snapshots: dict[int, dict[int, int]] = getattr(
            self, "_real_context_ring_snapshots", {}
        )
        if not snapshots:
            return
        usable, share = self._real_context_pool_layout()
        num_snapshots = len(snapshots)
        copies: list[tuple[int, int]] = []
        for group, is_ring in enumerate(bt._slot_mapping_circular):
            if not is_ring:
                continue
            for req, depth in enumerate(depths):
                snap = snapshots.get(int(depth), {}).get(group)
                if snap is None:
                    continue
                dst = self._real_context_pool_block(
                    group, 1 + num_snapshots + req, usable, share
                )
                copies.append((snap, dst))
        if copies and getattr(self, "kv_caches", None):
            copy_kv_cache_blocks_inplace(
                self.kv_caches, self.kv_cache_config.num_blocks, copies
            )

    def _fill_real_context(
        self,
        context_len: int,
        *,
        depths: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        """Write real-row prefix context up to ``context_len`` and snapshot ring
        KV state at every requested depth in ``depths``.

        Non-ring (paged) groups store immutable history in group offsets
        ``0 .. history_kv_blocks - 1``. Circular ring groups fill into offset
        ``0`` and snapshot each requested depth into its own read-only block
        (offsets ``1 .. len(depths)``) so every subsequent decode/grid step
        copies from the depth's immutable snapshot into per-request writable
        ring blocks (offsets ``1 + len(depths) + req``)."""
        target_depths = sorted(
            {
                int(d)
                for d in (
                    depths
                    if depths is not None
                    else ([context_len] if context_len > 0 else [])
                )
            }
        )
        if context_len < 0 or context_len % self._REAL_CONTEXT_ALIGN:
            raise ValueError(
                f"real_rows needs a context of whole {self._REAL_CONTEXT_ALIGN}-token "
                f"blocks, not {context_len}"
            )
        for d in target_depths:
            if d < 0 or d % self._REAL_CONTEXT_ALIGN:
                raise ValueError(
                    f"real_rows needs a context of whole {self._REAL_CONTEXT_ALIGN}-token "
                    f"blocks, not {d}"
                )
        max_len = max([context_len, *target_depths], default=0)
        self._real_context_max_len = max_len
        self._real_context_depths = set(target_depths)
        self._real_context_ring_snapshots = {}
        self._real_context_ring_offsets = {}

        if 0 in target_depths:
            self._snapshot_real_context_ring(0)

        offset = 0
        self._filling_real_context = True
        try:
            while offset < max_len:
                next_targets = [d for d in target_depths if d > offset]
                stop = next_targets[0] if next_targets else max_len
                step = min(self._REAL_CONTEXT_CHUNK, stop - offset)
                self._dummy_run(
                    num_tokens=step,
                    context_len=offset,
                    single_request_prefill=True,
                    real_rows=True,
                )
                offset += step
                if offset in target_depths:
                    self._snapshot_real_context_ring(offset)
        finally:
            self._filling_real_context = False

    def _real_dummy_rows(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        context_len: int | list[int] | tuple[int, ...],
    ) -> torch.Tensor:
        """Make a dummy batch's rows real, for the engine grid's ``real_rows``
        shapes, and return their slot mappings.

        Every request reads its depth's immutable paged history (offsets
        ``0 .. history_kv_blocks - 1``) and writes new tokens into strictly
        disjoint per-request tail blocks (offsets ``>= history_kv_blocks``) and
        its own isolated writable ring block (copied from the depth's snapshot),
        so concurrent requests and mixed-depth steps never clobber each other or
        corrupt saved history across ``fill_real_context=False`` repeats."""
        if self.pcp_manager is not None:
            raise ValueError("real_rows is not supported with context parallelism")
        bt = self.block_tables
        num_reqs = input_batch.num_reqs
        num_tokens = input_batch.num_tokens
        query_lens = [int(x) for x in input_batch.num_scheduled_tokens[:num_reqs]]
        query_len = input_batch.max_query_len or max(query_lens)
        if isinstance(context_len, (list, tuple)):
            if len(context_len) != num_reqs:
                raise ValueError(
                    f"context_len list length {len(context_len)} != num_reqs {num_reqs}"
                )
            req_depths = [
                max(min(int(d), self.max_model_len - q), 0)
                for d, q in zip(context_len, query_lens)
            ]
        else:
            clamped = max(min(int(context_len), self.max_model_len - query_len), 0)
            req_depths = [clamped] * num_reqs

        for d in req_depths:
            if d % self._REAL_CONTEXT_ALIGN:
                raise ValueError(
                    f"real_rows needs a context of whole {self._REAL_CONTEXT_ALIGN}-token "
                    f"blocks, not {d}"
                )

        filling = bool(getattr(self, "_filling_real_context", False))
        if not any(req_depths) or len(set(req_depths)) > 1:
            local_pos = np.arange(num_tokens, dtype=np.int64) - np.repeat(
                input_batch.query_start_loc_np[:num_reqs],
                input_batch.num_scheduled_tokens[:num_reqs],
            )
            depth_per_tok = np.repeat(
                np.asarray(req_depths, dtype=np.int64),
                input_batch.num_scheduled_tokens[:num_reqs],
            )
            input_batch.positions[:num_tokens].copy_(
                torch.from_numpy(depth_per_tok + local_pos)
            )

        usable, share = self._real_context_pool_layout()
        if filling:
            assert num_reqs == 1
            d0 = req_depths[0]
            q0 = query_lens[0]
            for group, (table, block_size, bpk, ring) in enumerate(
                zip(
                    block_tables,
                    bt.kernel_block_sizes,
                    bt.blocks_per_kv_block,
                    bt._slot_mapping_circular,
                )
            ):
                device = table.device
                if ring:
                    pool_id = self._real_context_pool_block(group, 0, usable, share)
                    k_ids = torch.arange(bpk, dtype=table.dtype, device=device) + (
                        pool_id * bpk
                    )
                    cols = min(bpk, table.shape[1])
                    table[0, :cols] = k_ids[:cols]
                else:
                    total_blocks = min(cdiv(d0 + q0, block_size), table.shape[1])
                    kv_blocks = cdiv(total_blocks, bpk)
                    if kv_blocks > share:
                        raise ValueError(
                            f"real_rows fill needs {kv_blocks} blocks > group {group} share {share}"
                        )
                    kv_ids = torch.tensor(
                        [
                            self._real_context_pool_block(group, off, usable, share)
                            for off in range(kv_blocks)
                        ],
                        dtype=torch.int64,
                        device=device,
                    )
                    kernel_ids = (
                        kv_ids.unsqueeze(1) * bpk
                        + torch.arange(bpk, dtype=torch.int64, device=device)
                    ).reshape(-1)
                    table[0, :total_blocks] = kernel_ids[:total_blocks].to(table.dtype)
        else:
            if not getattr(self, "_real_ring_prepared", False):
                self._prepare_real_row_ring_blocks(req_depths)
            num_snapshots = len(getattr(self, "_real_context_ring_snapshots", {}))
            max_hist_len = max(
                getattr(self, "_real_context_max_len", 0),
                max(req_depths, default=0),
            )
            for group, (table, block_size, bpk, ring) in enumerate(
                zip(
                    block_tables,
                    bt.kernel_block_sizes,
                    bt.blocks_per_kv_block,
                    bt._slot_mapping_circular,
                )
            ):
                device = table.device
                if ring:
                    if 1 + num_snapshots + num_reqs > share:
                        raise ValueError(
                            f"real_rows needs {1 + num_snapshots + num_reqs} ring blocks "
                            f"in group {group}, only {share} available"
                        )
                    cols = min(bpk, table.shape[1])
                    for req in range(num_reqs):
                        pool_id = self._real_context_pool_block(
                            group, 1 + num_snapshots + req, usable, share
                        )
                        k_ids = torch.arange(bpk, dtype=table.dtype, device=device) + (
                            pool_id * bpk
                        )
                        table[req, :cols] = k_ids[:cols]
                else:
                    hist_blocks = min(max_hist_len // block_size, table.shape[1])
                    hist_kv_blocks = cdiv(hist_blocks, bpk)
                    next_off = hist_kv_blocks
                    for req, (d, q) in enumerate(zip(req_depths, query_lens)):
                        if d % block_size:
                            raise ValueError(
                                f"real_rows context {d} splits a {block_size}-token block"
                            )
                        shared = min(d // block_size, table.shape[1])
                        total_blocks = min(cdiv(d + q, block_size), table.shape[1])
                        tail_blocks = max(total_blocks - shared, 0)
                        if shared > 0:
                            shared_kv = cdiv(shared, bpk)
                            hist_ids = torch.tensor(
                                [
                                    self._real_context_pool_block(
                                        group, off, usable, share
                                    )
                                    for off in range(shared_kv)
                                ],
                                dtype=torch.int64,
                                device=device,
                            )
                            hist_k = (
                                hist_ids.unsqueeze(1) * bpk
                                + torch.arange(bpk, dtype=torch.int64, device=device)
                            ).reshape(-1)
                            table[req, :shared] = hist_k[:shared].to(table.dtype)
                        if tail_blocks > 0:
                            tail_kv = cdiv(tail_blocks, bpk)
                            if next_off + tail_kv > share:
                                raise ValueError(
                                    f"real_rows needs {next_off + tail_kv} paged blocks "
                                    f"in group {group}, only {share} available"
                                )
                            tail_ids = torch.tensor(
                                [
                                    self._real_context_pool_block(
                                        group, next_off + k, usable, share
                                    )
                                    for k in range(tail_kv)
                                ],
                                dtype=torch.int64,
                                device=device,
                            )
                            tail_k = (
                                tail_ids.unsqueeze(1) * bpk
                                + torch.arange(bpk, dtype=torch.int64, device=device)
                            ).reshape(-1)
                            table[req, shared : shared + tail_blocks] = tail_k[
                                :tail_blocks
                            ].to(table.dtype)
                            next_off += tail_kv

        ids = getattr(self, "_real_dummy_token_ids", None)
        if ids is None:
            span = 1 << 20
            generator = torch.Generator().manual_seed(0)
            ids = torch.randint(
                1000,
                min(self.vocab_size, 100000),
                (span + self.input_buffers.input_ids.shape[0],),
                generator=generator,
                dtype=torch.int32,
            ).to(self.device)
            self._real_dummy_token_ids = ids
            self._real_dummy_block_counts = torch.tensor(
                [[table.shape[1]] * bt.max_num_reqs for table in bt.input_block_tables],
                dtype=torch.int32,
                device=self.device,
            )
        max_span = ids.shape[0] - self.input_buffers.input_ids.shape[0]
        if len(set(req_depths)) == 1 and num_reqs == 1:
            start = req_depths[0] % max_span
            input_batch.input_ids[:num_tokens].copy_(ids[start : start + num_tokens])
        else:
            q_starts = input_batch.query_start_loc_np
            for req, (d, q) in enumerate(zip(req_depths, query_lens)):
                s_dst = int(q_starts[req])
                s_src = d % max_span
                input_batch.input_ids[s_dst : s_dst + q].copy_(
                    ids[s_src : s_src + q]
                )
        input_batch.is_padding.fill_(False)

        tilelang_inputs.compute_slot_mappings(
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            bt._input_block_table_ptrs_i64,
            bt.block_table_strides,
            self._real_dummy_block_counts,
            bt.block_sizes_tensor,
            bt.kernel_block_sizes_tensor,
            bt.slot_mapping_enabled,
            bt.slot_mapping_circular,
            bt.group_cp_sizes,
            bt.slot_mappings,
            bt.cp_rank,
            bt.cp_size,
            bt.cp_interleave,
        )
        return bt.slot_mappings[:, : input_batch.num_tokens_after_padding]

    @torch.inference_mode()
    @step_eplb_after(is_dummy=True)
    def _dummy_run(
        self,
        num_tokens: int,
        profile_num_reqs: int | None = None,
        *args,
        skip_attn: bool = False,
        uniform_decode: bool = False,
        context_len: int = 0,
        skip_eplb: bool = False,
        is_profile: bool = False,
        valid_dummy_state_slots: bool = False,
        single_request_prefill: bool = False,
        profile_all_kv_cache_groups: bool = False,
        real_rows: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if skip_attn and not is_profile:
            raise ValueError(
                "skip_attn must only be True for initial memory profiling."
            )
        if real_rows and (skip_attn or is_profile or uniform_decode):
            raise ValueError("real_rows is for the engine grid's dummy steps only.")

        # Create a dummy scheduler output.
        num_reqs = (
            1
            if single_request_prefill
            else (
                profile_num_reqs
                if profile_num_reqs is not None
                else min(num_tokens, self.max_num_reqs)
            )
        )
        if not 1 <= num_reqs <= min(num_tokens, self.max_num_reqs):
            raise ValueError(
                f"Invalid dummy batch shape: {num_tokens=} {profile_num_reqs=}"
            )
        if uniform_decode:
            assert not single_request_prefill
            # HACK(lucas): for now since the worker is shared between MRV1 and MRV2,
            # and for spec-decode with MTP we want to make sure the dummy runs use
            # 1+num_speculative_tokens we use max here, this will likely be eventually
            # changed in the worker: https://github.com/vllm-project/vllm/pull/35243
            num_tokens = max(num_tokens, self.decode_query_len)
            num_reqs = num_tokens // self.decode_query_len
            assert num_tokens % self.decode_query_len == 0
        # Distribute the remainder evenly so no dummy request exceeds
        # ceil(num_tokens / num_reqs) <= max_model_len tokens.
        num_tokens_per_request = [
            num_tokens // num_reqs + (i >= num_reqs - num_tokens % num_reqs)
            for i in range(num_reqs)
        ]

        assert sum(num_tokens_per_request) == num_tokens
        num_scheduled_tokens = {
            f"_dummy_req_{i}": n for i, n in enumerate(num_tokens_per_request)
        }
        dummy_scheduler_output = SchedulerOutput.make_empty()
        dummy_scheduler_output.total_num_scheduled_tokens = num_tokens
        dummy_scheduler_output.num_scheduled_tokens = num_scheduled_tokens

        # Disable any use of KVConnector for dummy runs.
        self.kv_connector.set_disabled(True)

        # Get the intermediate tensors for the dummy run.
        intermediate_tensors = None
        if not self.is_first_pp_rank:
            assert self.intermediate_tensors is not None
            intermediate_tensors = self.intermediate_tensors[:num_tokens]

        max_loras = self.lora_config.max_loras if self.lora_config is not None else 0
        with self.maybe_dummy_run_with_lora(
            self.lora_config,
            num_scheduled_tokens=np.array(num_tokens_per_request, dtype=np.int32),
            num_sampled_tokens=None,
            remove_lora=True,
            num_active_loras=max_loras,
        ):
            # Execute the model.
            self.execute_model(
                dummy_scheduler_output,
                intermediate_tensors=intermediate_tensors,
                dummy_run=True,
                skip_attn_for_dummy_run=skip_attn,
                is_profile=is_profile,
                context_len=context_len,
                valid_dummy_state_slots=valid_dummy_state_slots,
                profile_all_kv_cache_groups=profile_all_kv_cache_groups,
                real_dummy_rows=real_rows,
            )
        self.kv_connector.set_disabled(False)

        # Non-last PP ranks don't produce output for sampling.
        if not self.is_last_pp_rank:
            return None, None

        assert self.execute_model_state is not None
        input_batch = self.execute_model_state.input_batch
        attn_metadata = self.execute_model_state.attn_metadata
        slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
        hidden_states = self.execute_model_state.hidden_states
        aux_hidden_states = self.execute_model_state.aux_hidden_states
        dp_sync = self.execute_model_state.dp_sync
        self.execute_model_state = None

        self.step_timing.forward_end()

        # dummy run the eagle speculator's propose to ensure DP/EP sync.
        if self.speculator is not None:
            assert self.sampler is not None
            self.step_timing.drafter_start()
            mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
            if self.speculator.supports_mm_inputs:
                mm_inputs = (
                    [],
                    torch.zeros(
                        input_batch.num_tokens,
                        dtype=torch.bool,
                        device="cpu",
                    ),
                )

            # Let the target override the hidden state fed to the drafter
            # (e.g. DeepSeek V4 MTP needs the pre-hc_head residual). The
            # target returns a persistent buffer sized at max_num_batched_tokens,
            # sliced to the active token count that propose() expects, or None
            # (no override: DS4.1 keeps no such buffer).
            spec_hidden_states = _mtp_target_states(self.model, hidden_states)
            if isinstance(self.sampler, GPUWatermarkSampler):
                self.speculator.prepare_watermarking(
                    self.sampler._get_contexts(input_batch.idx_mapping),
                    self.sampler.watermarking.gpu[input_batch.idx_mapping],
                )
            with use_workspace_lane(self._draft_workspace_lane):
                self.speculator.propose(
                    input_batch=input_batch,
                    attn_metadata=attn_metadata,
                    slot_mappings=slot_mappings_by_layer,
                    last_hidden_states=spec_hidden_states,
                    aux_hidden_states=aux_hidden_states,
                    num_sampled=torch.ones(
                        input_batch.num_reqs, dtype=torch.int32, device=self.device
                    ),
                    num_rejected=torch.zeros(
                        input_batch.num_reqs, dtype=torch.int32, device=self.device
                    ),
                    last_sampled=self.req_states.last_sampled_tokens,
                    next_prefill_tokens=self.req_states.next_prefill_tokens,
                    temperature=self.sampler.sampling_states.temperature.gpu,
                    seeds=self.sampler.sampling_states.seeds.gpu,
                    dp_sync=dp_sync,
                    dummy_run=True,
                    skip_attn_for_dummy_run=skip_attn,
                    mm_inputs=mm_inputs,
                    is_profile=is_profile,
                )
            self.step_timing.drafter_end()

        assert hidden_states is not None  # Last PP rank always has hidden_states
        sample_hidden_states = tilelang_inputs.gather_hidden_rows(
            hidden_states, input_batch.logits_indices
        )
        return hidden_states, sample_hidden_states

    @torch.inference_mode()
    def _dummy_sampler_run(self, hidden_states: torch.Tensor) -> None:
        num_reqs = hidden_states.shape[0]
        logits = self.model.compute_logits(hidden_states)
        dummy_input_batch = InputBatch.make_dummy(
            num_reqs, num_reqs, self.input_buffers
        )

        # NOTE(woosuk): During the initial memory profiling, the sampler may skip
        # top_k, top_p, and logprobs, using less GPU memory than what is possible
        # during actual execution.
        assert self.sampler is not None
        dummy_s_out = self.sampler(logits, dummy_input_batch)
        self._sampler_out_dtype = dummy_s_out.sampled_token_ids.dtype
        self._sampler_out_2d = dummy_s_out.sampled_token_ids.ndim == 2
        if self._greedy_verification_available():
            # Compile the greedy verification kernels before readiness, with the
            # live path's dtypes and strides.
            assert self.rejection_sampler is not None
            head = self._language_model().lm_head
            shard = head.shard_indices
            tp_size = get_tensor_model_parallel_world_size()
            pairs = vocab_parallel_pairs(
                self.model.compute_logits_local(hidden_states),
                shard.num_org_elements,
                shard.org_vocab_start_index,
                tp_size,
            )
            if hasattr(head, "tilelang_vocab_greedy") and (
                not hasattr(head, "multimax")
                or hasattr(head, "tilelang_vocab_greedy_multimax")
            ):
                use_multimax = hasattr(head, "tilelang_vocab_greedy_multimax")
                pairs = vocab_parallel_pairs_from_head(
                    head,
                    hidden_states,
                    shard.num_org_elements,
                    shard.org_vocab_start_index,
                    tp_size,
                    use_multimax=use_multimax,
                )
                if (
                    self.sink is not None
                    and self.sink.rejection
                    and hasattr(head, "packed_bf16_exponent_base")
                    and self.sink.num_candidates <= 16
                ):
                    dummy_drafts = self.input_buffers.input_ids[:num_reqs]
                    dummy_flags = torch.zeros(
                        num_reqs, dtype=torch.int8, device=self.device
                    )
                    cut_cols = self.sink.cut_cols(
                        dummy_flags,
                        dummy_drafts,
                        dummy_input_batch.cu_num_logits,
                        num_reqs,
                        shard.org_vocab_start_index,
                        shard.num_org_elements,
                    )
                    pairs, dummy_topk = vocab_parallel_pairs_from_head(
                        head,
                        hidden_states,
                        shard.num_org_elements,
                        shard.org_vocab_start_index,
                        tp_size,
                        cut_cols=cut_cols,
                        top_k=self.sink.num_candidates,
                        use_multimax=use_multimax,
                    )
                    dummy_sampled, dummy_num_sampled = greedy_rejection_sample(
                        pairs,
                        dummy_drafts,
                        dummy_input_batch.cu_num_logits,
                        self.rejection_sampler.num_speculative_steps,
                    )
                    self.sink.alternates_of_greedy_top_candidates(
                        dummy_topk,
                        dummy_input_batch.cu_num_logits,
                        dummy_num_sampled,
                        dummy_sampled,
                        tp_size,
                    )
            for steps in dict.fromkeys(
                (self.num_draft_steps, self.rejection_sampler.num_speculative_steps)
                if self.num_draft_steps > 0
                else (self.rejection_sampler.num_speculative_steps,)
            ):
                g_sampled, _ = greedy_rejection_sample(
                    pairs,
                    self.input_buffers.input_ids[:num_reqs],
                    dummy_input_batch.cu_num_logits,
                    steps,
                )
                self._greedy_out_dtype = g_sampled.dtype
        if self._sampled_verification_available():
            assert self.rejection_sampler is not None
            head = self._language_model().lm_head
            shard = head.shard_indices
            tp_size = get_tensor_model_parallel_world_size()
            local_logits = self.model.compute_logits_local(hidden_states)
            dummy_input_batch.ensure_expanded_idx_mapping(self.input_buffers)
            draft_sampled, pos = logits_rows(dummy_input_batch)
            for steps in dict.fromkeys(
                (self.num_draft_steps, self.rejection_sampler.num_speculative_steps)
                if self.num_draft_steps > 0
                else (self.rejection_sampler.num_speculative_steps,)
            ):
                sampled_rejection_sample_from_shards(
                    local_logits,
                    draft_sampled,
                    dummy_input_batch.cu_num_logits,
                    pos,
                    dummy_input_batch.idx_mapping,
                    dummy_input_batch.expanded_idx_mapping,
                    dummy_input_batch.expanded_local_pos,
                    self.sampler.sampling_states.temperature.gpu,
                    self.sampler.sampling_states.seeds.gpu,
                    self.rejection_sampler.num_speculative_steps,
                    shard.num_org_elements,
                    shard.org_vocab_start_index,
                    self.vocab_size,
                    tp_size,
                    kernel_steps=steps,
                    apply_temperature=True,
                )
            sample_tokens_from_shards(
                local_logits,
                dummy_input_batch.cu_num_logits,
                pos,
                dummy_input_batch.expanded_idx_mapping,
                self.sampler.sampling_states.temperature.gpu,
                self.sampler.sampling_states.seeds.gpu,
                shard.num_org_elements,
                shard.org_vocab_start_index,
                tp_size,
                apply_temperature=True,
            )

    @torch.inference_mode()
    def _dummy_pooler_run(self, hidden_states: torch.Tensor) -> None:
        assert self.pooling_runner is not None
        self.pooling_runner.dummy_pooler_run(hidden_states)

    def _reserve_profile_scratch(self) -> None:
        model_lanes: dict[int, set[int]] = {}
        lane_modules: list[tuple[torch.nn.Module, int]] = []
        for model, lane in (
            (self.get_model(), 0),
            (self.get_draft_model(), self._draft_workspace_lane),
        ):
            if model is not None:
                for module in model.modules():
                    model_lanes.setdefault(id(module), set()).add(lane)
                    if hasattr(module, "reserve_profile_scratch"):
                        lane_modules.append((module, lane))
        seen: set[tuple[int, int]] = set()
        candidates: list[tuple[object, int]] = [
            (module, lane)
            for module in self.compilation_config.static_forward_context.values()
            for lane in sorted(model_lanes.get(id(module), {0}))
        ]
        candidates.extend(lane_modules)
        draft_reserve_tokens = self.max_num_tokens
        if (
            self._draft_workspace_lane != 0
            and self.speculative_config is not None
            and self.speculative_config.use_dspark()
        ):
            num_spec = int(self.speculative_config.num_speculative_tokens or 1)
            draft_reserve_tokens = min(
                self.max_num_tokens, max(64, self.max_num_reqs * num_spec)
            )
        for module, lane in candidates:
            key = (id(module), lane)
            if key in seen:
                continue
            seen.add(key)
            reserve = getattr(module, "reserve_profile_scratch", None)
            if reserve is not None:
                reserve_tokens = (
                    draft_reserve_tokens
                    if (lane == self._draft_workspace_lane and lane != 0)
                    else self.max_num_tokens
                )
                with use_workspace_lane(lane):
                    if inspect.signature(reserve).parameters:
                        reserve(reserve_tokens)
                    else:
                        reserve()
        current_workspace_manager().reserve_by_lane()

    @torch.inference_mode()
    def profile_run(
        self, prepare_profile_state: Callable[[], None] | None = None
    ) -> None:
        self._reserve_profile_scratch()

        if self.supports_mm_inputs and self.is_first_pp_rank:
            mm_config = self.model_config.multimodal_config
            if mm_config is not None and not mm_config.skip_mm_profiling:
                mm_budget = MultiModalBudget(
                    self.vllm_config,
                    self.mm_registry,
                    enable_cache=False,
                )
                dummy_mm_inputs = get_dummy_encoder_profile_inputs(
                    self.mm_registry,
                    mm_budget,
                )
                self.model_state.encoder_runner.profile_encoder_cache(
                    dummy_mm_inputs, mm_budget
                )

        hidden_states, sample_hidden_states = self._dummy_run(
            self.max_num_tokens, skip_attn=True, is_profile=True
        )

        # Only run sampler/pooler on last PP rank (non-last ranks return None).
        if self.is_last_pp_rank:
            assert sample_hidden_states is not None
            if self.pooling_runner is None:
                self._dummy_sampler_run(sample_hidden_states)
            else:
                self._dummy_pooler_run(hidden_states)

        # The generic and DeepSeek-specific passes represent separate scheduler
        # steps. Release the generic outputs so KV admission uses the larger
        # transient peak instead of an unreachable sum of both passes.
        torch.accelerator.synchronize()
        del hidden_states, sample_hidden_states
        reclaim_uma_memory(synchronize=False)
        self._profile_deepseek_v4_attention(prepare_profile_state)
        current_workspace_manager().reserve_by_lane()
        self.reset_encoder_cache()
        gc.collect()
        trim_host_heap()

    @torch.inference_mode()
    def _profile_deepseek_v4_attention(
        self, prepare_profile_state: Callable[[], None] | None = None
    ) -> None:
        """Include the maximum DeepSeek V4 prefill peak in KV admission.

        The generic profile omits attention and distributes its token budget
        across requests. DeepSeek V4 can execute the complete scheduler token
        budget as one prefill, where query projection and auxiliary-stream
        indexer work overlap. Run that reachable shape while multimodal encoder
        outputs from ``profile_run`` remain resident. A minimal temporary cache
        makes attention executable without reserving the production KV pool.
        """
        if self.model_config.architecture not in {
            "DeepseekV4ForCausalLM",
            "DeepseekV4ForConditionalGeneration",
            "DeepseekV41ForCausalLM",
        }:
            return

        from vllm.v1.core.kv_cache_utils import get_kv_cache_groups

        # One block per KV cache group besides the null block: the groups
        # overlay the same memory, so a block shared by every group would let
        # one group read another's writes in its own format.
        groups = get_kv_cache_groups(self.vllm_config, self.get_kv_cache_spec())
        try:
            _init_minimal_kv_cache_for_profiling(self, num_blocks=1 + len(groups))
            if prepare_profile_state is not None:
                prepare_profile_state()
            self._dummy_run(
                self.max_num_tokens,
                skip_eplb=True,
                is_profile=True,
                single_request_prefill=True,
                profile_all_kv_cache_groups=True,
            )
            torch.accelerator.synchronize()
        finally:
            _teardown_profiling_state(self)

    @torch.inference_mode()
    def profile_glm_dcp_attention(
        self, prepare_profile_state: Callable[[], None] | None = None
    ) -> None:
        """Measure the GLM DCP query-gather peak before KV cache sizing.

        The general activation profile deliberately skips attention and splits
        its token budget across many requests. A GLM sparse-MLA prefill can put
        the complete scheduler budget in one request, causing the DCP query
        all-gather to require substantially more temporary memory. Bind a
        one-block split cache for that single request, prepare its bound kernel
        plans, then release the temporary cache before production allocation.
        """
        if (
            self.model_config.architecture != "Glm5NextForConditionalGeneration"
            or self.dcp_size <= 1
        ):
            return

        try:
            _init_minimal_kv_cache_for_profiling(self, num_blocks=1)
            if prepare_profile_state is not None:
                prepare_profile_state()
            self._dummy_run(
                self.max_num_tokens,
                context_len=self.dcp_size * self.cp_interleave,
                skip_eplb=True,
                is_profile=True,
                single_request_prefill=True,
                profile_all_kv_cache_groups=True,
            )
            torch.accelerator.synchronize()
        finally:
            _teardown_profiling_state(self)

    def post_kv_cache_wake_up(self) -> None:
        self.block_tables.init_block_table_layout_tensors()

    def reset_mm_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_mm_cache()

    def reset_encoder_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_encoder_cache()
        if self.pooling_runner is not None:
            self.pooling_runner.clear()

    @torch.inference_mode()
    def profile_cudagraph_memory(
        self, prepare_profile_state: Callable[[], None] | None = None
    ) -> int:
        """Estimate the GPU memory required to capture CUDA graphs."""
        return _profile_cudagraph_memory(self, prepare_profile_state)

    def needs_cudagraph_capture(self) -> bool:
        """Whether capture_model() has any CUDA graphs left to capture."""
        return (
            self.model_state.supports_mm_inputs
            and self.model_state.encoder_runner.has_cudagraph()
        ) or (
            self.cudagraph_manager is not None
            and self.cudagraph_manager.needs_capture()
        )

    @torch.inference_mode()
    def capture_model(self, *, profile_only: bool = False) -> int:
        assert self.cudagraph_manager is not None
        capture_encoder = (
            self.model_state.supports_mm_inputs
            and self.model_state.encoder_runner.has_cudagraph()
        )
        capture_decoder = self.cudagraph_manager.needs_capture()
        if not capture_encoder and not capture_decoder:
            logger.warning(
                "Skipping encoder and decoder CUDA graph capture. To enable "
                "encoder capture, ensure `cudagraph_mm_encoder` is enabled; "
                "to enable decoder capture, ensure `cudagraph_mode` is not `NONE`."
            )
            return 0

        compilation_counter.num_gpu_runner_capture_triggers += 1

        start_time = time.perf_counter()
        with freeze_gc_for_cudagraph_capture():
            torch.accelerator.empty_cache()
            trim_host_heap()
            start_free_gpu_memory = torch.accelerator.get_memory_info()[0]

            with self.maybe_setup_dummy_loras(self.lora_config):
                if capture_encoder:
                    self.model_state.encoder_runner.capture()

                if capture_decoder:
                    input_buffers = self.input_buffers
                    if self.pcp_manager is not None:
                        input_buffers = self.pcp_manager.input_buffers
                    self.cudagraph_manager.capture(
                        self.model,
                        self.model_state,
                        input_buffers,
                        self.intermediate_tensors,
                        self.block_tables,
                        self.attn_groups,
                        self.kv_cache_config,
                        pcp_manager=self.pcp_manager,
                        has_lora=self.lora_config is not None,
                        use_aux_hidden_state_outputs=self.use_aux_hidden_state_outputs,
                        lora_capture_hook=create_lora_capture_hook(
                            self.lora_config, self
                        ),
                    )
                    if self.speculator is not None:
                        torch.accelerator.empty_cache()
                        with use_workspace_lane(self._draft_workspace_lane):
                            self.speculator.capture()
                        torch.accelerator.empty_cache()
                    self.kv_connector.reset_capture_state()

        if (
            capture_decoder
            and self.adaptive_verification is not None
            and not profile_only
        ):
            gc.collect()
            torch.accelerator.empty_cache()
            trim_host_heap()
            with self.maybe_setup_dummy_loras(self.lora_config):
                self.adaptive_verification.warm_tail_shapes(
                    self._dummy_run,
                    self.cudagraph_manager.captured_token_counts(),
                )
                self.adaptive_verification.load_draft_budget_kernels()
                if self.speculator is not None:
                    est = getattr(self.speculator, "acceptance_estimator", None)
                    if est is not None and hasattr(est, "warmup_refit"):
                        est.warmup_refit()
            gc.collect()

        torch.accelerator.empty_cache()
        trim_host_heap()
        end_free_gpu_memory = torch.accelerator.get_memory_info()[0]

        if not profile_only:
            # Lock workspace to prevent resizing during execution. A resize after
            # capture frees the static cuda graph buffer.
            lock_workspace()
            # Debug mode only: carve-out checks begin after the last capture.
            display_carveout.start_checks()

        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        cuda_graph_size = start_free_gpu_memory - end_free_gpu_memory
        # This usually takes 5~20 seconds.
        logger.info(
            "Graph capturing finished in %.0f secs, took %.2f GiB",
            elapsed_time,
            cuda_graph_size / (1 << 30),
        )
        return cuda_graph_size

    def _get_weightless_glp(self):
        if self._weightless_glp_cached is False:
            model = getattr(self, "model", None)
            if model is None:
                return None
            glp = None
            for chain in (
                ("glp",),
                ("model", "glp"),
                ("language_model", "model", "glp"),
                ("language_model", "glp"),
            ):
                obj = model
                for attr in chain:
                    obj = getattr(obj, attr, None)
                    if obj is None:
                        break
                if obj is not None:
                    glp = obj
                    break
            self._weightless_glp_cached = glp
        return self._weightless_glp_cached

    def _prepare_weightless_glp_rows(
        self, input_batch: InputBatch, dummy_run: bool
    ) -> None:
        glp = self._get_weightless_glp()
        if glp is None:
            return
        if dummy_run or not self._weightless_steered_reqs:
            if (
                self._weightless_glp_dirty_len > 0
                and not torch.cuda.is_current_stream_capturing()
            ):
                glp.rows[: self._weightless_glp_dirty_len].zero_()
                self._weightless_glp_dirty_len = 0
            return
        req_ids = input_batch.req_ids
        num_reqs = len(req_ids)
        steered_flags = [
            req_id in self._weightless_steered_reqs for req_id in req_ids
        ]
        if not any(steered_flags):
            if self._weightless_glp_dirty_len > 0:
                glp.rows[: self._weightless_glp_dirty_len].zero_()
                self._weightless_glp_dirty_len = 0
            return
        num_tokens_padded = int(input_batch.num_tokens_after_padding)
        max_rows = int(glp.rows.shape[0])
        if num_tokens_padded > max_rows:
            raise RuntimeError(
                f"GLP rows buffer too small: need {num_tokens_padded}, "
                f"have {max_rows}"
            )
        if (
            self._weightless_glp_cpu is None
            or int(self._weightless_glp_cpu.shape[0]) < max_rows
        ):
            self._weightless_glp_cpu = torch.zeros(
                (max_rows,), dtype=torch.int32, pin_memory=True
            )
        mask_np = self._weightless_glp_cpu.numpy()
        mask_np[:num_tokens_padded] = 0
        qsl = input_batch.query_start_loc_np
        for i, is_steered in enumerate(steered_flags):
            if not is_steered:
                continue
            s = int(qsl[i])
            e = int(qsl[i + 1])
            if e > num_tokens_padded:
                raise RuntimeError(
                    f"GLP query_start_loc[{i + 1}]={e} exceeds "
                    f"num_tokens_after_padding={num_tokens_padded}"
                )
            if e > s:
                mask_np[s:e] = 1
        glp.rows[:num_tokens_padded].copy_(
            self._weightless_glp_cpu[:num_tokens_padded], non_blocking=True
        )
        if self._weightless_glp_dirty_len > num_tokens_padded:
            glp.rows[num_tokens_padded : self._weightless_glp_dirty_len].zero_()
        self._weightless_glp_dirty_len = num_tokens_padded

    def _remove_request(self, req_id: str) -> bool:
        # Call model_state.remove_request *before* req_states.remove_request
        # so the model_state can still look up the slot index.
        self.model_state.remove_request(req_id)
        req_idx = self.req_states.remove_request(req_id)
        if req_idx is None:
            return False
        self._no_empty_think_tok0[req_idx] = False
        self._weightless_steered_reqs.discard(req_id)
        if self.pooling_runner is not None:
            self.pooling_runner.remove_request(req_idx)
        if self.pp_handler is not None:
            self.pp_handler.on_req_idx_freed(req_idx)
        if self.encoder_cache is not None:
            self.encoder_cache.remove_request(req_id)
        if self.prompt_logprobs_worker is not None:
            self.prompt_logprobs_worker.remove_request(req_id)
        self.lora_state.remove_request(req_id)
        return True

    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:
        finished_req_ids = scheduler_output.finished_req_ids
        if self.pooling_runner is not None:
            # Preempted docs keep their query-use reservation until rescheduled.
            self.pooling_runner.on_requests_finished(finished_req_ids)
        preempted_req_ids = scheduler_output.preempted_req_ids
        if preempted_req_ids:
            finished_req_ids = finished_req_ids.union(preempted_req_ids)
        # Sorted so every TP rank frees request slots in the same order.
        # Features like batch-sharded sampling derive rank request ownership
        # from the slot index.
        for req_id in sorted(finished_req_ids):
            self._remove_request(req_id)

    def free_states(self, scheduler_output: SchedulerOutput) -> None:
        if self.encoder_cache is not None:
            for mm_hash in scheduler_output.free_encoder_mm_hashes:
                self.encoder_cache.free_encoder_cache(mm_hash)

    def update_pp_decode_requests(self):
        # For non-last PP ranks, update decode requests with sampler output from
        # the prior step in which they were scheduled (pp_size steps ago).
        if self.pp_handler is not None:
            outputs = self.pp_handler.get_prev_sampled_outputs(
                self.req_states.draft_tokens
            )
            if outputs is not None:
                self.postprocess_sampled(**outputs)

    @staticmethod
    def _sampling_params_disallow_ytree(
        sampling_params: "SamplingParams | None",
    ) -> bool:
        from vllm.v1.worker.gpu.spec_decode.ytree import sampling_params_disallow_ytree

        return sampling_params_disallow_ytree(sampling_params)

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        for new_req_data in scheduler_output.scheduled_new_reqs:
            assert new_req_data.prefill_token_ids is not None
            req_id = new_req_data.req_id

            # Streaming input update: request already exists from a prior
            # chunk. Remove old state so it can be cleanly re-added below
            # with the updated prompt_token_ids and mm_features.
            if req_id in self.req_states.req_id_to_index:
                prepare_update = getattr(
                    self.model_state, "prepare_streaming_update", None
                )
                if prepare_update is not None:
                    prepare_update(req_id)
            self._remove_request(req_id)

            prompt_len = new_req_data.prompt_len
            sampling_params = new_req_data.sampling_params
            self.req_states.add_request(
                req_id=req_id,
                prompt_len=prompt_len,
                all_token_ids=new_req_data.prefill_token_ids,
                num_computed_tokens=new_req_data.num_computed_tokens,
                max_tokens=sampling_params.max_tokens if sampling_params else 1,  # type: ignore[arg-type]
            )
            req_index = self.req_states.req_id_to_index[req_id]
            if sampling_params is not None:
                from vllm import weightless

                if weightless.is_marked(sampling_params):
                    self._weightless_steered_reqs.add(req_id)
            if self._think_start_id is not None:
                toks = new_req_data.prefill_token_ids
                self._no_empty_think_tok0[req_index] = bool(
                    toks and len(toks) == prompt_len and toks[-1] == self._think_start_id
                )
            if self.adaptive_verification is not None:
                self.adaptive_verification.add_request(req_index)
            if self.copy_drafter is not None:
                # A slot's copy state starts afresh with each request it holds.
                self.copy_drafter.add_request(req_index)
            if self.ytree_manager is not None:
                self.ytree_manager.add_request(
                    req_index,
                    disallow_tree=self._sampling_params_disallow_ytree(sampling_params),
                )

            if self.pooling_runner is not None:
                assert new_req_data.pooling_params is not None
                self.pooling_runner.add_request(
                    req_id,
                    req_index,
                    new_req_data.pooling_params,
                    new_req_data.prompt_token_ids,
                )

            if self.encoder_cache is not None:
                self.encoder_cache.add_request(req_id, new_req_data.mm_features)

            self.model_state.add_request(req_index, new_req_data)
            if self.boundary_checkpoint_state is not None:
                self.boundary_checkpoint_state.add_request(req_index, new_req_data)
            self.block_tables.append_block_ids(
                req_index, new_req_data.block_ids, overwrite=True
            )
            self.lora_state.add_request(req_id, req_index, new_req_data.lora_request)

            if self.is_last_pp_rank and new_req_data.sampling_params is not None:
                assert self.sampler is not None
                self.sampler.add_request(
                    req_index, prompt_len, new_req_data.sampling_params
                )
                self._stage_req_stoch_mtp_eligibility(
                    req_index, new_req_data.sampling_params
                )
                assert self.prompt_logprobs_worker is not None
                self.prompt_logprobs_worker.add_request(
                    req_id, req_index, new_req_data.sampling_params
                )

        if scheduler_output.scheduled_new_reqs:
            self.req_states.apply_staged_writes()
            self.model_state.apply_staged_writes()
            if self.adaptive_verification is not None:
                self.adaptive_verification.apply_staged_writes()
            if self.copy_drafter is not None:
                self.copy_drafter.apply_staged_writes()
            if self.ytree_manager is not None:
                self.ytree_manager.apply_staged_writes()
            if self.sampler is not None:
                self.sampler.apply_staged_writes()
                self._flush_stoch_mtp_eligibility()

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        # Add new blocks and update num_computed_tokens for the existing requests.
        reqs = scheduler_output.scheduled_cached_reqs
        table_updates = scheduler_output.block_table_updates or {}
        for req_id, block_ids in table_updates.items():
            if (idx := self.req_states.req_id_to_index.get(req_id)) is not None:
                self.block_tables.append_block_ids(idx, block_ids, overwrite=True)
        num_computed_tokens_np = self.req_states.num_computed_tokens_np
        for req_id, num_computed_tokens, req_new_block_ids in zip(
            reqs.req_ids, reqs.num_computed_tokens, reqs.new_block_ids
        ):
            req_index = self.req_states.req_id_to_index[req_id]
            num_computed_tokens_np[req_index] = num_computed_tokens
            if req_new_block_ids is not None and req_id not in table_updates:
                self.block_tables.append_block_ids(
                    req_index, req_new_block_ids, overwrite=False
                )

        # Update CPU num_computed_prefill_tokens.
        np.minimum(
            self.req_states.num_computed_tokens_np,
            self.req_states.prefill_len.np,
            out=self.req_states.num_computed_prefill_tokens,
        )

        # Zero GPU memory for freshly allocated cache blocks to prevent
        # stale NaN/data from corrupting attention or SSM computation.
        if scheduler_output.new_block_ids_to_zero_by_group:
            assert self.kv_block_zeroer is not None
            self.kv_block_zeroer.zero_block_ids_by_group(
                scheduler_output.new_block_ids_to_zero_by_group
            )
        elif scheduler_output.new_block_ids_to_zero:
            assert self.kv_block_zeroer is not None
            self.kv_block_zeroer.zero_block_ids(scheduler_output.new_block_ids_to_zero)

        # Apply copy-on-write block copies for partial prefix-cache hits, after
        # zeroing new blocks and before the forward pass reads them.
        if scheduler_output.kv_cache_block_copies:
            copy_kv_cache_blocks_inplace(
                self.kv_caches,
                self.kv_cache_config.num_blocks,
                scheduler_output.kv_cache_block_copies,
            )

        if self.sampler is not None or self.ytree_manager is not None:
            forced_req_ids = scheduler_output.force_thinking_end_req_ids
            forced_indices = (
                {
                    idx
                    for req_id in forced_req_ids
                    if (idx := self.req_states.req_id_to_index.get(req_id))
                    is not None
                }
                if forced_req_ids
                else set()
            )
            if self.ytree_manager is not None:
                if self.ytree_manager.set_forced_disallow_requests(forced_indices):
                    self.ytree_manager.apply_staged_writes()
            if self.sampler is not None:
                newly_forced = self.sampler.set_forced_thinking_end(forced_indices)
                if newly_forced:
                    for idx in newly_forced:
                        self._stage_req_stoch_mtp_eligibility(idx, None)
                    self._flush_stoch_mtp_eligibility()
                if newly_forced and self.copy_drafter is not None:
                    for idx in newly_forced:
                        self.copy_drafter.add_request(idx)
                    self.copy_drafter.apply_staged_writes()

    def gather_batch_req_state(
        self, scheduler_output: SchedulerOutput, dummy_run: bool
    ) -> tuple["BatchReqState | None", int | None]:
        """Gather CPU request state for the scheduled batch, in batch order.
        Returns (batch_state, uniform_decode_token_count)
        """
        num_tokens_per_req = scheduler_output.num_scheduled_tokens
        num_reqs = len(num_tokens_per_req)
        num_toks = scheduler_output.total_num_scheduled_tokens
        max_query_len = max(scheduler_output.num_scheduled_tokens.values())

        if dummy_run:
            # Dummy batches are uniform by construction.
            return None, get_uniform_decode_token_count(
                num_reqs, num_toks, max_query_len, has_prefill=False
            )

        draft_tokens = self._drafter_spec_tokens(scheduler_output)
        # batch_idx -> req_id
        req_ids = sort_batch_req_ids(
            num_tokens_per_req, draft_tokens, self.uniform_decode_query_len
        )

        numtoks_iter = map(num_tokens_per_req.__getitem__, req_ids)
        num_scheduled_tokens = np.fromiter(numtoks_iter, dtype=np.int32, count=num_reqs)

        idx_mapping_iter = map(self.req_states.req_id_to_index.__getitem__, req_ids)
        idx_mapping_np = np.fromiter(idx_mapping_iter, dtype=np.intp, count=num_reqs)
        prefill_len_np = self.req_states.prefill_len.np[idx_mapping_np]
        num_computed_prefill_tokens_np = self.req_states.num_computed_prefill_tokens[
            idx_mapping_np
        ]
        is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np

        if self.adaptive_verification is not None and draft_tokens:
            num_toks = self.adaptive_verification.get_num_tokens(
                num_tokens_per_req, draft_tokens
            )

        batch_state = BatchReqState(
            req_ids=req_ids,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_toks,
            idx_mapping_np=idx_mapping_np,
            prefill_len_np=prefill_len_np,
            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
            is_prefilling_np=is_prefilling_np,
            has_prefill=bool(is_prefilling_np.any()),
        )
        return batch_state, get_uniform_decode_token_count(
            num_reqs, num_toks, max_query_len, batch_state.has_prefill
        )

    def _maybe_ernie_l42_trim_context(
        self, input_batch: InputBatch, dummy_run: bool
    ):
        if (
            dummy_run
            or input_batch.cudagraph_capture
            or not self.is_last_pp_rank
            or self.pcp_manager is not None
            or not input_batch.has_prefill
            or not bool(input_batch.is_prefilling_np.all())
            or input_batch.num_tokens <= 256
            or input_batch.num_tokens != input_batch.num_tokens_after_padding
        ):
            return None
        inner = getattr(self.model, "model", self.model)
        if not getattr(inner, "_supports_l42_trim", False):
            return None
        if getattr(inner, "_mtp_hidden_buffer", None) is not None:
            return None
        if (
            self.prompt_logprobs_worker is not None
            and self.prompt_logprobs_worker.uses_prompt_logprobs[
                input_batch.idx_mapping_np
            ].any()
        ):
            return None
        from vllm.models.ernie5_5.nvidia.sp_prefill import (
            _L42_TRIM_ENABLED,
            ErnieL42TrimPlan,
            ernie_l42_trim_context,
        )

        if not _L42_TRIM_ENABLED:
            return None
        num_reqs = input_batch.num_reqs
        qsl = input_batch.query_start_loc_np
        is_pref = input_batch.is_prefilling_np
        pref_lens = input_batch.prefill_len_np
        comp_pref = input_batch.num_computed_prefill_tokens_np
        tail_w = 128 if self.use_aux_hidden_state_outputs else 1
        kept_list: list[int] = []
        for r in range(num_reqs):
            q_start = int(qsl[r])
            q_end = int(qsl[r + 1])
            if not bool(is_pref[r]):
                kept_list.extend(range(q_start, q_end))
                continue
            prompt_len = int(pref_lens[r])
            computed = int(comp_pref[r])
            floor_pos = max(0, prompt_len - tail_w)
            keep_start = q_start + max(0, floor_pos - computed)
            if keep_start < q_end:
                kept_list.extend(range(keep_start, q_end))
        if len(kept_list) > input_batch.num_tokens // 2:
            return None
        kept_idx = torch.tensor(kept_list, dtype=torch.int64, device=self.device)
        plan = ErnieL42TrimPlan(
            kept_idx=kept_idx,
            kept_tuple=tuple(kept_list),
            num_tokens=input_batch.num_tokens,
            is_intermediate=(len(kept_list) == 0),
        )
        return ernie_l42_trim_context(plan)

    def _build_moe_prefill_metadata(
        self, input_batch: InputBatch
    ) -> MoEPrefillMetadata | None:
        if not self._b12x_a4_prefill_enabled:
            return None
        from vllm.utils.b12x import build_moe_prefill_metadata

        return build_moe_prefill_metadata(
            input_batch.num_tokens_after_padding,
            input_batch.query_start_loc_np[: input_batch.num_reqs + 1],
            input_batch.num_computed_tokens_np,
            self.req_states.prompt_len.np[input_batch.idx_mapping_np],
        )

    def prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        batch_req_state: "BatchReqState",
        batch_desc: BatchExecutionDescriptor,
    ) -> InputBatch:
        num_tokens = batch_req_state.num_tokens
        num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
        assert num_tokens > 0
        if envs.VLLM_MOE_SKIP_PADDING:
            # Mark trailing cudagraph-padding rows so kernels can skip work for
            # them when supported.
            tilelang_inputs.padding_rows(
                self.input_buffers.is_padding, num_tokens, num_tokens_after_padding
            )

        req_ids = batch_req_state.req_ids
        num_scheduled_tokens_np = batch_req_state.num_scheduled_tokens
        idx_mapping_np = batch_req_state.idx_mapping_np
        idx_mapping = async_tensor_h2d(idx_mapping_np, device=self.device)
        num_reqs = len(req_ids)

        if self.sink is not None:
            self._set_sink_decoding(scheduler_output, batch_req_state)

        # Get the number of draft tokens for each request.
        draft_tokens = self._drafter_spec_tokens(scheduler_output)
        num_draft_tokens_per_req = None
        adaptive_verification = None
        if not draft_tokens:
            # No draft token scheduled (common case).
            total_num_draft_tokens = 0
            total_num_logits = num_reqs
            cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int32)
            cu_num_logits = self.input_buffers.one_logit_cu[: num_reqs + 1]
            expanded_idx_mapping = idx_mapping
            expanded_local_pos = self.input_buffers.zero_local_pos[:num_reqs]
        else:
            num_draft_tokens_per_req = np.fromiter(
                (len(draft_tokens.get(req_id, ())) for req_id in req_ids),
                dtype=np.int32,
                count=num_reqs,
            )
            num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
            total_num_draft_tokens = int(num_draft_tokens_per_req.sum())
            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
            num_logits = num_draft_tokens_per_req + num_bonus_tokens
            # combine_sampled_and_draft_tokens places a request's logits rows
            # at [query_end - num_logits, query_end). Fewer query rows than
            # that would silently select the preceding request's hidden states.
            assert (num_scheduled_tokens_np >= num_logits).all()
            adaptive_verification = self.adaptive_verification
            if adaptive_verification is not None or total_num_logits != num_tokens:
                cu_num_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
                cu_num_logits_np[0] = 0
                np.cumsum(num_logits, out=cu_num_logits_np[1:])
                if adaptive_verification is None:
                    cu_num_logits = async_tensor_h2d(
                        cu_num_logits_np, device=self.device
                    )

        num_scheduled_tokens_upper_bound = num_scheduled_tokens_np
        self._cu_num_logits_np_exact = True
        if adaptive_verification is not None:
            # num_scheduled_tokens represents the draft budget evenly distributed across
            # all verification requests, `reallocate_drafts` will unevenly assign the
            # draft budget to requests on the GPU side only.
            batch_budget = getattr(adaptive_verification, "_batch_budget", None)
            num_drafts_total = int(num_draft_tokens_per_req.sum())
            if batch_budget is not None and 0 < batch_budget[2] < num_drafts_total:
                self._cu_num_logits_np_exact = False
            num_scheduled_tokens_np, cu_num_logits_np = (
                adaptive_verification.compact_batch(
                    num_draft_tokens_per_req,
                    num_scheduled_tokens_np,
                    cu_num_logits_np,
                )
            )

        # Get query_start_loc.
        # num_reqs_padded is None for PIECEWISE graphs (no request padding needed)
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        query_start_loc = self.input_buffers.query_start_loc
        if adaptive_verification is None:
            query_start_loc_np = np.empty(self.max_num_reqs + 1, dtype=np.int32)
            query_start_loc_np[0] = 0
            np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1 : num_reqs + 1])
            # Pad for full CUDA graph mode.
            # Some attention backends like FA3 require query_start_loc to be non-decreasing.
            query_start_loc_np[num_reqs + 1 :] = num_tokens
            async_tensor_h2d(query_start_loc_np, out=query_start_loc)
        else:
            query_start_loc_np = np.empty(num_reqs_padded + 1, dtype=np.int32)
            query_start_loc_np[0] = 0
            np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1 : num_reqs + 1])
            query_start_loc_np[num_reqs + 1 :] = num_tokens
        if (
            draft_tokens
            and adaptive_verification is None
            and total_num_logits == num_tokens
        ):
            cu_num_logits_np = query_start_loc_np[: num_reqs + 1]
            cu_num_logits = query_start_loc[: num_reqs + 1]
        deferred_expand_max_len: int | None = None
        if adaptive_verification is not None:
            (
                cu_num_logits,
                query_start_loc,
                total_num_draft_tokens,
                expanded_idx_mapping,
                expanded_local_pos,
            ) = adaptive_verification.reallocate_drafts(req_ids, idx_mapping)
            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
        elif draft_tokens:
            if self.pcp_manager is None and self._batch_verifies_greedily(
                idx_mapping_np,
                num_reqs,
                total_num_draft_tokens,
                scheduler_output.has_structured_output_requests,
            ):
                expanded_idx_mapping = idx_mapping
                expanded_local_pos = self.input_buffers.zero_local_pos[:num_reqs]
                deferred_expand_max_len = self.decode_query_len
            else:
                expanded_idx_mapping, expanded_local_pos = expand_idx_mapping(
                    idx_mapping,
                    total_num_logits,
                    cu_num_logits,
                    self.decode_query_len,
                    out=(
                        self.input_buffers.expanded_idx_mapping,
                        self.input_buffers.expanded_local_pos,
                    ),
                )
        query_start_loc_np = query_start_loc_np[: num_reqs_padded + 1]
        query_start_loc = query_start_loc[: num_reqs_padded + 1]

        # Get prefill tokens if any.
        if batch_req_state.has_prefill:
            prepare_prefill_inputs(
                self.input_buffers.input_ids,
                self.req_states.next_prefill_tokens,
                idx_mapping,
                query_start_loc,
                self.req_states.all_token_ids.gpu,
                self.req_states.prefill_len.gpu,
                self.req_states.num_computed_tokens.gpu,
            )

        # Prepare positions and seq_lens.
        prepare_pos_seq_lens(
            idx_mapping,
            query_start_loc,
            self.req_states.num_computed_tokens.gpu,
            self.input_buffers.positions,
            self.input_buffers.seq_lens,
        )
        seq_lens = self.input_buffers.seq_lens[:num_reqs_padded]

        # Dead verification rows (SPARK_DS41F_DSPARK_DEAD_ROWS_TAU) are marked inside
        # the draft combine; sample() clamps committed tokens to live rows.
        from vllm.v1.worker.gpu.spec_decode.ytree import (
            YTREE_MAX_TOKENS,
            spark_ytree_enabled,
            spark_ytree_max_reqs,
        )

        use_ytree_mask = (
            self.ytree_manager is not None
            and spark_ytree_enabled()
            and num_reqs_padded <= spark_ytree_max_reqs()
            and num_tokens_after_padding <= YTREE_MAX_TOKENS
        )
        dead_rows = None
        if adaptive_verification is not None and self.batch_sharder is None:
            dead_rows = adaptive_verification.dead_row_args(
                self.input_buffers.is_padding, num_reqs
            )
        self._dead_row_cut = dead_rows.cut if dead_rows is not None else None

        # Some input token ids are directly read from the last sampled tokens
        # and draft tokens. Also, get the logits indices to sample tokens from.
        if adaptive_verification is not None:
            max_step_drafts = adaptive_verification.step_steps
        elif num_draft_tokens_per_req is not None:
            max_step_drafts = int(num_draft_tokens_per_req.max(initial=0))
        else:
            max_step_drafts = 0
        step_draft_steps = (
            self.num_draft_steps
            if 0 < self.num_draft_steps < self.req_states.draft_tokens.shape[-1]
            and max_step_drafts <= self.num_draft_steps
            else self.req_states.draft_tokens.shape[-1]
        )
        self._step_draft_steps = step_draft_steps
        logits_indices = combine_sampled_and_draft_tokens(
            self.input_buffers.input_ids,
            idx_mapping,
            self.req_states.last_sampled_tokens,
            query_start_loc,
            seq_lens,
            self.req_states.prefill_len.gpu,
            self.req_states.draft_tokens[:, :step_draft_steps],
            cu_num_logits,
            total_num_logits,
            self.model_state.num_new_sampled_tokens_per_step,
            dead_rows=dead_rows,
            out=self.input_buffers.logits_indices,
        )

        fast_prefill = None
        if self.fast_prefill is not None:
            fast_prefill = self.fast_prefill.prepare(
                logits_indices,
                num_reqs,
                cu_num_logits_np,
                batch_req_state.has_prefill,
                batch_desc,
            )

        # CPU upper bound on seq_lens; padded entries left at zero.
        num_computed_tokens_np = self.req_states.num_computed_tokens_np[idx_mapping_np]
        seq_lens_cpu_upper_bound_np = np.zeros(num_reqs_padded, dtype=np.int32)
        np.add(
            num_computed_tokens_np,
            num_scheduled_tokens_upper_bound,
            out=seq_lens_cpu_upper_bound_np[:num_reqs],
        )
        seq_lens_cpu_upper_bound = torch.from_numpy(seq_lens_cpu_upper_bound_np)

        prompt_lens = None
        if self.model_config.rswa_window is not None:
            # prompt_lens is only used in R-SWA case.
            prompt_lens = self.req_states.prompt_len.gpu[idx_mapping]

        input_batch = InputBatch(
            req_ids=req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_idx_mapping=expanded_idx_mapping,
            expanded_local_pos=expanded_local_pos,
            num_scheduled_tokens=num_scheduled_tokens_upper_bound,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens_after_padding,
            num_draft_tokens=total_num_draft_tokens,
            num_draft_tokens_per_req=num_draft_tokens_per_req,
            query_start_loc=query_start_loc,
            query_start_loc_np=query_start_loc_np,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=None,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=batch_req_state.prefill_len_np,
            num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,
            is_prefilling_np=batch_req_state.is_prefilling_np,
            has_prefill=batch_req_state.has_prefill,
            input_ids=self.input_buffers.input_ids[:num_tokens_after_padding],
            positions=self.input_buffers.positions[:num_tokens_after_padding],
            is_padding=self.input_buffers.is_padding[:num_tokens_after_padding],
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
            has_structured_output_reqs=scheduler_output.has_structured_output_requests,
            prompt_lens=prompt_lens,
            fast_prefill=fast_prefill,
            uniform_decode_graph=(
                batch_desc.cg_mode == CUDAGraphMode.FULL
                and batch_desc.uniform_token_count is not None
            ),
            max_query_len=(
                int(num_scheduled_tokens_upper_bound.max())
                if adaptive_verification is not None
                else None
            ),
            tree_mask=(
                self.input_buffers.tree_mask[:num_tokens_after_padding]
                if use_ytree_mask
                else None
            ),
        )
        input_batch = pcp.maybe_partition_pcp_batch(
            self.pcp_manager,
            input_batch,
            batch_desc,
        )
        if deferred_expand_max_len is not None:
            input_batch._deferred_expand_max_len = deferred_expand_max_len
        if (
            adaptive_verification is None
            and self.pcp_manager is None
            and total_num_logits == num_tokens
        ):
            input_batch._logits_rows_contiguous = True
        return input_batch

    def prepare_attn(
        self, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        if self.pcp_manager is not None:
            return self.pcp_manager.prepare_attn(input_batch)

        # Block tables: num_kv_cache_groups x [num_reqs_padded, max_num_blocks].
        block_tables = self.block_tables.gather_block_tables(
            input_batch.idx_mapping,
            num_reqs_padded=input_batch.num_reqs_after_padding,
        )
        # Slot mappings: [num_kv_cache_groups, num_tokens_padded].
        # Kernel pads beyond num_tokens with PAD_SLOT_ID.
        slot_mappings = self.block_tables.compute_slot_mappings(
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            num_tokens_padded=input_batch.num_tokens_after_padding,
        )
        return block_tables, slot_mappings

    def prepare_dummy_attn(
        self, input_batch: InputBatch, valid_state_slots: bool = False
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        num_reqs_padded = input_batch.num_reqs_after_padding
        block_table_provider = self.pcp_manager or self.block_tables
        block_tables = block_table_provider.get_dummy_block_tables(num_reqs_padded)
        if valid_state_slots:
            state_slots = torch.arange(
                1,
                num_reqs_padded + 1,
                dtype=torch.int32,
                device=self.device,
            )
            for block_table in block_tables:
                block_table[:, 0].copy_(state_slots)
        slot_mappings = pcp.maybe_get_pcp_dummy_slot_mappings(
            self.pcp_manager, self.block_tables, input_batch.num_tokens
        )
        return block_tables, slot_mappings

    def _consume_no_empty_think_reqs(
        self, input_batch: InputBatch
    ) -> list[int] | None:
        """Return batch-local request indices finishing prefill on this step
        whose prompt opened ``<ernie:think>``, and clear their Token-0 guard."""
        if (
            self._think_end_id is None
            or input_batch.num_reqs == 0
            or not input_batch.has_prefill
        ):
            return None
        idx_np = input_batch.idx_mapping_np
        if not bool(self._no_empty_think_tok0[idx_np].any()):
            return None
        qsl = input_batch.query_start_loc_np
        comp_pref = input_batch.num_computed_prefill_tokens_np
        pref_lens = input_batch.prefill_len_np
        ban_reqs: list[int] = []
        for r in range(input_batch.num_reqs):
            req_idx = int(idx_np[r])
            if not self._no_empty_think_tok0[req_idx]:
                continue
            q_len = int(qsl[r + 1]) - int(qsl[r])
            if int(comp_pref[r]) + q_len >= int(pref_lens[r]):
                ban_reqs.append(r)
                self._no_empty_think_tok0[req_idx] = False
        return ban_reqs or None

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        sink_flags = None
        if self.sink is not None and input_batch.num_reqs > 0:
            sink_flags = self._sink_flags(input_batch)

        shard_metadata = None
        global_input_batch = input_batch
        no_empty_think_reqs: list[int] | None = None
        if self.batch_sharder is not None:
            input_batch.ensure_expanded_idx_mapping(self.input_buffers)
            # Shard the inputs along the batch dimension to sample in parallel
            # across TP ranks.
            input_batch, sorted_logits_indices, grammar_output, shard_metadata = (
                self.batch_sharder.shard_sampler_inputs(input_batch, grammar_output)
            )
            # The hidden states must be gathered in rank-owner-sorted order
            # before computing the partial-vocab logits, so that the all-to-all
            # produces full-vocab logits for just the locally-owned requests.
            sample_hidden_states = hidden_states[sorted_logits_indices]
            local_logits = self.model.compute_logits_local(sample_hidden_states)
            logits = all_to_all_logits(local_logits, shard_metadata)
            logits = logits[:, : self.vocab_size]
            no_empty_think_reqs = self._consume_no_empty_think_reqs(input_batch)
        else:
            if input_batch._logits_rows_contiguous:
                sample_hidden_states = hidden_states[
                    : input_batch.logits_indices.shape[0]
                ]
            else:
                sample_hidden_states = tilelang_inputs.gather_hidden_rows(
                    hidden_states, input_batch.logits_indices
                )
            no_empty_think_reqs = self._consume_no_empty_think_reqs(input_batch)
            has_ytree = input_batch._ytree_batch is not None
            has_sink_rej = self.sink is not None and self.sink.rejection
            if (
                (not has_ytree or not has_sink_rej)
                and no_empty_think_reqs is None
                and self._verifies_greedily(input_batch, grammar_output)
            ):
                output = self._verify_greedily(
                    sample_hidden_states, input_batch, sink_flags
                )
                if sink_flags is not None:
                    self._apply_sink(output, input_batch, sink_flags)
                assert output.num_sampled is not None
                assert output.num_rejected is not None
                return output, output.num_sampled, output.num_rejected
            input_batch.ensure_expanded_idx_mapping(self.input_buffers)
            batch_has_stoch_mtp = self._batch_has_stoch_mtp(input_batch)
            if (
                not has_ytree
                and no_empty_think_reqs is None
                and not batch_has_stoch_mtp
                and getattr(self, "_verifies_from_shards", lambda ib, go, sf: False)(
                    input_batch, grammar_output, sink_flags
                )
            ):
                output = self._verify_from_shards(sample_hidden_states, input_batch)
                if sink_flags is not None:
                    self._apply_sink(output, input_batch, sink_flags)
                assert output.num_sampled is not None
                assert output.num_rejected is not None
                return output, output.num_sampled, output.num_rejected
            if no_empty_think_reqs is None and self._samples_greedy_exact_screen(
                sample_hidden_states, input_batch, grammar_output, sink_flags
            ):
                screen_out = self._sample_greedy_exact_screen(
                    sample_hidden_states, input_batch
                )
                if screen_out is not None:
                    if sink_flags is not None:
                        self._apply_sink(screen_out, input_batch, sink_flags)
                    assert screen_out.num_sampled is not None
                    assert screen_out.num_rejected is not None
                    return screen_out, screen_out.num_sampled, screen_out.num_rejected
            if no_empty_think_reqs is None and getattr(
                self, "_samples_from_shards", lambda ib, go, sf: False
            )(input_batch, grammar_output, sink_flags):
                output = self._sample_from_shards(sample_hidden_states, input_batch)
                if sink_flags is not None:
                    self._apply_sink(output, input_batch, sink_flags)
                assert output.num_sampled is not None
                assert output.num_rejected is not None
                return output, output.num_sampled, output.num_rejected
            if (
                not has_ytree
                and no_empty_think_reqs is None
                and self._uses_safeprefix_topp(
                    sample_hidden_states, input_batch, grammar_output, sink_flags
                )
            ):
                output = self._verify_or_sample_safeprefix_topp(
                    sample_hidden_states, input_batch
                )
                assert output.num_sampled is not None
                assert output.num_rejected is not None
                return output, output.num_sampled, output.num_rejected
            if (
                not has_ytree
                and no_empty_think_reqs is None
                and not batch_has_stoch_mtp
                and getattr(
                    self, "_samples_split_from_shards", lambda ib, go, sf: False
                )(input_batch, grammar_output, sink_flags)
            ):
                output = self._sample_split_from_shards(
                    sample_hidden_states, input_batch
                )
                if sink_flags is not None:
                    self._apply_sink(output, input_batch, sink_flags)
                assert output.num_sampled is not None
                assert output.num_rejected is not None
                return output, output.num_sampled, output.num_rejected
            if no_empty_think_reqs is None and self._verifies_controls_row_sharded(
                sample_hidden_states, input_batch, grammar_output, sink_flags
            ):
                output = self._verify_controls_row_sharded(
                    sample_hidden_states, input_batch
                )
                assert output.num_sampled is not None
                assert output.num_rejected is not None
                return output, output.num_sampled, output.num_rejected
            logits = self.model.compute_logits(sample_hidden_states)

        if no_empty_think_reqs is not None:
            assert self._think_end_id is not None
            ban_req_t = torch.tensor(
                no_empty_think_reqs, dtype=torch.int64, device=self.device
            )
            ban_rows = input_batch.cu_num_logits[ban_req_t].to(torch.int64)
            logits[ban_rows, self._think_end_id] = -float("inf")

        if grammar_output is not None:
            # Apply grammar bitmask to the logits in-place.
            assert self.structured_outputs_worker is not None
            self.structured_outputs_worker.apply_grammar_bitmask(
                logits,
                input_batch,
                grammar_output.structured_output_request_ids,
                grammar_output.grammar_bitmask,
                grammar_output.num_invalid_spec_tokens,
            )

        sampler_output: SamplerOutput | None
        if input_batch.num_reqs == 0:
            # This rank owns no requests this step. It contributes an
            # all-padding block to the gather below.
            sampler_output = None
        elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
            assert self.sampler is not None
            sampler_output = self.sampler(logits, input_batch)
        elif (
            input_batch._ytree_batch is not None
            and shard_metadata is None
            and grammar_output is None
        ):
            sampler_output = self._verify_tree_full_logits(logits, input_batch)
        elif (
            self._batch_has_stoch_mtp(input_batch)
            and grammar_output is None
            and input_batch._ytree_batch is None
            and shard_metadata is None
            and self.sink is None
            and self.sampler is not None
            and self.sampler.get_logprobs_dims(input_batch.idx_mapping_np) is None
        ):
            sampler_output = self._verify_full_logits_with_stoch_q(logits, input_batch)
        else:
            # Rejection sampling for spec decoding.
            assert self.rejection_sampler is not None
            assert self.speculator is not None
            sampler_output = self.rejection_sampler(
                logits,
                input_batch,
                # Draft logits are needed for probabilistic rejection sampling.
                self.speculator.draft_logits,
                dead_row_cut=(
                    getattr(self, "_dead_row_cut", None)
                    if shard_metadata is None
                    else None
                ),
                sink_flags=sink_flags,
            )
        if sink_flags is not None and sampler_output is not None:
            self._apply_sink(sampler_output, input_batch, sink_flags)

        if shard_metadata is not None:
            # Gather the sharded sampler outputs from the TP ranks into a single
            # sampler output.
            assert self.sampler is not None
            sampler_output = gather_sampler_output(
                sampler_output,
                shard_metadata,
                device=self.device,
                global_batch=global_input_batch,
                local_batch=input_batch,
                gather_num_nans=self.sampler.compute_nans,
                logprobs_dims=self.sampler.get_logprobs_dims(
                    global_input_batch.idx_mapping_np
                ),
            )

        assert sampler_output is not None
        return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

    # Greedy verification from each rank's vocabulary shard (VLLM_GREEDY_VERIFICATION,
    # on by default): see spec_decode/greedy_verification.py.
    _greedy_verification: bool | None = None

    def _language_model(self) -> nn.Module:
        """The model that owns the LM head (a multimodal wrapper delegates to it)."""
        model = self.model
        while getattr(model, "lm_head", None) is None and hasattr(
            model, "language_model"
        ):
            model = model.language_model
        return model

    def _greedy_verification_available(self) -> bool:
        if self._greedy_verification is None:
            language_model = self._language_model()
            processor = getattr(language_model, "logits_processor", None)
            head = getattr(language_model, "lm_head", None)
            self._greedy_verification = bool(
                os.environ.get("VLLM_GREEDY_VERIFICATION", "1") == "1"
                and type(self.rejection_sampler) is RejectionSampler
                and self.rejection_sampler.watermark_key is None
                and self.rejection_sampler.synthetic_conditional_rates is None
                and self.sampler is not None
                and not isinstance(self.sampler, GPUWatermarkSampler)
                and not self.sampler.compute_nans
                and not self.sampler.return_sampling_mask
                and self.sampler.trace_replay_state is None
                and self.batch_sharder is None
                and hasattr(self.model, "compute_logits_local")
                and hasattr(getattr(head, "shard_indices", None), "num_org_elements")
                and processor is not None
                and processor.scale == 1.0
                and processor.soft_cap is None
            )
            logger.info(
                "Greedy verification from vocabulary shards: %s",
                "on" if self._greedy_verification else "off",
            )
        return self._greedy_verification

    _sampled_verification: bool | None = None

    def _sampled_verification_available(self) -> bool:
        if self._sampled_verification is None:
            self._sampled_verification = bool(
                self._greedy_verification_available()
                and os.environ.get("VLLM_SAMPLED_VERIFICATION", "1") == "1"
                and self.rejection_sampler is not None
                and self.rejection_sampler.use_block_verification
                and getattr(self.speculator, "draft_logits", None) is None
                and self.sampler is not None
                and not getattr(self.sampler, "use_fp64_gumbel", False)
            )
            logger.info(
                "Sampled verification from vocabulary shards: %s",
                "on" if self._sampled_verification else "off",
            )
        return self._sampled_verification

    def declare_step_kernels(self) -> None:
        """Declare the kernels that input preparation, sampling, greedy
        verification and the drafter launch: for the runner's buffers, the loaded
        LM head's dtype and vocabulary shards, and the block tables of the KV cache
        groups its spec gives (the KV cache does not exist yet). Input preparation
        and the commit of sampled tokens (TileLang) run on every rank; a stage
        before the last commits the last stage's tokens without query starts or
        output-token counts. Sampling and verification run on the last.

        The worker calls this while preparing kernels, after the engine core set
        the KV cache layout the groups depend on.
        """
        from vllm.v1.core.kv_cache_utils import get_kv_cache_groups

        kv_cache_groups = get_kv_cache_groups(
            self.vllm_config, self.get_kv_cache_spec()
        )
        add_kv_sharing_layers_to_kv_cache_groups(
            get_shared_kv_cache_layers(self.vllm_config), kv_cache_groups
        )
        kernel_block_sizes = select_kernel_block_sizes(
            kv_cache_groups, self.vllm_config
        )
        self._register_kv_cache_warmups(kv_cache_groups, kernel_block_sizes)
        # The manager is built with the KV cache, after preparation; the
        # speculator's flag is what decides it exists.
        adaptive = bool(getattr(self.speculator, "enable_adaptive_verification", False))
        dead_rows = adaptive and dead_rows_enabled() and self.batch_sharder is None
        samples = self.is_last_pp_rank and not self.is_pooling_model
        if not samples:
            # A stage before the last commits what the last stage sampled.
            commits = () if self.is_pooling_model else ((False, False, False),)
        elif self.vllm_config.use_request_boundary_checkpoints:
            # With boundary captures, and logits-only steps without query starts.
            commits = ((True, True, True), (True, False, False), (True, True, False))
        else:
            commits = ((True, True, False),)
        num_draft_steps = getattr(self, "num_draft_steps", self.num_speculative_steps)
        declare_input_batch_kernels(
            num_lookahead=self.req_states.next_prefill_tokens.shape[0],
            num_speculative_steps=self.req_states.draft_tokens.shape[-1],
            num_new_sampled_tokens=self.model_state.num_new_sampled_tokens_per_step,
            dead_rows=dead_rows,
            draft_widths=(
                (num_draft_steps, self.req_states.draft_tokens.shape[-1])
                if 0 < num_draft_steps < self.req_states.draft_tokens.shape[-1]
                else ()
            ),
            # The sampler's one column, and verification's num_speculative_steps + 1.
            sampled_widths=tuple(
                dict.fromkeys(
                    (1,)
                    + (
                        (num_draft_steps + 1,)
                        if num_draft_steps
                        and num_draft_steps != self.num_speculative_steps
                        else ()
                    )
                    + (
                        (self.num_speculative_steps + 1,)
                        if self.num_speculative_steps
                        else ()
                    )
                )
            ),
            commits=commits,
        )
        if self.speculator is not None and self.num_speculative_steps:
            # The commit of a step's drafts (sample_tokens), and of a boundary
            # checkpoint's replayed drafts.
            draft_dtype = self.req_states.draft_tokens.dtype
            tilelang_inputs.declare(
                lambda: tilelang_inputs.scatter_rows_calls(
                    torch.int64,
                    draft_dtype,
                    gather=not self.draft_tokens_handler.track_consumed_drafts,
                )
                + (
                    tilelang_inputs.scatter_rows_calls(
                        torch.int64, draft_dtype, gather=False
                    )
                    if self.vllm_config.use_request_boundary_checkpoints
                    and not self.draft_tokens_handler.track_consumed_drafts
                    else []
                )
            )
            if self.draft_tokens_handler.track_consumed_drafts:
                # The drafts a step's inputs consumed, handed back to the
                # scheduler for grammar validation (set_consumed_draft_tokens).
                tilelang_inputs.declare(
                    lambda: tilelang_inputs.gather_rows_calls(torch.int64, draft_dtype)
                )
        if envs.VLLM_MOE_SKIP_PADDING:
            # The target's padding rows (prepare_inputs).
            tilelang_inputs.declare(tilelang_inputs.padding_rows_calls)
        if adaptive:
            step_widths = tuple(
                dict.fromkeys(
                    (num_draft_steps, self.num_speculative_steps)
                    if num_draft_steps > 0
                    else (self.num_speculative_steps,)
                )
            )
            tilelang_inputs.declare(
                lambda: [
                    call
                    for steps in step_widths
                    for call in (
                        tilelang_inputs.adaptive_offsets_calls(
                            steps + self.model_state.num_new_sampled_tokens_per_step
                        )
                        + tilelang_inputs.assign_draft_budget_calls(steps)
                    )
                ]
                + tilelang_inputs.scatter_rows_calls(
                    torch.int64, torch.float32, gather=False
                )
                # The new requests' confidences (apply_staged_writes).
                + tilelang_inputs.fill_rows_calls(torch.int64, torch.float32)
            )
        self.req_states.register_warmups()
        if self.copy_drafter is not None:
            self.copy_drafter.register_warmups()
        if self.is_pooling_model or not self.is_last_pp_rank:
            tilelang_inputs.declare(
                tilelang_inputs.post_update_num_computed_tokens_calls
            )
        if not samples:
            return
        assert self.sampler is not None
        register_input_batch_warmups(dead_rows=dead_rows)
        # The hidden rows the LM head projects (gather_hidden_rows).
        hidden_size = self.model_config.get_hidden_size()
        tilelang_inputs.declare(
            lambda: tilelang_inputs.gather_hidden_rows_calls(self.dtype, hidden_size)
        )
        # The logits rows' inputs (InputBatch.logits_rows): every batch's logits
        # indices are int64, a dummy's too.
        tilelang_inputs.declare(lambda: tilelang_inputs.logits_rows_calls(torch.int64))

        language_model = self._language_model()
        head = getattr(language_model, "lm_head", None)
        processor = getattr(language_model, "logits_processor", None)
        if isinstance(head, VocabParallelEmbedding) and isinstance(
            processor, LogitsProcessor
        ):
            vocab_size = processor.org_vocab_size
            # compute_logits gathers the padded vocabulary shards and drops the
            # padding columns. Logits processing copies them to FP32 densely: rows
            # vocab_size apart, or as gathered when there is a single row.
            logits = ((processor.head_dtype, head.num_embeddings_padded),)
            processed_strides = tuple(
                dict.fromkeys((vocab_size, head.num_embeddings_padded))
            )
            if type(self.sampler) is Sampler:
                self.sampler.register_warmups(
                    logits=logits,
                    processed_logits_strides=processed_strides,
                    vocab_size=vocab_size,
                )
            if isinstance(self.rejection_sampler, RejectionSampler):
                self.rejection_sampler.register_warmups(
                    logits=logits,
                    processed_logits=tuple(
                        (torch.float32, stride) for stride in processed_strides
                    ),
                    vocab_size=vocab_size,
                    has_draft_logits=getattr(self.speculator, "draft_logits", None)
                    is not None,
                    dead_rows=dead_rows,
                )
            if self.prompt_logprobs_worker is not None:
                self.prompt_logprobs_worker.register_warmups(
                    logits=logits,
                    vocab_size=vocab_size,
                    all_token_ids_stride=self.req_states.all_token_ids.gpu.stride(0),
                )
            if self.structured_outputs_worker is not None:
                self.structured_outputs_worker.register_warmups(
                    logits=logits,
                    vocab_size=vocab_size,
                    invalid_spec_tokens=self.speculative_config is not None,
                )
            if self.sink is not None:
                self.sink.register_warmups(
                    logits=logits,
                    processed_logits_strides=processed_strides,
                    sampled_widths=tuple(
                        dict.fromkeys(
                            (1,)
                            + (
                                (num_draft_steps + 1,)
                                if num_draft_steps > 0
                                and num_draft_steps != self.num_speculative_steps
                                else ()
                            )
                            + (
                                (self.num_speculative_steps + 1,)
                                if self.num_speculative_steps > 0
                                else ()
                            )
                        )
                    ),
                    bin_counts_stride=self.sampler.penalties_state.output_bin_counts.stride(
                        0
                    ),
                    vocab_size=vocab_size,
                    logits_mode=self.sampler.logprobs_mode
                    in ("raw_logits", "processed_logits"),
                )
        if self.rejection_sampler is not None and self._greedy_verification_available():
            assert head is not None and processor is not None
            shard = head.shard_indices
            register_greedy_verification_warmups(
                logits_dtype=processor.head_dtype,
                logits_stride=head.num_embeddings_per_partition,
                vocab=shard.num_org_elements,
                vocab_start=shard.org_vocab_start_index,
                tp_size=get_tensor_model_parallel_world_size(),
                num_speculative_steps=self.rejection_sampler.num_speculative_steps,
                step_widths=tuple(
                    dict.fromkeys(
                        (
                            num_draft_steps,
                            self.rejection_sampler.num_speculative_steps,
                        )
                        if num_draft_steps > 0
                        else (self.rejection_sampler.num_speculative_steps,)
                    )
                ),
            )
        if (
            self.rejection_sampler is not None
            and getattr(self, "_sampled_verification_available", lambda: False)()
        ):
            assert head is not None and processor is not None
            register_sampled_verification_warmups(
                logits_dtype=processor.head_dtype,
                shard_vocab_size=head.num_embeddings_per_partition,
                tp_size=get_tensor_model_parallel_world_size(),
                num_speculative_steps=self.rejection_sampler.num_speculative_steps,
                step_widths=tuple(
                    dict.fromkeys(
                        (
                            num_draft_steps,
                            self.rejection_sampler.num_speculative_steps,
                        )
                        if num_draft_steps > 0
                        else (self.rejection_sampler.num_speculative_steps,)
                    )
                ),
                dead_rows=dead_rows,
            )
        if (
            self.rejection_sampler is not None
            and self._row_shard_ctrl_verify_available()
        ):
            assert head is not None and processor is not None
            from vllm.v1.worker.gpu.spec_decode.tilelang_rejection import (
                register_row_shard_control_verification,
            )

            register_row_shard_control_verification(
                vocab_size=processor.org_vocab_size,
                tp_size=get_tensor_model_parallel_world_size(),
                num_speculative_steps=self.rejection_sampler.num_speculative_steps,
                step_widths=tuple(
                    dict.fromkeys(
                        (
                            num_draft_steps,
                            self.rejection_sampler.num_speculative_steps,
                        )
                        if num_draft_steps > 0
                        else (self.rejection_sampler.num_speculative_steps,)
                    )
                ),
                has_multimax=(
                    hasattr(head, "multimax_ranges") and hasattr(head, "multimax_ts")
                ),
                dead_rows=dead_rows,
            )
        if self.rejection_sampler is not None and self.ytree_manager is not None:
            assert processor is not None
            from vllm.v1.worker.gpu.spec_decode.tilelang_rejection import (
                register_tree_row_shard_control_verification,
            )
            from vllm.v1.worker.gpu.spec_decode.ytree import YTREE_MAX_TOKENS

            register_tree_row_shard_control_verification(
                vocab_size=processor.org_vocab_size,
                tp_size=get_tensor_model_parallel_world_size(),
                max_tree_nodes=YTREE_MAX_TOKENS,
                max_tree_depth=(
                    num_draft_steps
                    if num_draft_steps > 0
                    else self.rejection_sampler.num_speculative_steps
                ),
            )
        if isinstance(self.speculator, DFlashSpeculator):
            self.speculator.register_warmups(
                self._draft_block_table_layouts(kv_cache_groups, kernel_block_sizes)
            )
        draft_logits = getattr(self.speculator, "draft_logits", None)
        if draft_logits is not None:
            # Probabilistic drafting samples the draft logits with the logits
            # cache: the head's dtype, or the cache's when it scatters into it.
            head_dtype = getattr(processor, "head_dtype", None)
            register_drafting_warmups(
                logits_dtypes=tuple(
                    dtype
                    for dtype in (head_dtype, draft_logits.dtype, torch.float32)
                    if dtype is not None
                ),
                cache_dtype=draft_logits.dtype,
                vocab_size=draft_logits.shape[-1],
                use_fp64=self.model_config.use_fp64_gumbel,
                # The index map the speculator samples with (DFlash/DSpark: int32).
                idx_dtype=getattr(
                    getattr(self.speculator, "sample_idx_mapping", None),
                    "dtype",
                    torch.int64,
                ),
            )

    def _register_kv_cache_warmups(
        self, kv_cache_groups: list[KVCacheGroupSpec], kernel_block_sizes: list[int]
    ) -> None:
        """Declare the staged writes, the block-table kernels and KV block zeroing
        for the KV cache groups ``initialize_kv_cache`` will receive (their layout
        does not depend on the number of blocks)."""
        # Every staged tensor's write (request and sampling states, block
        # tables): the kernels are keyed by element type alone.
        declare_staged_write_kernels()
        if not kv_cache_groups:
            return
        declare_block_table_kernels(
            cp_size=self.dcp_size,
            cp_interleave=self.parallel_config.cp_kv_cache_interleave_size,
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=0, kv_cache_tensors=[], kv_cache_groups=kv_cache_groups
        )
        if not kv_cache_config.needs_kv_cache_zeroing:
            return
        # KVBlockZeroer clears each attention layer's kernel-block page.
        page_sizes = [
            layer_spec.page_size_bytes
            // (layer_spec.block_size // kernel_block_sizes[group_id])
            for group_id, group in enumerate(kv_cache_groups)
            if group.kv_cache_spec.has_layer_views
            and group_id < len(kernel_block_sizes)
            for layer_spec in iter_layer_specs(group.kv_cache_spec)
            if isinstance(layer_spec, AttentionSpec)
        ]
        if page_sizes:
            declare_zero_kv_blocks_kernel()

    def _draft_block_table_layouts(
        self, kv_cache_groups: list[KVCacheGroupSpec], kernel_block_sizes: list[int]
    ) -> list[DraftBlockTableLayout]:
        """The block table of each KV cache group the drafter attends through, as
        ``initialize_kv_cache`` lays it out for memory profiling's minimal KV
        cache and for serving's."""
        assert isinstance(self.speculator, DraftModelSpeculator)
        max_len = self._block_table_max_model_len()
        layouts = []
        for group_id, group in enumerate(kv_cache_groups):
            spec = group.kv_cache_spec
            if (
                not spec.has_layer_views
                or self.speculator.draft_attn_layer_names.isdisjoint(group.layer_names)
            ):
                continue
            layer_spec = (
                spec.first_spec if isinstance(spec, UniformTypeKVCacheSpecs) else spec
            )
            cp_size = self._group_cp_size(layer_spec)
            kernel_block_size = kernel_block_sizes[group_id]
            layouts.append(
                DraftBlockTableLayout(
                    group_id=group_id,
                    width=self._block_table_width(spec, max_len)
                    * (spec.block_size // kernel_block_size),
                    kernel_block_size=kernel_block_size,
                    cp_rank=self.dcp_rank if cp_size > 1 else 0,
                    cp_size=cp_size,
                    cp_interleave=(
                        self.parallel_config.cp_kv_cache_interleave_size
                        if cp_size > 1
                        else 1
                    ),
                )
            )
        return layouts

    def _batch_verifies_greedily(
        self,
        idx_mapping_np: np.ndarray,
        num_reqs: int,
        num_draft_tokens: int,
        has_structured_output: bool,
    ) -> bool:
        if (
            has_structured_output
            or num_reqs == 0
            or num_draft_tokens == 0
            or not self._greedy_verification_available()
        ):
            return False
        assert self.sampler is not None
        states = self.sampler.sampling_states
        # No logprobs: neither top logprobs nor logprob_token_ids.
        return bool(
            np.all(states.temperature.np[idx_mapping_np] == 0.0)
            and not np.any(self.sampler.needs_logits_processing[idx_mapping_np])
            and self.sampler.get_logprobs_dims(idx_mapping_np) is None
        )

    def _verifies_greedily(
        self, input_batch: InputBatch, grammar_output: GrammarOutput | None
    ) -> bool:
        """An all-greedy verification step that nothing else reads the logits of."""
        return self._batch_verifies_greedily(
            input_batch.idx_mapping_np,
            input_batch.num_reqs,
            input_batch.num_draft_tokens,
            grammar_output is not None,
        )

    def _verify_greedily(
        self,
        sample_hidden_states: torch.Tensor,
        input_batch: InputBatch,
        sink_flags: torch.Tensor | None = None,
    ) -> SamplerOutput:
        """The rejection sampler's output for an all-greedy step, without the
        logits all-gather: the same committed tokens, bit for bit."""
        assert self.rejection_sampler is not None and self.sampler is not None
        head = self._language_model().lm_head
        shard = head.shard_indices
        tp_size = get_tensor_model_parallel_world_size()
        drafts = logits_rows(input_batch)[0]
        rejection = self.sink is not None and self.sink.rejection
        if (
            self.ml5_ytree_manager is not None
            and self.ml5_ytree_manager.consume_step_armed()
            and not rejection
        ):
            m_rows = int(sample_hidden_states.shape[0])
            screen_pair = (
                self.model.exact_screen_argmax_local(sample_hidden_states)
                if 1 <= m_rows <= 8
                and hasattr(self.model, "exact_screen_argmax_local")
                else None
            )
            if screen_pair is not None:
                sampled, num_sampled, ml5_verdict = (
                    self.ml5_ytree_manager.verify_greedy_from_screen_local(
                        screen_pair[0],
                        screen_pair[1],
                        drafts,
                        input_batch.cu_num_logits,
                        out_dtype=self._greedy_out_dtype,
                    )
                )
            else:
                local_logits = self.model.compute_logits_local(sample_hidden_states)
                sampled, num_sampled, ml5_verdict = (
                    self.ml5_ytree_manager.verify_greedy_from_local_logits(
                        local_logits,
                        drafts,
                        input_batch.cu_num_logits,
                        out_dtype=self._greedy_out_dtype,
                    )
                )
            self._ml5_ytree_verdict = ml5_verdict
            num_sampled, num_rejected = get_num_sampled_and_rejected(
                num_sampled,
                input_batch.seq_lens,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                self.sampler.req_states.prefill_len.gpu,
                dead_row_cut=None,
            )
            return SamplerOutput(
                sampled_token_ids=sampled,
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
            )

        if (
            not rejection
            and input_batch._ytree_batch is None
            and 1 <= int(sample_hidden_states.shape[0]) <= 8
            and hasattr(self.model, "exact_screen_argmax_local")
        ):
            screen_pair = self.model.exact_screen_argmax_local(sample_hidden_states)
            if screen_pair is not None:
                from vllm.models.mistral.mistral_large5.nvidia.ytree import (
                    combine_and_verify_linear_screen_greedy,
                )

                greedy_steps = min(
                    getattr(
                        self,
                        "_step_draft_steps",
                        self.rejection_sampler.num_speculative_steps,
                    ),
                    self.rejection_sampler.num_speculative_steps,
                )
                sampled, num_sampled = combine_and_verify_linear_screen_greedy(
                    screen_pair[0],
                    screen_pair[1],
                    drafts,
                    input_batch.cu_num_logits,
                    input_batch.num_reqs,
                    greedy_steps,
                    tp_size,
                    self._greedy_out_dtype,
                )
                num_sampled, num_rejected = get_num_sampled_and_rejected(
                    num_sampled,
                    input_batch.seq_lens,
                    input_batch.cu_num_logits,
                    input_batch.idx_mapping,
                    self.sampler.req_states.prefill_len.gpu,
                    dead_row_cut=getattr(self, "_dead_row_cut", None),
                )
                return SamplerOutput(
                    sampled_token_ids=sampled,
                    logprobs_tensors=None,
                    num_nans=None,
                    num_sampled=num_sampled,
                    num_rejected=num_rejected,
                )

        local_logits: torch.Tensor | None = None
        row_topk: torch.Tensor | None = None
        if (
            hasattr(head, "tilelang_vocab_greedy")
            and (
                not hasattr(head, "multimax")
                or hasattr(head, "tilelang_vocab_greedy_multimax")
            )
            and (
                not rejection
                or (
                    hasattr(head, "packed_bf16_exponent_base")
                    and self.sink.num_candidates <= 16
                )
            )
        ):
            use_multimax = hasattr(head, "tilelang_vocab_greedy_multimax")
            if rejection:
                assert self.sink is not None and sink_flags is not None
                logger.info_once(
                    "Using certified W_q screened greedy verification under sink rejection (top_k=%d)",
                    self.sink.num_candidates,
                )
                cut_cols = self.sink.cut_cols(
                    sink_flags,
                    drafts,
                    input_batch.cu_num_logits,
                    input_batch.num_reqs,
                    shard.org_vocab_start_index,
                    shard.num_org_elements,
                )
                pairs, row_topk = vocab_parallel_pairs_from_head(
                    head,
                    sample_hidden_states,
                    shard.num_org_elements,
                    shard.org_vocab_start_index,
                    tp_size,
                    cut_cols=cut_cols,
                    top_k=self.sink.num_candidates,
                    use_multimax=use_multimax,
                )
            else:
                pairs = vocab_parallel_pairs_from_head(
                    head,
                    sample_hidden_states,
                    shard.num_org_elements,
                    shard.org_vocab_start_index,
                    tp_size,
                    use_multimax=use_multimax,
                )
        else:
            local_logits = self.model.compute_logits_local(sample_hidden_states)
            if rejection:
                assert self.sink is not None and sink_flags is not None
                # The rank that holds a sunk draft's column masks it.
                self.sink.cut(
                    local_logits,
                    sink_flags,
                    drafts,
                    input_batch.cu_num_logits,
                    input_batch.num_reqs,
                    shard.org_vocab_start_index,
                    shard.num_org_elements,
                )
            pairs = vocab_parallel_pairs(
                local_logits,
                shard.num_org_elements,
                shard.org_vocab_start_index,
                tp_size,
            )
        ytree_batch = input_batch._ytree_batch
        if ytree_batch is not None and self.ytree_manager is not None and not rejection:
            (
                sampled,
                num_sampled,
                accepted_nodes,
                alt_branch_won,
            ) = self.ytree_manager.greedy_verify(
                pairs,
                ytree_batch,
                input_batch.cu_num_logits,
                tp_size,
            )
            input_batch._ytree_verdict = (
                ytree_batch,
                accepted_nodes,
                alt_branch_won,
            )
        else:
            greedy_steps = min(
                getattr(
                    self,
                    "_step_draft_steps",
                    self.rejection_sampler.num_speculative_steps,
                ),
                self.rejection_sampler.num_speculative_steps,
            )
            sampled, num_sampled = greedy_rejection_sample(
                pairs,
                drafts,
                input_batch.cu_num_logits,
                greedy_steps,
            )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
            dead_row_cut=(
                None
                if ytree_batch is not None
                else getattr(self, "_dead_row_cut", None)
            ),
        )
        output = SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )
        if rejection:
            assert self.sink is not None
            if row_topk is not None:
                output.sink_alternates = SinkAlternates(
                    self.sink.alternates_of_greedy_top_candidates(
                        row_topk,
                        input_batch.cu_num_logits,
                        num_sampled,
                        sampled,
                        tp_size,
                    )
                )
            else:
                assert local_logits is not None
                output.sink_alternates = SinkAlternates(
                    self.sink.alternates_of_greedy_shards(
                        local_logits,
                        input_batch.cu_num_logits,
                        num_sampled,
                        sampled,
                        shard.org_vocab_start_index,
                        shard.num_org_elements,
                        tp_size,
                    )
                )
        return output

    def _batch_verifies_from_shards(
        self,
        idx_mapping_np: np.ndarray,
        num_reqs: int,
        num_draft_tokens: int,
        has_structured_output: bool,
        has_sink_rejection: bool = False,
    ) -> bool:
        if (
            has_structured_output
            or has_sink_rejection
            or num_reqs == 0
            or num_draft_tokens == 0
            or not self._sampled_verification_available()
        ):
            return False
        assert self.sampler is not None
        return bool(
            not self.sampler.any_non_temperature_logits_processing(idx_mapping_np)
            and self.sampler.get_logprobs_dims(idx_mapping_np) is None
        )

    def _verifies_from_shards(
        self,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
        sink_flags: torch.Tensor | None = None,
    ) -> bool:
        """A speculative verification step with temperature >= 0 that needs no
        non-temperature logits processing, logprobs, or sink rejection."""
        has_sink_rejection = (
            sink_flags is not None
            and self.sink is not None
            and self.sink.rejection
        )
        return self._batch_verifies_from_shards(
            input_batch.idx_mapping_np,
            input_batch.num_reqs,
            input_batch.num_draft_tokens,
            grammar_output is not None,
            has_sink_rejection,
        )

    def _verify_from_shards(
        self,
        sample_hidden_states: torch.Tensor,
        input_batch: InputBatch,
    ) -> SamplerOutput:
        """Shard-local block verification and resampling without all-gathering
        the full vocabulary logits across tensor-parallel ranks."""
        assert self.rejection_sampler is not None and self.sampler is not None
        head = self._language_model().lm_head
        shard = head.shard_indices
        tp_size = get_tensor_model_parallel_world_size()
        draft_sampled, pos = logits_rows(input_batch)
        local_logits = self.model.compute_logits_local(sample_hidden_states)
        kernel_steps = None
        drafts_per_req = input_batch.num_draft_tokens_per_req
        step_draft_steps = min(
            getattr(
                self,
                "_step_draft_steps",
                self.rejection_sampler.num_draft_steps,
            ),
            self.rejection_sampler.num_speculative_steps,
        )
        if step_draft_steps < self.rejection_sampler.num_speculative_steps and (
            drafts_per_req is None
            or min(int(drafts_per_req.max(initial=0)), input_batch.num_draft_tokens)
            <= step_draft_steps
        ):
            kernel_steps = step_draft_steps
        apply_temperature = bool(
            np.any(self.sampler.needs_logits_processing[input_batch.idx_mapping_np])
        )
        dead_row_cut = getattr(self, "_dead_row_cut", None)
        sampled, num_sampled = sampled_rejection_sample_from_shards(
            local_logits=local_logits,
            draft_sampled=draft_sampled,
            cu_num_logits=input_batch.cu_num_logits,
            pos=pos,
            idx_mapping=input_batch.idx_mapping,
            expanded_idx_mapping=input_batch.expanded_idx_mapping,
            expanded_local_pos=input_batch.expanded_local_pos,
            temperature=self.sampler.sampling_states.temperature.gpu,
            seed=self.sampler.sampling_states.seeds.gpu,
            num_speculative_steps=self.rejection_sampler.num_speculative_steps,
            vocab=shard.num_org_elements,
            vocab_start=shard.org_vocab_start_index,
            vocab_size=self.vocab_size,
            tp_size=tp_size,
            dead_row_cut=dead_row_cut,
            kernel_steps=kernel_steps,
            apply_temperature=apply_temperature,
        )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
            dead_row_cut=dead_row_cut,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    def _samples_greedy_exact_screen(
        self,
        sample_hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
        sink_flags: torch.Tensor | None = None,
    ) -> bool:
        has_sink_rejection = (
            sink_flags is not None
            and self.sink is not None
            and self.sink.rejection
        )
        m_rows = int(sample_hidden_states.shape[0])
        if (
            grammar_output is not None
            or has_sink_rejection
            or input_batch.num_reqs < 1
            or input_batch.num_reqs > 8
            or input_batch.num_draft_tokens != 0
            or m_rows != input_batch.num_reqs
            or self.sampler is None
            or isinstance(self.sampler, GPUWatermarkSampler)
            or self.sampler.compute_nans
            or self.sampler.return_sampling_mask
            or self.sampler.trace_replay_state is not None
            or self.batch_sharder is not None
            or not hasattr(self.model, "exact_screen_argmax_local")
        ):
            return False
        idx_mapping_np = input_batch.idx_mapping_np
        states = self.sampler.sampling_states
        return bool(
            np.all(states.temperature.np[idx_mapping_np] == 0.0)
            and not np.any(self.sampler.needs_logits_processing[idx_mapping_np])
            and self.sampler.get_logprobs_dims(idx_mapping_np) is None
        )

    def _sample_greedy_exact_screen(
        self,
        sample_hidden_states: torch.Tensor,
        input_batch: InputBatch,
    ) -> SamplerOutput | None:
        assert self.sampler is not None
        screen_pair = self.model.exact_screen_argmax_local(sample_hidden_states)
        if screen_pair is None:
            return None
        from vllm.models.mistral.mistral_large5.nvidia.ytree import (
            combine_and_sample_screen_greedy,
        )

        tp_size = get_tensor_model_parallel_world_size()
        sampled = combine_and_sample_screen_greedy(
            screen_pair[0],
            screen_pair[1],
            tp_size,
            self._sampler_out_dtype,
            self._sampler_out_2d,
        )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            torch.ones(
                input_batch.num_reqs, dtype=torch.int32, device=sampled.device
            ),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    def _samples_from_shards(
        self,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
        sink_flags: torch.Tensor | None = None,
    ) -> bool:
        """A 1-token-per-request step (e.g. prefill bonus token or non-draft
        step) with at least one sampled stream and no non-temperature logits
        processing or logprobs."""
        has_sink_rejection = (
            sink_flags is not None
            and self.sink is not None
            and self.sink.rejection
        )
        if (
            grammar_output is not None
            or has_sink_rejection
            or input_batch.num_reqs == 0
            or input_batch.num_draft_tokens != 0
            or not self._sampled_verification_available()
        ):
            return False
        assert self.sampler is not None
        idx_mapping_np = input_batch.idx_mapping_np
        states = self.sampler.sampling_states
        return bool(
            np.any(states.temperature.np[idx_mapping_np] != 0.0)
            and not self.sampler.any_non_temperature_logits_processing(idx_mapping_np)
            and self.sampler.get_logprobs_dims(idx_mapping_np) is None
        )

    def _sample_from_shards(
        self,
        sample_hidden_states: torch.Tensor,
        input_batch: InputBatch,
    ) -> SamplerOutput:
        """Shard-local Gumbel/greedy token sampling for 1-token-per-request
        steps without all-gathering the full vocabulary logits."""
        assert self.sampler is not None
        head = self._language_model().lm_head
        shard = head.shard_indices
        tp_size = get_tensor_model_parallel_world_size()
        _, pos = logits_rows(input_batch)
        local_logits = self.model.compute_logits_local(sample_hidden_states)
        apply_temperature = bool(
            np.any(self.sampler.needs_logits_processing[input_batch.idx_mapping_np])
        )
        sampled = sample_tokens_from_shards(
            local_logits=local_logits,
            cu_num_logits=input_batch.cu_num_logits,
            pos=pos,
            expanded_idx_mapping=input_batch.expanded_idx_mapping,
            temperature=self.sampler.sampling_states.temperature.gpu,
            seed=self.sampler.sampling_states.seeds.gpu,
            vocab=shard.num_org_elements,
            vocab_start=shard.org_vocab_start_index,
            tp_size=tp_size,
            apply_temperature=apply_temperature,
        )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            torch.ones(
                input_batch.num_reqs, dtype=torch.int32, device=sampled.device
            ),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    def _samples_split_from_shards(
        self,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
        sink_flags: torch.Tensor | None = None,
    ) -> bool:
        """Mixed batch where some requests are temperature-only/greedy (eligible
        for shard-local sampling/verification) and others require non-temperature
        logits controls (top_p, top_k, min_p, penalties, logit_bias, bad_words,
        thinking_budget). Partitioning per request keeps the fast subset off the
        full-vocab all-gather, FP32 logit copy, and top-k/top-p kernels, while
        giving the control subset full SM parallelism sized to its active rows."""
        has_sink_rejection = (
            sink_flags is not None
            and self.sink is not None
            and self.sink.rejection
        )
        if (
            grammar_output is not None
            or has_sink_rejection
            or input_batch.num_reqs < 2
            or not getattr(self, "_cu_num_logits_np_exact", True)
            or not self._sampled_verification_available()
        ):
            return False
        assert self.sampler is not None
        idx_mapping_np = input_batch.idx_mapping_np
        if self.sampler.get_logprobs_dims(idx_mapping_np) is not None:
            return False
        tp_size = get_tensor_model_parallel_world_size()
        if tp_size > 1:
            processor = getattr(self._language_model(), "logits_processor", None)
            if processor is None or not getattr(processor, "use_all_gather", False):
                return False
        ctrl_mask = self.sampler.needs_non_temperature_logits_processing[idx_mapping_np]
        return bool(ctrl_mask.any() and not ctrl_mask.all())

    def _sample_split_from_shards(
        self,
        sample_hidden_states: torch.Tensor,
        input_batch: InputBatch,
    ) -> SamplerOutput:
        """Execute a mixed sampling/verification batch by routing temperature-only
        and greedy requests through the shard-local path and gathering/processing
        full-vocabulary logits only for requests with non-temperature controls."""
        from dataclasses import replace

        assert self.sampler is not None
        device = sample_hidden_states.device
        lm = self._language_model()
        head = lm.lm_head
        shard = head.shard_indices
        processor = lm.logits_processor
        tp_size = get_tensor_model_parallel_world_size()

        idx_mapping_np = input_batch.idx_mapping_np
        ctrl_mask = self.sampler.needs_non_temperature_logits_processing[idx_mapping_np]
        counts = np.diff(input_batch.cu_num_logits_np)

        fast_req_np = np.flatnonzero(~ctrl_mask)
        ctrl_req_np = np.flatnonzero(ctrl_mask)
        row_is_ctrl = np.repeat(ctrl_mask, counts)
        fast_row_np = np.flatnonzero(~row_is_ctrl)
        ctrl_row_np = np.flatnonzero(row_is_ctrl)

        fast_cu_np = np.zeros(fast_req_np.shape[0] + 1, dtype=np.int32)
        np.cumsum(counts[fast_req_np], out=fast_cu_np[1:])
        ctrl_cu_np = np.zeros(ctrl_req_np.shape[0] + 1, dtype=np.int32)
        np.cumsum(counts[ctrl_req_np], out=ctrl_cu_np[1:])

        fast_req_idx = async_tensor_h2d(fast_req_np.astype(np.int64), device=device)
        ctrl_req_idx = async_tensor_h2d(ctrl_req_np.astype(np.int64), device=device)
        fast_row_idx = async_tensor_h2d(fast_row_np.astype(np.int64), device=device)
        ctrl_row_idx = async_tensor_h2d(ctrl_row_np.astype(np.int64), device=device)
        fast_cu = async_tensor_h2d(fast_cu_np, device=device)
        ctrl_cu = async_tensor_h2d(ctrl_cu_np, device=device)

        draft_sampled, pos = logits_rows(input_batch)
        local_logits = self.model.compute_logits_local(sample_hidden_states)

        # 1. Fast subset: shard-local greedy / temperature-only verification or sampling.
        fast_local = local_logits.index_select(0, fast_row_idx)
        fast_idx_mapping = input_batch.idx_mapping.index_select(0, fast_req_idx)
        fast_idx_mapping_np = idx_mapping_np[fast_req_np]
        fast_exp_idx = input_batch.expanded_idx_mapping.index_select(0, fast_row_idx)
        fast_exp_lpos = input_batch.expanded_local_pos.index_select(0, fast_row_idx)
        fast_seq_lens = input_batch.seq_lens.index_select(0, fast_req_idx)
        fast_pos = pos.index_select(0, fast_row_idx)
        fast_apply_temp = bool(
            np.any(self.sampler.needs_logits_processing[fast_idx_mapping_np])
        )
        dead_row_cut = getattr(self, "_dead_row_cut", None)
        prefill_len = self.sampler.req_states.prefill_len.gpu

        use_rejection = (
            input_batch.num_draft_tokens > 0 and self.rejection_sampler is not None
        )
        if use_rejection:
            assert self.rejection_sampler is not None
            fast_draft_sampled = draft_sampled.index_select(0, fast_row_idx)
            fast_dead_cut = (
                None
                if dead_row_cut is None
                else dead_row_cut.index_select(0, fast_req_idx)
            )
            kernel_steps = None
            drafts_per_req = input_batch.num_draft_tokens_per_req
            fast_drafts_per_req = (
                None if drafts_per_req is None else drafts_per_req[fast_req_np]
            )
            step_draft_steps = min(
                getattr(
                    self,
                    "_step_draft_steps",
                    self.rejection_sampler.num_draft_steps,
                ),
                self.rejection_sampler.num_speculative_steps,
            )
            if step_draft_steps < self.rejection_sampler.num_speculative_steps and (
                fast_drafts_per_req is None
                or min(
                    int(fast_drafts_per_req.max(initial=0)),
                    input_batch.num_draft_tokens,
                )
                <= step_draft_steps
            ):
                kernel_steps = step_draft_steps
            fast_sampled, fast_num_sampled = sampled_rejection_sample_from_shards(
                local_logits=fast_local,
                draft_sampled=fast_draft_sampled,
                cu_num_logits=fast_cu,
                pos=fast_pos,
                idx_mapping=fast_idx_mapping,
                expanded_idx_mapping=fast_exp_idx,
                expanded_local_pos=fast_exp_lpos,
                temperature=self.sampler.sampling_states.temperature.gpu,
                seed=self.sampler.sampling_states.seeds.gpu,
                num_speculative_steps=self.rejection_sampler.num_speculative_steps,
                vocab=shard.num_org_elements,
                vocab_start=shard.org_vocab_start_index,
                vocab_size=self.vocab_size,
                tp_size=tp_size,
                dead_row_cut=fast_dead_cut,
                kernel_steps=kernel_steps,
                apply_temperature=fast_apply_temp,
            )
            fast_num_sampled, fast_num_rejected = get_num_sampled_and_rejected(
                fast_num_sampled,
                fast_seq_lens,
                fast_cu,
                fast_idx_mapping,
                prefill_len,
                dead_row_cut=fast_dead_cut,
            )
        else:
            fast_sampled = sample_tokens_from_shards(
                local_logits=fast_local,
                cu_num_logits=fast_cu,
                pos=fast_pos,
                expanded_idx_mapping=fast_exp_idx,
                temperature=self.sampler.sampling_states.temperature.gpu,
                seed=self.sampler.sampling_states.seeds.gpu,
                vocab=shard.num_org_elements,
                vocab_start=shard.org_vocab_start_index,
                tp_size=tp_size,
                apply_temperature=fast_apply_temp,
            )
            fast_num_sampled, fast_num_rejected = get_num_sampled_and_rejected(
                torch.ones(fast_req_np.shape[0], dtype=torch.int32, device=device),
                fast_seq_lens,
                fast_cu,
                fast_idx_mapping,
                prefill_len,
            )

        # 2. Control subset: gather full vocabulary only for non-temperature rows.
        ctrl_local = local_logits.index_select(0, ctrl_row_idx)
        ctrl_logits = processor._gather_logits(ctrl_local) if tp_size > 1 else ctrl_local
        ctrl_logits = ctrl_logits[:, : self.vocab_size]
        ctrl_idx_mapping = input_batch.idx_mapping.index_select(0, ctrl_req_idx)
        ctrl_idx_mapping_np = idx_mapping_np[ctrl_req_np]
        ctrl_exp_idx = input_batch.expanded_idx_mapping.index_select(0, ctrl_row_idx)
        ctrl_exp_lpos = input_batch.expanded_local_pos.index_select(0, ctrl_row_idx)
        ctrl_seq_lens = input_batch.seq_lens.index_select(0, ctrl_req_idx)
        ctrl_drafts_per_req = (
            None
            if input_batch.num_draft_tokens_per_req is None
            else input_batch.num_draft_tokens_per_req[ctrl_req_np]
        )
        ctrl_batch = replace(
            input_batch,
            req_ids=[input_batch.req_ids[i] for i in ctrl_req_np],
            num_reqs=int(ctrl_req_np.shape[0]),
            num_reqs_after_padding=int(ctrl_req_np.shape[0]),
            idx_mapping=ctrl_idx_mapping,
            idx_mapping_np=ctrl_idx_mapping_np,
            expanded_idx_mapping=ctrl_exp_idx,
            expanded_local_pos=ctrl_exp_lpos,
            num_scheduled_tokens=input_batch.num_scheduled_tokens[ctrl_req_np],
            num_draft_tokens=(
                int(ctrl_cu_np[-1] - ctrl_req_np.shape[0])
                if not use_rejection
                else input_batch.num_draft_tokens
            ),
            num_draft_tokens_per_req=ctrl_drafts_per_req,
            seq_lens=ctrl_seq_lens,
            logits_indices=input_batch.logits_indices.index_select(0, ctrl_row_idx),
            cu_num_logits=ctrl_cu,
            cu_num_logits_np=ctrl_cu_np,
        )
        ctrl_batch._logits_rows = (
            draft_sampled.index_select(0, ctrl_row_idx),
            pos.index_select(0, ctrl_row_idx),
        )
        if use_rejection:
            assert self.rejection_sampler is not None
            ctrl_dead_cut = (
                None
                if dead_row_cut is None
                else dead_row_cut.index_select(0, ctrl_req_idx)
            )
            ctrl_out = self.rejection_sampler(
                ctrl_logits,
                ctrl_batch,
                None,
                dead_row_cut=ctrl_dead_cut,
                sink_flags=None,
            )
        else:
            ctrl_out = self.sampler(ctrl_logits, ctrl_batch)

        # 3. Merge fast and control outputs back into batch order.
        ctrl_sampled = ctrl_out.sampled_token_ids
        if fast_sampled.ndim == 1 and ctrl_sampled.ndim == 2:
            fast_sampled = fast_sampled.view(-1, 1)
        elif ctrl_sampled.ndim == 1 and fast_sampled.ndim == 2:
            ctrl_sampled = ctrl_sampled.view(-1, 1)
        merged_sampled = torch.empty(
            (input_batch.num_reqs, *ctrl_sampled.shape[1:]),
            dtype=ctrl_sampled.dtype,
            device=device,
        )
        merged_sampled.index_copy_(0, fast_req_idx, fast_sampled.to(ctrl_sampled.dtype))
        merged_sampled.index_copy_(0, ctrl_req_idx, ctrl_sampled)

        assert ctrl_out.num_sampled is not None and ctrl_out.num_rejected is not None
        merged_num_sampled = torch.empty(
            (input_batch.num_reqs,), dtype=ctrl_out.num_sampled.dtype, device=device
        )
        merged_num_sampled.index_copy_(
            0, fast_req_idx, fast_num_sampled.to(ctrl_out.num_sampled.dtype)
        )
        merged_num_sampled.index_copy_(0, ctrl_req_idx, ctrl_out.num_sampled)

        merged_num_rejected = torch.empty(
            (input_batch.num_reqs,), dtype=ctrl_out.num_rejected.dtype, device=device
        )
        merged_num_rejected.index_copy_(
            0, fast_req_idx, fast_num_rejected.to(ctrl_out.num_rejected.dtype)
        )
        merged_num_rejected.index_copy_(0, ctrl_req_idx, ctrl_out.num_rejected)

        return SamplerOutput(
            sampled_token_ids=merged_sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=merged_num_sampled,
            num_rejected=merged_num_rejected,
        )

    _safeprefix_topp_ready: bool | None = None
    _stoch_elig_np: np.ndarray | None = None
    _stoch_elig_dirty: bool = False
    _req_structured_out_np: np.ndarray | None = None

    def _init_safeprefix_topp_buffers(self) -> None:
        from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
            ensure_sm121_ops_loaded,
            spark_safeprefix_topp_enabled,
        )

        max_states = max(int(self.max_num_reqs), 128)
        self._stoch_elig_np = np.zeros(max_states, dtype=np.uint8)
        self._req_structured_out_np = np.zeros(max_states, dtype=bool)
        self._stoch_elig_dirty = False
        if (
            spark_safeprefix_topp_enabled()
            and ensure_sm121_ops_loaded()
            and hasattr(torch.ops.m5nano_sm121, "safeprefix_reserve_workspace")
        ):
            max_rows = max(
                int(self.max_num_reqs) * (int(self.num_speculative_steps) + 1),
                256,
            )
            torch.ops.m5nano_sm121.safeprefix_reserve_workspace(
                max_rows,
                max_states,
                self.device,
            )

    def _speculator_has_stoch_mtp(self) -> bool:
        return bool(
            self.speculator is not None
            and getattr(self.speculator, "_stoch_mtp_active", False)
            and getattr(self.speculator, "_stoch_has_q", None) is not None
        )

    def _batch_has_stoch_mtp(self, input_batch: InputBatch) -> bool:
        if (
            input_batch.num_reqs <= 0
            or not self._speculator_has_stoch_mtp()
            or self._stoch_elig_np is None
        ):
            return False
        return bool(np.any(self._stoch_elig_np[input_batch.idx_mapping_np] != 0))

    def _stage_req_stoch_mtp_eligibility(
        self, req_idx: int, sampling_params: Any | None
    ) -> None:
        if (
            self._stoch_elig_np is None
            or self.sampler is None
            or not self._speculator_has_stoch_mtp()
        ):
            return
        if sampling_params is not None and self._req_structured_out_np is not None:
            self._req_structured_out_np[req_idx] = (
                getattr(sampling_params, "structured_outputs", None) is not None
            )
        has_struct = (
            bool(self._req_structured_out_np[req_idx])
            if self._req_structured_out_np is not None
            else False
        )
        states = self.sampler.sampling_states
        idx_arr = np.asarray([req_idx], dtype=np.intp)
        elig = (
            self._safeprefix_topp_available()
            and not has_struct
            and self.ytree_manager is None
            and self.ml5_ytree_manager is None
            and self.sink is None
            and float(states.temperature.np[req_idx]) > 0.0
            and not bool(self.sampler.logit_bias_state.use_logit_bias[req_idx])
            and not bool(self.sampler.penalties_state.use_penalty[req_idx])
            and int(self.sampler.bad_words_state.num_bad_words.np[req_idx]) == 0
            and not (
                self.sampler.thinking_budget_state.enabled
                and bool(
                    self.sampler.thinking_budget_state.use_thinking_budget[req_idx]
                )
            )
            and self.sampler.get_logprobs_dims(idx_arr) is None
        )
        self._stoch_elig_np[req_idx] = 1 if elig else 0
        self._stoch_elig_dirty = True

    def _flush_stoch_mtp_eligibility(self) -> None:
        if not self._stoch_elig_dirty or self._stoch_elig_np is None:
            return
        self._stoch_elig_dirty = False
        elig_gpu = getattr(self.speculator, "_stoch_eligible_gpu", None)
        if elig_gpu is not None:
            n = min(int(elig_gpu.shape[0]), int(self._stoch_elig_np.shape[0]))
            async_tensor_h2d(self._stoch_elig_np[:n], out=elig_gpu[:n])

    def _safeprefix_topp_available(self) -> bool:
        if self._safeprefix_topp_ready is None:
            from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
                ensure_sm121_ops_loaded,
                spark_safeprefix_topp_enabled,
            )

            language_model = self._language_model()
            processor = getattr(language_model, "logits_processor", None)
            head = getattr(language_model, "lm_head", None)
            tp_size = get_tensor_model_parallel_world_size()
            si = getattr(head, "shard_indices", None)
            shard_vocab = int(getattr(si, "num_org_elements", 0)) if si is not None else 0
            org_vocab = getattr(processor, "org_vocab_size", 0)
            self._safeprefix_topp_ready = bool(
                spark_safeprefix_topp_enabled()
                and ensure_sm121_ops_loaded()
                and hasattr(torch.ops.m5nano_sm121, "safeprefix_topp_pack")
                and hasattr(torch.ops.m5nano_sm121, "safeprefix_topp_verify_merge")
                and 1 <= tp_size <= 2
                and type(self.sampler) is Sampler
                and not self.sampler.use_fp64_gumbel
                and not self.sampler.compute_nans
                and not self.sampler.return_sampling_mask
                and self.sampler.trace_replay_state is None
                and self.sampler.sink is None
                and self.batch_sharder is None
                and (
                    self.rejection_sampler is None
                    or (
                        type(self.rejection_sampler) is RejectionSampler
                        and self.rejection_sampler.watermark_key is None
                        and self.rejection_sampler.synthetic_conditional_rates is None
                        and getattr(self.speculator, "draft_logits", None) is None
                    )
                )
                and isinstance(head, VocabParallelEmbedding)
                and isinstance(processor, LogitsProcessor)
                and (tp_size == 1 or getattr(processor, "use_all_gather", False))
                and processor.scale == 1.0
                and processor.soft_cap is None
                and si is not None
                and si.num_org_vocab_padding == 0
                and si.num_added_elements == 0
                and shard_vocab > 0
                and shard_vocab * tp_size == org_vocab
                and hasattr(self.model, "compute_logits_local")
            )
            logger.info(
                "SM121 SafePrefixTopP shard-local verification & sampling (tp=%d): %s",
                tp_size,
                "on" if self._safeprefix_topp_ready else "off",
            )
        return self._safeprefix_topp_ready

    def _uses_safeprefix_topp(
        self,
        sample_hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
        sink_flags: torch.Tensor | None,
    ) -> bool:
        if (
            grammar_output is not None
            or sink_flags is not None
            or input_batch.num_reqs <= 0
            or int(sample_hidden_states.shape[0]) <= 0
            or not self._safeprefix_topp_available()
        ):
            return False
        assert self.sampler is not None
        if input_batch.num_draft_tokens > 0 and self.rejection_sampler is None:
            return False
        idx_mapping_np = input_batch.idx_mapping_np
        if self.sampler.get_logprobs_dims(idx_mapping_np) is not None:
            return False
        if (
            np.any(self.sampler.logit_bias_state.use_logit_bias[idx_mapping_np])
            or np.any(self.sampler.penalties_state.use_penalty[idx_mapping_np])
            or int(self.sampler.bad_words_state.num_bad_words.np[idx_mapping_np].max())
            > 0
            or (
                self.sampler.thinking_budget_state.enabled
                and np.any(
                    self.sampler.thinking_budget_state.use_thinking_budget[
                        idx_mapping_np
                    ]
                )
            )
        ):
            return False
        states = self.sampler.sampling_states
        if not np.any(states.temperature.np[idx_mapping_np] > 0.0):
            return False
        if input_batch.num_draft_tokens == 0:
            if (
                get_tensor_model_parallel_world_size() <= 1
                and os.environ.get("SPARK_M5_SAFE_PREFIX_TP1_NODRAFT", "0") != "1"
            ):
                return False
            # Pure-temperature 1-token steps already took _sample_from_shards above;
            # here we intercept non-temperature (top_p / top_k / min_p) 1-token steps!
            return bool(self.sampler.any_non_temperature_logits_processing(idx_mapping_np))
        return True

    def _verify_or_sample_safeprefix_topp(
        self,
        sample_hidden_states: torch.Tensor,
        input_batch: InputBatch,
    ) -> SamplerOutput:
        assert self.sampler is not None
        lm = self._language_model()
        head = lm.lm_head
        shard = head.shard_indices
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        device = sample_hidden_states.device

        total_rows = int(sample_hidden_states.shape[0])
        num_reqs = int(input_batch.num_reqs)
        has_drafts = input_batch.num_draft_tokens > 0 and self.rejection_sampler is not None
        draft_sampled, pos = logits_rows(input_batch)
        # logits_rows() returns input_ids[logits_indices]: row start+0 holds the
        # previous accepted input token and rows start+1..start+k hold drafts
        # 0..k-1 to be verified against logits rows start+0..start+k-1.
        # SafePrefixTopP kernels index draft_ptr[row], so shift left by 1.
        draft_arg = (
            torch.cat((draft_sampled[1:], draft_sampled.new_full((1,), -1)))
            if has_drafts
            else None
        )
        dead_row_cut = (
            getattr(self, "_dead_row_cut", None)
            if has_drafts and input_batch._ytree_batch is None
            else None
        )

        local_logits = self.model.compute_logits_local(sample_hidden_states)
        states = self.sampler.sampling_states

        # Tier 1: Pack shard-local top-256 + exact FP64 partition sum + Fagin unkept_max
        packed = torch.empty((1, total_rows, 520), dtype=torch.float32, device=device)
        torch.ops.m5nano_sm121.safeprefix_topp_pack(
            local_logits,
            draft_arg,
            input_batch.expanded_idx_mapping,
            states.temperature.gpu,
            int(shard.org_vocab_start_index),
            int(shard.num_org_elements),
            packed,
        )
        gathered_packed = (
            packed
            if tp_size == 1
            else tensor_model_parallel_all_gather(packed, dim=0)
        )

        out_width = (
            int(self.rejection_sampler.num_speculative_steps) + 1
            if has_drafts and self.rejection_sampler is not None
            else 1
        )
        sampled = torch.empty(
            (num_reqs, out_width), dtype=self._sampler_out_dtype, device=device
        )
        num_sampled_raw = torch.empty((num_reqs,), dtype=torch.int32, device=device)

        use_stoch = has_drafts and self._speculator_has_stoch_mtp()
        stoch_has_q = self.speculator._stoch_has_q if use_stoch else None
        stoch_dtok = self.speculator._stoch_draft_tok if use_stoch else None
        stoch_qdrawn = self.speculator._stoch_q_drawn if use_stoch else None
        stoch_qids = self.speculator._stoch_q_ids if use_stoch else None
        stoch_qprobs = self.speculator._stoch_q_probs if use_stoch else None

        torch.ops.m5nano_sm121.safeprefix_topp_verify_merge(
            sampled,
            num_sampled_raw,
            gathered_packed,
            draft_arg,
            input_batch.cu_num_logits,
            pos,
            input_batch.idx_mapping,
            dead_row_cut,
            states.temperature.gpu,
            states.top_p.gpu,
            states.top_k.gpu,
            states.min_p.gpu,
            states.seeds.gpu,
            stoch_has_q,
            stoch_dtok,
            stoch_qdrawn,
            stoch_qids,
            stoch_qprobs,
            int(self.vocab_size),
        )

        # Tier 2: Exact 32-bit IEEE-754 radix & shard-local Gumbel tail.
        # Wave 4G-1: Read C2C pinned host-mapped tail_gen flag written by verify_merge
        # (computed solely from AllGathered gathered_packed + identical SamplingParams/stoch_q,
        # guaranteeing 100% deterministic Rank-0/Rank-1 branch lockstep) so >99.99% of
        # top_p=0.95 steps launch ZERO Tier-2 RoCE AllGathers and ZERO Tier-2 kernels!
        from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
            spark_safeprefix_sync_tier2_enabled,
        )

        fast_only = os.environ.get("SPARK_M5_SAFE_PREFIX_FAST_ONLY", "0") == "1"
        idx_np = input_batch.idx_mapping_np
        temps_np = states.temperature.np[idx_np]
        top_k_np = states.top_k.np[idx_np]
        top_p_np = states.top_p.np[idx_np]
        min_p_np = states.min_p.np[idx_np]
        all_pure_temp = bool(
            np.all(
                (temps_np > 0.0)
                & (top_p_np >= 1.0)
                & (min_p_np == 0.0)
                & ((top_k_np <= 0) | (top_k_np >= self.vocab_size))
            )
        )
        if all_pure_temp:
            run_tier2 = True
        elif fast_only:
            run_tier2 = False
        elif spark_safeprefix_sync_tier2_enabled() and hasattr(
            torch.ops.m5nano_sm121, "safeprefix_need_tail_sync"
        ):
            run_tier2 = bool(
                torch.ops.m5nano_sm121.safeprefix_need_tail_sync(device)
            )
        else:
            run_tier2 = True

        if run_tier2:
            any_has_k = bool(
                np.any((temps_np > 0.0) & (top_k_np > 0) & (top_k_np < self.vocab_size))
                or np.any(temps_np <= 0.0)
            )
            any_has_p_or_minp = bool(
                np.any((temps_np > 0.0) & ((top_p_np < 1.0) | (min_p_np > 0.0)))
            )
            if all_pure_temp:
                gathered_draft_p = torch.ops.m5nano_sm121.safeprefix_workspace_row_p_draft(
                    total_rows, device
                )
            else:
                hist_buf = torch.empty(
                    (1, total_rows, 772), dtype=torch.float32, device=device
                )
                if any_has_k:
                    for rd in range(4):
                        torch.ops.m5nano_sm121.safeprefix_tail_radix_hist(
                            local_logits,
                            draft_arg,
                            input_batch.expanded_idx_mapping,
                            states.temperature.gpu,
                            states.top_k.gpu,
                            int(shard.org_vocab_start_index),
                            int(shard.num_org_elements),
                            int(self.vocab_size),
                            0,
                            rd,
                            hist_buf,
                        )
                        g_hist = (
                            hist_buf
                            if tp_size == 1
                            else tensor_model_parallel_all_gather(hist_buf, dim=0)
                        )
                        torch.ops.m5nano_sm121.safeprefix_tail_radix_update(
                            g_hist,
                            input_batch.expanded_idx_mapping,
                            states.top_p.gpu,
                            states.top_k.gpu,
                            states.min_p.gpu,
                            int(self.vocab_size),
                            int(tp_rank),
                            0,
                            rd,
                        )
                if any_has_p_or_minp:
                    for rd in range(4):
                        torch.ops.m5nano_sm121.safeprefix_tail_radix_hist(
                            local_logits,
                            draft_arg,
                            input_batch.expanded_idx_mapping,
                            states.temperature.gpu,
                            states.top_k.gpu,
                            int(shard.org_vocab_start_index),
                            int(shard.num_org_elements),
                            int(self.vocab_size),
                            1,
                            rd,
                            hist_buf,
                        )
                        g_hist = (
                            hist_buf
                            if tp_size == 1
                            else tensor_model_parallel_all_gather(hist_buf, dim=0)
                        )
                        torch.ops.m5nano_sm121.safeprefix_tail_radix_update(
                            g_hist,
                            input_batch.expanded_idx_mapping,
                            states.top_p.gpu,
                            states.top_k.gpu,
                            states.min_p.gpu,
                            int(self.vocab_size),
                            int(tp_rank),
                            1,
                            rd,
                        )
                padded_rows = ((total_rows + 3) // 4) * 4
                if has_drafts:
                    draft_p_local = torch.zeros(
                        (1, padded_rows), dtype=torch.float32, device=device
                    )
                    torch.ops.m5nano_sm121.safeprefix_tail_draft_prob(
                        local_logits,
                        draft_arg,
                        input_batch.expanded_idx_mapping,
                        states.temperature.gpu,
                        states.top_k.gpu,
                        int(shard.org_vocab_start_index),
                        int(shard.num_org_elements),
                        int(self.vocab_size),
                        draft_p_local,
                    )
                    gathered_draft_p = (
                        draft_p_local
                        if tp_size == 1
                        else tensor_model_parallel_all_gather(draft_p_local, dim=0)
                    )
                else:
                    gathered_draft_p = torch.zeros(
                        (tp_size, padded_rows), dtype=torch.float32, device=device
                    )

            gumbel_pairs = torch.empty(
                (1, num_reqs, 4), dtype=torch.float32, device=device
            )
            torch.ops.m5nano_sm121.safeprefix_tail_verify_gumbel(
                sampled,
                num_sampled_raw,
                gumbel_pairs,
                gathered_draft_p,
                local_logits,
                draft_arg,
                input_batch.cu_num_logits,
                pos,
                input_batch.idx_mapping,
                dead_row_cut,
                states.temperature.gpu,
                states.top_k.gpu,
                states.seeds.gpu,
                stoch_has_q,
                stoch_dtok,
                stoch_qdrawn,
                stoch_qids,
                stoch_qprobs,
                int(shard.org_vocab_start_index),
                int(shard.num_org_elements),
                int(self.vocab_size),
            )
            gathered_gumbel = (
                gumbel_pairs
                if tp_size == 1
                else tensor_model_parallel_all_gather(gumbel_pairs, dim=0)
            )
            torch.ops.m5nano_sm121.safeprefix_tail_commit(
                sampled, num_sampled_raw, gathered_gumbel
            )

        del local_logits
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled_raw,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
            dead_row_cut=dead_row_cut,
        )
        out_tokens = (
            sampled
            if (has_drafts or self._sampler_out_2d)
            else sampled.view(-1)
        )
        return SamplerOutput(
            sampled_token_ids=out_tokens,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    def _verify_full_logits_with_stoch_q(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
    ) -> SamplerOutput:
        """Full-vocabulary exact fallback verifier when a mixed batch combines
        a stochastic-MTP request with penalties/grammar/logit_bias on another
        request. Runs 100% on GPU (tp_size=1 over already-gathered processed
        FP32 logits) via SafePrefixTopP + exact radix/Gumbel tail with zero host sync."""
        assert self.sampler is not None and self.rejection_sampler is not None
        draft_sampled, pos = logits_rows(input_batch)
        dead_row_cut = getattr(self, "_dead_row_cut", None)
        processed = self.sampler.apply_sampling_params(
            logits[:, : self.vocab_size],
            input_batch.expanded_idx_mapping,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            pos,
            draft_sampled,
            input_batch.expanded_local_pos,
            skip_temperature=False,
            dead_row_cut=dead_row_cut,
            cu_num_logits=input_batch.cu_num_logits,
            inplace_logits=True,
        )
        device = processed.device
        total_rows = int(processed.shape[0])
        num_reqs = int(input_batch.num_reqs)
        states = self.sampler.sampling_states
        unit_temp = torch.where(
            states.temperature.gpu > 0.0,
            torch.ones_like(states.temperature.gpu),
            states.temperature.gpu,
        )
        unit_top_p = torch.ones_like(states.top_p.gpu)
        full_top_k = torch.full_like(states.top_k.gpu, int(self.vocab_size))
        zero_min_p = torch.zeros_like(states.min_p.gpu)

        draft_for_row = torch.cat(
            (draft_sampled[1:], draft_sampled.new_full((1,), -1))
        )
        packed = torch.empty((1, total_rows, 520), dtype=torch.float32, device=device)
        torch.ops.m5nano_sm121.safeprefix_topp_pack(
            processed,
            draft_for_row,
            input_batch.expanded_idx_mapping,
            unit_temp,
            0,
            int(self.vocab_size),
            packed,
        )
        out_width = int(self.rejection_sampler.num_speculative_steps) + 1
        sampled = torch.empty(
            (num_reqs, out_width), dtype=self._sampler_out_dtype, device=device
        )
        num_sampled_raw = torch.empty((num_reqs,), dtype=torch.int32, device=device)
        torch.ops.m5nano_sm121.safeprefix_topp_verify_merge(
            sampled,
            num_sampled_raw,
            packed,
            draft_for_row,
            input_batch.cu_num_logits,
            pos,
            input_batch.idx_mapping,
            dead_row_cut,
            unit_temp,
            unit_top_p,
            full_top_k,
            zero_min_p,
            states.seeds.gpu,
            self.speculator._stoch_has_q,
            self.speculator._stoch_draft_tok,
            self.speculator._stoch_q_drawn,
            self.speculator._stoch_q_ids,
            self.speculator._stoch_q_probs,
            int(self.vocab_size),
        )
        gathered_draft_p = torch.ops.m5nano_sm121.safeprefix_workspace_row_p_draft(
            total_rows, device
        )
        gumbel_pairs = torch.empty((1, num_reqs, 4), dtype=torch.float32, device=device)
        torch.ops.m5nano_sm121.safeprefix_tail_verify_gumbel(
            sampled,
            num_sampled_raw,
            gumbel_pairs,
            gathered_draft_p,
            processed,
            draft_for_row,
            input_batch.cu_num_logits,
            pos,
            input_batch.idx_mapping,
            dead_row_cut,
            unit_temp,
            full_top_k,
            states.seeds.gpu,
            self.speculator._stoch_has_q,
            self.speculator._stoch_draft_tok,
            self.speculator._stoch_q_drawn,
            self.speculator._stoch_q_ids,
            self.speculator._stoch_q_probs,
            0,
            int(self.vocab_size),
            int(self.vocab_size),
        )
        torch.ops.m5nano_sm121.safeprefix_tail_commit(
            sampled, num_sampled_raw, gumbel_pairs
        )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled_raw,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
            dead_row_cut=dead_row_cut,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    _row_shard_ctrl_verify: bool | None = None

    def _row_shard_ctrl_verify_available(self) -> bool:
        if self._row_shard_ctrl_verify is None:
            language_model = self._language_model()
            processor = getattr(language_model, "logits_processor", None)
            head = getattr(language_model, "lm_head", None)
            tp_size = get_tensor_model_parallel_world_size()
            shard_vocab = getattr(head, "num_embeddings_per_partition", 0)
            org_vocab = getattr(processor, "org_vocab_size", 0)
            self._row_shard_ctrl_verify = bool(
                os.environ.get("SPARK_ERNIE_SHARD_CTRL_VERIFY", "1") == "1"
                and tp_size >= 2
                and type(self.rejection_sampler) is RejectionSampler
                and self.rejection_sampler.use_block_verification
                and self.rejection_sampler.watermark_key is None
                and self.rejection_sampler.synthetic_conditional_rates is None
                and getattr(self.speculator, "draft_logits", None) is None
                and type(self.sampler) is Sampler
                and not self.sampler.use_fp64_gumbel
                and not self.sampler.compute_nans
                and not self.sampler.return_sampling_mask
                and self.sampler.trace_replay_state is None
                and self.sampler.sink is None
                and self.batch_sharder is None
                and isinstance(head, VocabParallelEmbedding)
                and isinstance(processor, LogitsProcessor)
                and getattr(processor, "use_all_gather", False)
                and processor.scale == 1.0
                and processor.soft_cap is None
                and processor.head_dtype == torch.float32
                and shard_vocab > 0
                and shard_vocab * tp_size == org_vocab
                and org_vocab < (1 << 24)
                and (shard_vocab * 4) % 16 == 0
            )
            logger.info(
                "Row-sharded control verification across TP ranks: %s",
                "on" if self._row_shard_ctrl_verify else "off",
            )
        return self._row_shard_ctrl_verify

    def _verifies_controls_row_sharded(
        self,
        sample_hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
        sink_flags: torch.Tensor | None,
    ) -> bool:
        """TP row-sharded control-path verification (top_p / top_k / min_p /
        logit_bias) using one-shot ``all_to_all_rows`` instead of full-batch
        ``all_gather``. Works for any ``M >= tp_size`` (including C=1 spec
        verify and adaptive-verification compacted batches)."""
        if (
            grammar_output is not None
            or sink_flags is not None
            or input_batch.num_draft_tokens <= 0
            or input_batch.num_reqs <= 0
            or not self._row_shard_ctrl_verify_available()
        ):
            return False
        tp_size = get_tensor_model_parallel_world_size()
        num_logits = int(sample_hidden_states.shape[0])
        if num_logits < tp_size:
            return False
        assert self.sampler is not None and self.rejection_sampler is not None
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
            get_max_chunk_logits,
        )

        if num_logits > get_max_chunk_logits(self.vocab_size):
            return False
        idx_mapping_np = input_batch.idx_mapping_np
        if self.sampler.get_logprobs_dims(idx_mapping_np) is not None:
            return False
        # Penalties, bad words, and thinking budget read across adjacent rows of
        # a request, which may straddle the row-shard split.
        if (
            np.any(self.sampler.penalties_state.use_penalty[idx_mapping_np])
            or int(self.sampler.bad_words_state.num_bad_words.np[idx_mapping_np].max())
            > 0
            or (
                self.sampler.thinking_budget_state.enabled
                and np.any(
                    self.sampler.thinking_budget_state.use_thinking_budget[
                        idx_mapping_np
                    ]
                )
            )
        ):
            return False
        return True

    def _verify_controls_row_sharded(
        self,
        sample_hidden_states: torch.Tensor,
        input_batch: InputBatch,
    ) -> SamplerOutput:
        """Execute control-path block verification with row-sharded logits:
        halves RoCE bytes (``all_to_all_rows``), fuses shard concat + multimax,
        elides ``copy_logits``, halves top-p/top-k/stats/resample work, and
        gathers only compact per-row block stats and per-request resampled pairs."""
        from vllm.v1.worker.gpu.spec_decode.tilelang_rejection import (
            concat_shards_fp32,
            verify_and_resample_row_sharded,
        )

        assert self.sampler is not None and self.rejection_sampler is not None
        lm = self._language_model()
        head = lm.lm_head
        processor = lm.logits_processor
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()

        total_logits = int(sample_hidden_states.shape[0])
        row_split = (total_logits + tp_size - 1) // tp_size
        row_start = min(tp_rank * row_split, total_logits)
        row_end = min((tp_rank + 1) * row_split, total_logits)
        my_rows = row_end - row_start

        # 1. Local vocab-shard projection (FP32) + half-traffic RoCE all-to-all.
        local_logits = processor(head, sample_hidden_states, skip_gather=True)
        exchanged = tensor_model_parallel_all_to_all_rows(local_logits, row_split)
        del local_logits
        mm_ranges = getattr(head, "multimax_ranges", None)
        mm_ts = getattr(head, "multimax_ts", None)
        my_logits = concat_shards_fp32(exchanged, my_rows, mm_ranges, mm_ts)
        del exchanged

        # 2. Row-wise sampling controls (temperature, min_p, top_k, top_p,
        # logit_bias) in place on this rank's rows only.
        draft_sampled, pos = logits_rows(input_batch)
        dead_row_cut = (
            None
            if input_batch._ytree_batch is not None
            else getattr(self, "_dead_row_cut", None)
        )
        premasked = None
        if dead_row_cut is not None:
            masked_exp_idx, row_top_k, row_top_p = tilelang_inputs.mask_dead_rows(
                input_batch.expanded_idx_mapping,
                input_batch.cu_num_logits,
                dead_row_cut,
                self.sampler.sampling_states.top_k.gpu,
                self.sampler.sampling_states.top_p.gpu,
                self.sampler.sampling_states.vocab_size,
            )
            premasked = (
                masked_exp_idx[row_start:row_end],
                row_top_k[row_start:row_end],
                row_top_p[row_start:row_end],
            )
        if my_rows > 0:
            my_logits = self.sampler.apply_sampling_params(
                my_logits,
                input_batch.expanded_idx_mapping[row_start:row_end],
                input_batch.idx_mapping,
                input_batch.idx_mapping_np,
                pos[row_start:row_end],
                draft_sampled[row_start:row_end],
                input_batch.expanded_local_pos[row_start:row_end],
                skip_temperature=False,
                inplace_logits=True,
                premasked=premasked,
            )

        # 3. Block verification + owning-rank resampling over row-sharded logits.
        kernel_steps = None
        drafts = input_batch.num_draft_tokens_per_req
        if self.rejection_sampler.num_draft_steps < (
            self.rejection_sampler.num_speculative_steps
        ) and (
            drafts is None
            or min(int(drafts.max(initial=0)), input_batch.num_draft_tokens)
            <= self.rejection_sampler.num_draft_steps
        ):
            kernel_steps = self.rejection_sampler.num_draft_steps

        ytree_batch = input_batch._ytree_batch
        if ytree_batch is not None:
            from vllm.v1.worker.gpu.spec_decode.tilelang_rejection import (
                verify_and_resample_tree_row_sharded,
            )

            (
                sampled,
                num_sampled,
                accepted_nodes,
                alt_branch_won,
                _terminal_row,
            ) = verify_and_resample_tree_row_sharded(
                my_logits=my_logits,
                total_logits=total_logits,
                row_split=row_split,
                row_start=row_start,
                row_end=row_end,
                next_primary=ytree_batch.next_primary,
                next_primary_row=ytree_batch.next_primary_row,
                next_alt=ytree_batch.next_alt,
                next_alt_row=ytree_batch.next_alt_row,
                cu_num_logits=input_batch.cu_num_logits,
                pos=pos,
                idx_mapping=input_batch.idx_mapping,
                expanded_idx_mapping=input_batch.expanded_idx_mapping,
                temperature=self.sampler.sampling_states.temperature.gpu,
                seed=self.sampler.sampling_states.seeds.gpu,
                max_tree_nodes=ytree_batch.max_tree_nodes,
                max_tree_depth=ytree_batch.max_tree_depth,
                vocab_size=self.vocab_size,
                tp_size=tp_size,
                all_gather_dim0_fn=lambda t: tensor_model_parallel_all_gather(
                    t, dim=0
                ),
                all_gather_last_fn=lambda t: tensor_model_parallel_all_gather(
                    t, dim=-1
                ),
            )
            input_batch._ytree_verdict = (
                ytree_batch,
                accepted_nodes,
                alt_branch_won,
            )
        else:
            sampled, num_sampled = verify_and_resample_row_sharded(
                my_logits=my_logits,
                total_logits=total_logits,
                row_split=row_split,
                row_start=row_start,
                row_end=row_end,
                draft_sampled=draft_sampled,
                cu_num_logits=input_batch.cu_num_logits,
                pos=pos,
                idx_mapping=input_batch.idx_mapping,
                expanded_idx_mapping=input_batch.expanded_idx_mapping,
                expanded_local_pos=input_batch.expanded_local_pos,
                temperature=self.sampler.sampling_states.temperature.gpu,
                seed=self.sampler.sampling_states.seeds.gpu,
                num_speculative_steps=self.rejection_sampler.num_speculative_steps,
                vocab_size=self.vocab_size,
                tp_size=tp_size,
                all_gather_dim0_fn=lambda t: tensor_model_parallel_all_gather(
                    t, dim=0
                ),
                all_gather_last_fn=lambda t: tensor_model_parallel_all_gather(
                    t, dim=-1
                ),
                dead_row_cut=dead_row_cut,
                kernel_steps=kernel_steps,
            )
        del my_logits
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
            dead_row_cut=dead_row_cut,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    def _verify_tree_full_logits(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
    ) -> SamplerOutput:
        """Full-logits Y-Tree verification path (logprobs, logit_bias, or TP=1),
        reusing verify_and_resample_tree_row_sharded with single-rank ownership
        and compacting accepted rows for exact logprob reporting."""
        from vllm.config.model import PROCESSED_LOGPROBS_MODES
        from vllm.v1.worker.gpu.spec_decode.tilelang_rejection import (
            verify_and_resample_tree_row_sharded,
        )

        assert self.sampler is not None and self.rejection_sampler is not None
        ytree_batch = input_batch._ytree_batch
        assert ytree_batch is not None
        total_logits = int(logits.shape[0])
        draft_sampled, pos = logits_rows(input_batch)
        logprobs_dims = self.sampler.get_logprobs_dims(input_batch.idx_mapping_np)
        use_processed_lp = self.sampler.logprobs_mode in PROCESSED_LOGPROBS_MODES
        raw_logits_for_lp = (
            logits.clone()
            if logprobs_dims is not None and not use_processed_lp
            else None
        )
        processed = self.sampler.apply_sampling_params(
            logits,
            input_batch.expanded_idx_mapping,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            pos,
            draft_sampled,
            input_batch.expanded_local_pos,
            skip_temperature=False,
            inplace_logits=False,
        )
        if processed.dtype != torch.float32:
            processed = processed.float()
        if not processed.is_contiguous():
            processed = processed.contiguous()
        (
            sampled,
            num_sampled,
            accepted_nodes,
            alt_branch_won,
            _terminal_row,
        ) = verify_and_resample_tree_row_sharded(
            my_logits=processed,
            total_logits=total_logits,
            row_split=max(1, total_logits),
            row_start=0,
            row_end=total_logits,
            next_primary=ytree_batch.next_primary,
            next_primary_row=ytree_batch.next_primary_row,
            next_alt=ytree_batch.next_alt,
            next_alt_row=ytree_batch.next_alt_row,
            cu_num_logits=input_batch.cu_num_logits,
            pos=pos,
            idx_mapping=input_batch.idx_mapping,
            expanded_idx_mapping=input_batch.expanded_idx_mapping,
            temperature=self.sampler.sampling_states.temperature.gpu,
            seed=self.sampler.sampling_states.seeds.gpu,
            max_tree_nodes=ytree_batch.max_tree_nodes,
            max_tree_depth=ytree_batch.max_tree_depth,
            vocab_size=self.vocab_size,
            tp_size=1,
            all_gather_dim0_fn=lambda t: t,
            all_gather_last_fn=lambda t: t,
        )
        input_batch._ytree_verdict = (ytree_batch, accepted_nodes, alt_branch_won)
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
            dead_row_cut=None,
        )
        logprobs_tensors = None
        if logprobs_dims is not None:
            lp_src = processed if use_processed_lp else raw_logits_for_lp
            assert lp_src is not None
            if lp_src.dtype != torch.float32:
                lp_src = lp_src.float()
            if self.ytree_manager is not None:
                self.ytree_manager.compact_logprob_rows(
                    lp_src,
                    input_batch.cu_num_logits,
                    num_sampled,
                    accepted_nodes,
                    alt_branch_won,
                )
            logprobs_tensors = self.rejection_sampler._get_logprobs_tensors(
                sampled,
                num_sampled,
                lp_src,
                input_batch.cu_num_logits,
                input_batch.cu_num_logits_np,
                input_batch.expanded_idx_mapping,
                logprobs_dims,
            )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=logprobs_tensors,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    def _init_sink(self, config: SinkConfig, custom_sampler: bool) -> None:
        """Builds the sink detector's sampling state, after the samplers, and
        refuses the configurations it does not handle."""
        parallel = self.parallel_config
        unsupported = [
            ("pipeline parallelism", self.use_pp),
            ("batch-sharded sampling", self.batch_sharder is not None),
            ("prefill context parallelism", parallel.prefill_context_parallel_size > 1),
            (
                "dual-batch overlap",
                parallel.use_ubatching and parallel.data_parallel_size > 1,
            ),
        ]
        if config.rejection:
            spec = self.speculative_config
            unsupported += [
                ("a model-specific sampler", custom_sampler),
                (
                    "drafters other than DSpark and DFlash",
                    spec is not None and spec.method not in ("dspark", "dflash"),
                ),
                (
                    "probabilistic drafts",
                    getattr(self.speculator, "draft_logits", None) is not None,
                ),
                ("watermarking", self.vllm_config.watermark_config is not None),
                ("sampling masks", self.model_config.return_sampling_mask),
                ("trace replay", self.model_config.enable_trace_replay),
                ("routed experts", self.model_config.enable_return_routed_experts),
                ("KV transfer", self.vllm_config.kv_transfer_config is not None),
                (
                    "request boundary checkpoints",
                    self.vllm_config.use_request_boundary_checkpoints,
                ),
            ]
        names = [name for name, present in unsupported if present]
        if names:
            raise ValueError(
                f"The sink detector{' and rejection' if config.rejection else ''} "
                f"(vllm.v1.sample.sink) do not support {', '.join(names)}."
            )
        get_columns = getattr(self.model, "get_sink_residual_columns", None)
        if get_columns is None or get_columns() is None:
            raise ValueError(
                "The sink detector needs the model to keep its residual column "
                "(get_sink_residual_columns); DeepSeek V4.1 on SM120 does."
            )
        assert self.sampler is not None
        self.sink = SinkSampler(
            config,
            self.max_num_reqs,
            self.model_config.get_hidden_size(),
            self.vocab_size,
            self.num_speculative_steps,
            self.device,
            self.model_config.use_fp64_gumbel,
        )
        if config.rejection:
            # A draw's alternates are the next of its Gumbel scores, which
            # FlashInfer's sampler does not expose.
            self.sampler.use_flashinfer = False
            self.sampler.sink = self.sink
            if self.rejection_sampler is not None:
                self.rejection_sampler.sink = self.sink
        logger.info(
            "Sink detector: residual column %d, threshold %g, rejection %s "
            "(%d alternates per provisional token)",
            config.column,
            config.threshold,
            "on" if config.rejection else "off",
            config.num_alternates,
        )

    def _drafter_spec_tokens(
        self, scheduler_output: SchedulerOutput
    ) -> dict[str, list[int]]:
        """The scheduled drafter tokens per request. Draft zero (sink
        rejection) is not one: it is the request's last sampled token, the
        input of its first row, which the request state already holds."""
        spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        draft_zero = scheduler_output.sink_draft_zero_req_ids
        if not draft_zero:
            return spec_tokens
        return {
            req_id: tokens[1:] if req_id in draft_zero else tokens
            for req_id, tokens in spec_tokens.items()
            if req_id not in draft_zero or len(tokens) > 1
        }

    def _set_sink_decoding(
        self, scheduler_output: SchedulerOutput, batch_req_state: "BatchReqState"
    ) -> None:
        """Marks the requests that are decoding (not finishing a prefill): the
        rows the detector counts as draft zero. With rejection on these are
        exactly the requests the scheduler gave a draft zero."""
        decoding = ~batch_req_state.is_prefilling_np
        assert self.sink is not None
        if self.sink.rejection:
            draft_zero = scheduler_output.sink_draft_zero_req_ids or set()
            for req_id, is_decoding in zip(batch_req_state.req_ids, decoding):
                assert (req_id in draft_zero) == bool(is_decoding), (
                    f"{req_id}: scheduler draft zero {req_id in draft_zero}, "
                    f"decoding {bool(is_decoding)}"
                )
        async_tensor_h2d(
            decoding.astype(np.int8), out=self._sink_decoding[: decoding.shape[0]]
        )

    def _sink_flags(self, input_batch: InputBatch) -> torch.Tensor:
        assert self.sink is not None
        columns = self.model.get_sink_residual_columns()
        flags = self.sink.flags(
            columns,
            input_batch.logits_indices,
            input_batch.cu_num_logits,
            input_batch.num_reqs,
            None
            if input_batch._ytree_batch is not None
            else getattr(self, "_dead_row_cut", None),
        )
        if envs.VLLM_SINK_DETECTOR_CHECK_RANKS:
            self._check_sink_flags_across_ranks(flags)
        return flags

    @staticmethod
    def _check_sink_flags_across_ranks(flags: torch.Tensor) -> None:
        """Lab check: every tensor-parallel rank flagged the same rows."""
        if get_tensor_model_parallel_world_size() == 1:
            return
        gathered = tensor_model_parallel_all_gather(flags[None], dim=0)
        if not bool((gathered == flags[None]).all()):
            raise RuntimeError(
                "Sink detector flags differ across tensor-parallel ranks: "
                f"{gathered.tolist()}"
            )

    def _apply_sink(
        self,
        sampler_output: SamplerOutput,
        input_batch: InputBatch,
        sink_flags: torch.Tensor,
    ) -> None:
        """The draft-zero policy and the step's sink events, on the device."""
        assert self.sink is not None and self.sampler is not None
        assert sampler_output.num_sampled is not None
        assert sampler_output.num_rejected is not None
        num_reqs = input_batch.num_reqs
        sampler_output.sink = self.sink.apply(
            sampler_output.sampled_token_ids,
            sampler_output.num_sampled,
            sampler_output.num_rejected,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self._sink_decoding[:num_reqs],
            sink_flags,
            logits_rows(input_batch)[0],
            sampler_output.sink_alternates,
            self.req_states.total_len.gpu,
            self.sampler.penalties_state.output_bin_counts,
        )

    def postprocess_sampled(
        self,
        idx_mapping: torch.Tensor,  # May include -1 for masked entries
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        query_start_loc: torch.Tensor | None = None,
        boundary_capture: torch.Tensor | None = None,
        logits_only: bool = False,
    ) -> None:
        # Update the number of computed tokens.
        if self.is_last_pp_rank:
            assert self.sampler is not None
            output_bin_counts = self.sampler.penalties_state.output_bin_counts
        else:
            output_bin_counts = None
        if (
            sampled_tokens.dim() == 2
            and sampled_tokens.shape[1] > self.num_draft_steps + 1 >= 2
            and getattr(self, "_step_draft_steps", self.num_speculative_steps)
            <= self.num_draft_steps
        ):
            sampled_tokens = sampled_tokens[:, : self.num_draft_steps + 1]
        post_update(
            idx_mapping,
            self.req_states.num_computed_tokens.gpu,
            self.req_states.last_sampled_tokens,
            output_bin_counts,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
            self.req_states.all_token_ids.gpu,
            self.req_states.total_len.gpu,
            self.boundary_checkpoint_state if boundary_capture is not None else None,
            boundary_capture,
        )

        # Full-checkpoint kernels retain every speculative state, so capture
        # selects an accepted column before postprocessing compacts it. Recovery
        # kernels only materialize the accepted state during postprocessing.
        recover_state = self.cache_config.use_kda_recoverssm
        if boundary_capture is not None and not recover_state:
            assert self.boundary_checkpoint_state is not None
            self.boundary_checkpoint_state.capture_mamba(idx_mapping, boundary_capture)

        if logits_only:
            return

        self.model_state.postprocess_state(
            idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu
        )
        if boundary_capture is not None and recover_state:
            assert self.boundary_checkpoint_state is not None
            self.boundary_checkpoint_state.capture_mamba(
                idx_mapping, boundary_capture, accepted_state_committed=True
            )

    def _merge_ec_connector_no_forward(
        self, scheduler_output: SchedulerOutput, output: ModelRunnerOutput
    ) -> ModelRunnerOutput:
        """Let the EC connector send/recv on a step with no work to run."""
        return ModelRunnerOutput.with_ec_conn_output(
            output,
            self.ec_connector.no_forward(scheduler_output).ec_connector_output,
        )

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
        profile_all_kv_cache_groups: bool = False,
        real_dummy_rows: bool = False,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        if not dummy_run:
            # Update the request states.
            self.update_pp_decode_requests()
            self.finish_requests(scheduler_output)
            self.free_states(scheduler_output)
            self.add_requests(scheduler_output)
            self.update_requests(scheduler_output)
            self.block_tables.apply_staged_writes()
            if (
                self.boundary_checkpoint_state is not None
                and self.speculator is not None
                and not isinstance(self.speculator, DFlashSpeculator)
            ):
                for new_req in scheduler_output.scheduled_new_reqs:
                    checkpoint = new_req.boundary_checkpoint
                    if (
                        checkpoint is not None
                        and not scheduler_output.boundary_logits_only
                    ):
                        assert new_req.prefill_token_ids is not None
                        self.boundary_checkpoint_state.replay_draft(
                            self,
                            new_req.req_id,
                            checkpoint.num_tokens,
                            checkpoint.auxiliary_block_ids[0],
                            token=new_req.prefill_token_ids[checkpoint.num_tokens],
                        )
            if scheduler_output.total_num_scheduled_tokens == 0:
                # No need to run the model.
                empty_output = self.kv_connector.no_forward(scheduler_output)
                return self._merge_ec_connector_no_forward(
                    scheduler_output, empty_output
                )

        # Get batch descriptor and sync across DP ranks.
        num_reqs = len(scheduler_output.num_scheduled_tokens)
        num_toks = scheduler_output.total_num_scheduled_tokens
        max_query_len = max(scheduler_output.num_scheduled_tokens.values())
        batch_req_state, uniform_tok_count = self.gather_batch_req_state(
            scheduler_output, dummy_run
        )
        if batch_req_state is not None:
            num_toks = batch_req_state.num_tokens
            if self.pcp_manager is not None:
                num_toks = self.pcp_manager.get_num_tokens_for_dispatch(
                    batch_req_state.num_scheduled_tokens,
                    batch_req_state.is_prefilling_np,
                )

        num_active_loras = 0
        if self.lora_config:
            req_ids = list(scheduler_output.num_scheduled_tokens.keys())
            num_active_loras = get_num_active_loras_for_dispatch(
                self.lora_config, self.lora_state, req_ids, dummy_run
            )

        skip_compiled = False
        if self.is_encoder_decoder and scheduler_output.scheduled_encoder_inputs:
            # Encoder-decoder models such as Whisper should run eager/non-compiled
            # when encoder inputs are scheduled, because this step updates
            # cross-attention cache with dynamic encoder outputs.
            skip_compiled = True
        max_cudagraph_query_len = getattr(
            self.model_state, "max_cudagraph_query_len", None
        )
        exceeds_cudagraph_query_len = (
            max_cudagraph_query_len is not None
            and (
                max_query_len > max_cudagraph_query_len
                or self.model_state.compacts_short_queries(batch_req_state)
            )
            and not self.model_state.can_use_single_request_prefill_graph(
                num_reqs, num_toks, scheduler_output.num_scheduled_tokens
            )
        )

        batch_desc, dp_sync = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            max_query_len=max_query_len,
            need_eager=is_profile or skip_compiled or exceeds_cudagraph_query_len,
            num_active_loras=num_active_loras,
            parallel_config=self.parallel_config,
            allow_ubatching=(
                self.ubatch_runner is not None and not skip_attn_for_dummy_run
            ),
            uniform_decode=uniform_tok_count == self.uniform_decode_query_len,
            allow_skip_drafts=getattr(scheduler_output, "skip_drafts", False),
        )

        if batch_desc.num_tokens == 0:
            # All DP ranks have zero tokens to run.
            empty_output = self.kv_connector.no_forward(scheduler_output)
            return self._merge_ec_connector_no_forward(scheduler_output, empty_output)

        cudagraph_stats = None
        if not dummy_run:
            # Common case.
            # Prepare all the inputs and copy to the input buffers.
            if self.observability_config.cudagraph_metrics:
                cudagraph_stats = make_cudagraph_stats(batch_desc, num_toks)
            assert batch_req_state is not None
            input_batch = self.prepare_inputs(
                scheduler_output, batch_req_state, batch_desc
            )
            # Deferred structured-output sampling back-fills the scheduler's
            # draft placeholders with exactly the drafts these inputs hold.
            self.draft_tokens_handler.set_consumed_draft_tokens(
                input_batch, self.req_states.draft_tokens
            )
            if scheduler_output.boundary_logits_only:
                assert self.boundary_checkpoint_state is not None
                assert input_batch.num_reqs == 1
                checkpoint = scheduler_output.scheduled_new_reqs[0].boundary_checkpoint
                assert checkpoint is not None
                input_batch.positions.fill_(checkpoint.num_tokens - 1)
                prefill_tokens = scheduler_output.scheduled_new_reqs[
                    0
                ].prefill_token_ids
                assert prefill_tokens is not None
                input_batch.input_ids.fill_(prefill_tokens[-1])
                input_batch.seq_lens.fill_(checkpoint.num_tokens)
                input_batch.seq_lens_cpu_upper_bound.fill_(checkpoint.num_tokens)
                hidden_states = self.boundary_checkpoint_state.get_hidden_states(
                    checkpoint.auxiliary_block_ids[0]
                )
                # Connector metadata can carry stores for other requests even
                # when this request resumes without an attention forward.
                self.kv_connector.pre_forward(scheduler_output)
                skip_drafts = (
                    dp_sync.skip_drafts
                    if dp_sync is not None
                    else getattr(scheduler_output, "skip_drafts", False)
                )
                self.execute_model_state = ExecuteModelState(
                    input_batch=input_batch,
                    attn_metadata=None,
                    slot_mappings_by_layer=None,
                    hidden_states=hidden_states,
                    aux_hidden_states=None,
                    dp_sync=dp_sync,
                    finished_req_ids=scheduler_output.finished_req_ids,
                    ec_connector_output=None,
                    routed_experts=None,
                    cudagraph_stats=cudagraph_stats,
                    num_spec_tokens_to_schedule=(
                        0
                        if skip_drafts
                        else scheduler_output.resolve_num_spec_tokens_to_schedule(
                            self.num_draft_steps
                        )
                    ),
                    boundary_logits_only=True,
                    boundary_aux_block_id=checkpoint.auxiliary_block_ids[0],
                )
                return None
            block_tables, slot_mappings = self.prepare_attn(input_batch)
            if self.ytree_manager is not None:
                if input_batch.tree_mask is not None:
                    input_batch._ytree_batch = self.ytree_manager.prepare_batch(
                        input_batch,
                        self.req_states.num_computed_tokens.gpu,
                        self.req_states.prefill_len.gpu,
                        dead_row_cut=self._dead_row_cut,
                    )
                else:
                    self.ytree_manager.clear_batch_trees(
                        input_batch.idx_mapping,
                        input_batch.idx_mapping_np,
                    )
            # Mamba "align" pre-copy: migrate recurrent state across block
            # boundaries before the forward. Runs only on real batches, and
            # before model_state.prepare_attn gathers num_accepted_tokens so the
            # boundary reset is visible to the attention metadata.
            self.model_state.preprocess_state(
                input_batch,
                block_tables,
                self.kv_cache_config,
                self.req_states.num_computed_tokens.gpu,
            )

            if self.lora_config:
                # Activate LoRA adapters.
                lora_inputs = self.lora_state.make_lora_inputs(
                    input_batch.req_ids,
                    input_batch.idx_mapping_np,
                    input_batch.num_scheduled_tokens,
                )
                self._set_active_loras(*lora_inputs)
        else:
            # No actual tokens to run. A dummy run for DP or memory profiling.
            padded_num_reqs = batch_desc.num_reqs or num_reqs
            max_q = batch_desc.max_query_len or batch_desc.num_tokens
            dummy_num_reqs = (
                num_reqs
                if not is_profile
                and self.pcp_manager is None
                and 0 < num_reqs <= padded_num_reqs
                and num_reqs * max_q >= batch_desc.num_tokens
                else padded_num_reqs
            )
            input_batch = InputBatch.make_dummy(
                dummy_num_reqs,
                batch_desc.num_tokens,
                self.input_buffers,
                max_query_len=batch_desc.max_query_len,
                num_reqs_after_padding=padded_num_reqs,
            )
            if self.pcp_manager is not None:
                input_batch = self.pcp_manager.prepare_inputs_to_capture(input_batch)
            if skip_attn_for_dummy_run:
                assert batch_desc.cg_mode != CUDAGraphMode.FULL, (
                    "Attention metadata must be prepared for dummy runs when using "
                    "FULL cudagraph mode."
                )
                block_tables = None
                slot_mappings = None
            else:
                block_tables, slot_mappings = self.prepare_dummy_attn(
                    input_batch, valid_dummy_state_slots
                )
            if not skip_attn_for_dummy_run and context_len:
                assert block_tables is not None
                set_dummy_context(
                    input_batch,
                    self.block_tables,
                    context_len,
                    self.kv_cache_config.num_blocks,
                    self.max_model_len,
                    input_block_tables=block_tables,
                )
            elif not skip_attn_for_dummy_run and profile_all_kv_cache_groups:
                # The attention profile's minimal cache has one block per group.
                assert block_tables is not None
                assign_dummy_blocks(
                    self.block_tables,
                    block_tables,
                    input_batch.num_reqs,
                    input_batch.max_query_len
                    or int(input_batch.num_scheduled_tokens.max()),
                    self.kv_cache_config.num_blocks,
                )
            if real_dummy_rows:
                # The engine grid's real_rows shapes: the rows route and read
                # their context.
                assert block_tables is not None
                slot_mappings = self._real_dummy_rows(
                    input_batch, block_tables, context_len
                )

        attn_metadata = None
        slot_mappings_by_layer = None
        if not (dummy_run and skip_attn_for_dummy_run):
            input_batch.dcp_local_seq_lens = maybe_prepare_dcp_local_seq_lens(
                (
                    self.pcp_manager.input_buffers
                    if self.pcp_manager is not None
                    else self.input_buffers
                ).dcp_local_seq_lens,
                input_batch.seq_lens,
                input_batch.num_reqs,
                self.dcp_size,
                self.dcp_rank,
                self.cp_interleave,
                num_reqs_padded=input_batch.num_reqs_after_padding,
            )
        ubatch_state: UBatchState | None = None
        if batch_desc.num_ubatches > 1:
            assert self.ubatch_runner is not None
            assert block_tables is not None and slot_mappings is not None
            ubatch_state = self.ubatch_runner.prepare(
                input_batch,
                block_tables,
                slot_mappings,
                cg_mode=batch_desc.cg_mode,
                for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
            )
        elif not (dummy_run and skip_attn_for_dummy_run):
            if (
                not dummy_run
                and batch_desc.cg_mode == CUDAGraphMode.FULL
                and self.cudagraph_manager is not None
                and getattr(
                    self.cudagraph_manager, "captures_full_attn_metadata", False
                )
                # An active KV connector's pre_forward reads the step's metadata.
                and self.kv_connector is NO_OP_KV_CONNECTOR
                and (
                    self.speculator is None
                    or not getattr(
                        self.speculator, "uses_target_attn_metadata", True
                    )
                )
            ):
                stage_full_cg = getattr(
                    self.model_state, "stage_full_cudagraph_attn", None
                )
                if callable(stage_full_cg):
                    stage_full_cg(input_batch)
            else:
                assert slot_mappings is not None
                slot_mappings_by_layer = build_slot_mappings_by_layer(
                    slot_mappings, self.kv_cache_config
                )
                assert block_tables is not None
                attn_groups = self.attn_groups
                if dummy_run and is_profile and not profile_all_kv_cache_groups:
                    # Mamba layers take a cheap warmup path with no metadata;
                    # attention metadata is still built so those kernels tune.
                    attn_groups = [
                        [
                            g
                            for g in groups
                            if not isinstance(g.kv_cache_spec, MambaSpec)
                        ]
                        for groups in attn_groups
                    ]
                attn_metadata = self.model_state.prepare_attn(
                    input_batch,
                    batch_desc.cg_mode,
                    block_tables,
                    slot_mappings,
                    attn_groups,
                    self.kv_cache_config,
                    # FULL replay reads capture-time metadata buffers. Re-stage them
                    # from the zeroed dummy block tables instead of retaining state
                    # indices from the previous real batch.
                    for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
                )

        input_ids = input_batch.input_ids
        inputs_embeds = None
        ec_connector_output = None
        if self.uses_inputs_embeds and self.is_first_pp_rank:
            # Prepare inputs_embeds (MM encoder outputs and/or prompt_embeds
            # overlay). Only first PP rank prepares them.
            if dummy_run:
                # Obtain embeddings of correct shape for compiled model.
                inputs_embeds = self.model_state.dummy_inputs_embeds(
                    input_batch.num_tokens_after_padding
                )
                if real_dummy_rows and inputs_embeds is not None:
                    # Real rows embed their tokens, as prepare_inputs_embeds does.
                    inputs_embeds[: input_batch.num_tokens] = (
                        self.model.embed_input_ids(
                            input_ids[: input_batch.num_tokens]
                        )
                    )
            else:
                scheduled_encoder_inputs = scheduler_output.scheduled_encoder_inputs
                if self.supports_mm_inputs and self.lora_config is not None:
                    set_active_mm_loras(
                        model=self.model,
                        lora_manager=self.lora_manager,
                        encoder_cache=self.encoder_cache,
                        req_id_to_index=self.req_states.req_id_to_index,
                        lora_state=self.lora_state,
                        scheduled_encoder_inputs=scheduled_encoder_inputs,
                    )
                with self.ec_connector.maybe_get_output(
                    scheduler_output
                ) as ec_connector_output:
                    inputs_embeds = self.model_state.prepare_inputs_embeds(
                        scheduled_encoder_inputs, input_batch, self.req_states
                    )
        model_inputs = {
            "input_ids": input_ids,
            "positions": input_batch.positions,
            "inputs_embeds": inputs_embeds,
            "intermediate_tensors": None,
            # NOTE: Values returned by `prepare_inputs` will override the default
            # values above.
            **self.model_state.prepare_inputs(input_batch, self.req_states),
        }
        normalize_model_token_inputs(self.model, model_inputs)
        if not self.is_first_pp_rank:
            # Update for non-first PP ranks.
            if not getattr(self.model, "requires_raw_input_tokens", False):
                model_inputs["input_ids"] = None
            model_inputs["inputs_embeds"] = None

            # Prepare the intermediate tensors.
            assert intermediate_tensors is not None
            assert self.intermediate_tensors is not None
            n = input_batch.num_tokens_after_padding
            new_tensors = {
                k: v[:n]
                if dummy_run
                else v[:n].copy_(intermediate_tensors.tensors[k][:n])
                for k, v in self.intermediate_tensors.tensors.items()
            }
            model_inputs["intermediate_tensors"] = IntermediateTensors(new_tensors)
            del intermediate_tensors

        # Update the EPLB meta.
        ubatch_slices = ubatch_state.slices if ubatch_state is not None else None
        self.eplb.prepare_forward(
            self.model_config, input_batch.num_tokens, ubatch_slices
        )

        if not dummy_run:
            self._last_batch_cg_mode = batch_desc.cg_mode
            max_cg_tokens = (
                getattr(self.compilation_config, "max_cudagraph_capture_size", None)
                or 0
            )
            has_prefill = (
                batch_req_state.has_prefill
                if batch_req_state is not None
                else max_query_len > self.decode_query_len
            )
            if batch_desc.cg_mode == CUDAGraphMode.NONE and (
                (
                    has_prefill
                    and input_batch.num_tokens_after_padding > max_cg_tokens
                )
                or bool(scheduler_output.scheduled_encoder_inputs)
            ):
                self._pending_post_prefill_cache_flush = True

        self.step_timing.record_batch(
            input_batch, batch_desc.cg_mode == CUDAGraphMode.FULL
        )
        self.step_timing.forward_start()

        connector_kwargs = dict(
            scheduler_output=scheduler_output,
            request_state_indices=input_batch.idx_mapping,
            request_ids=input_batch.req_ids,
            num_tokens=input_batch.num_tokens,
        )

        if self.ml5_ytree_manager is not None:
            if dummy_run:
                self.ml5_ytree_manager.disarm_step()
            else:
                self.ml5_ytree_manager.prepare_step_ctrl(
                    input_batch,
                    self.sampler,
                    bool(self.sink is not None and self.sink.rejection),
                )

        self._prepare_weightless_glp_rows(input_batch, dummy_run)

        # Run model.
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            # Use explicit cudagraph replay for FULL mode.
            # NOTE(woosuk): Here, we don't need to pass the input tensors,
            # because they are already copied to the CUDA graph input buffers.
            assert self.cudagraph_manager is not None
            self.kv_connector.pre_forward(
                **connector_kwargs, attn_metadata=attn_metadata
            )
            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
        else:
            # For piecewise and eager mode, just call model().
            batch_descriptor = BatchDescriptor(
                num_tokens=input_batch.num_tokens_after_padding,
                num_reqs=(
                    batch_desc.num_reqs
                    if batch_desc.num_tokens
                    == self.model_state.single_request_prefill_cudagraph_tokens
                    else None
                ),
                has_lora=self.lora_config is not None,
                num_active_loras=batch_desc.num_active_loras,
            )

            with set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=input_batch.num_tokens_after_padding,
                cudagraph_runtime_mode=batch_desc.cg_mode,
                num_tokens_across_dp=(
                    dp_sync.num_tokens_across_dp if dp_sync is not None else None
                ),
                batch_descriptor=batch_descriptor,
                ubatch_slices=ubatch_slices,
                slot_mapping=slot_mappings_by_layer,
                skip_compiled=skip_compiled,
                is_padding=input_batch.is_padding,
                moe_prefill_metadata=(
                    self._build_moe_prefill_metadata(input_batch)
                    if not dummy_run
                    else None
                ),
            ):
                self.kv_connector.pre_forward(**connector_kwargs)
                if ubatch_state is not None:
                    assert self.ubatch_runner is not None
                    model_output = self.ubatch_runner.run(
                        self.model, model_inputs, ubatch_state
                    )
                elif batch_desc.cg_mode == CUDAGraphMode.PIECEWISE:
                    # Run the PIECEWISE graph (compiled PW cudagraph or breakable
                    # cudagraph, chosen inside run_pw_graph). cg_mode is only
                    # PIECEWISE after the cudagraph manager exists.
                    assert self.cudagraph_manager is not None
                    model_output = self.cudagraph_manager.run_pw_graph(
                        self.model, model_inputs
                    )
                else:
                    # Eager (NONE): call the raw model directly.
                    l42_ctx = self._maybe_ernie_l42_trim_context(
                        input_batch, dummy_run
                    )
                    if l42_ctx is not None:
                        with l42_ctx:
                            model_output = self.model(**model_inputs)
                    else:
                        model_output = self.model(**model_inputs)

        if self.ml5_ytree_manager is not None:
            self.ml5_ytree_manager.reset_step_ctrl()

        self.kv_connector.finish_forward()

        if self.is_last_pp_rank:
            if self.use_aux_hidden_state_outputs:
                assert isinstance(model_output, tuple)
                hidden_states, aux_hidden_states = model_output
            else:
                assert isinstance(model_output, torch.Tensor)
                hidden_states = model_output
                aux_hidden_states = None
            output_intermediate_tensors = None
        else:
            assert isinstance(model_output, IntermediateTensors)
            hidden_states = None
            aux_hidden_states = None
            output_intermediate_tensors = model_output

        routed_experts = None
        if not dummy_run and (capturer := self.routed_experts_capturer) is not None:
            assert slot_mappings is not None
            routed_experts = capturer.get_routed_experts(slot_mappings, num_toks)

        finished_req_ids = scheduler_output.finished_req_ids
        # Propose no drafts (K=0) when no DP rank's scheduled requests can use them.
        skip_drafts = (
            dp_sync.skip_drafts
            if dp_sync is not None
            else getattr(scheduler_output, "skip_drafts", False)
        )
        self.execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            attn_metadata=attn_metadata,
            slot_mappings_by_layer=slot_mappings_by_layer,
            hidden_states=hidden_states,
            aux_hidden_states=aux_hidden_states,
            dp_sync=dp_sync,
            finished_req_ids=finished_req_ids,
            ec_connector_output=ec_connector_output,
            routed_experts=routed_experts,
            cudagraph_stats=cudagraph_stats,
            num_spec_tokens_to_schedule=(
                0
                if skip_drafts
                else scheduler_output.resolve_num_spec_tokens_to_schedule(
                    self.num_draft_steps
                )
            ),
        )

        if not self.is_last_pp_rank:
            # Non-last PP rank: return IntermediateTensors for sending.
            assert output_intermediate_tensors is not None
            assert self.pp_handler is not None
            relayed = self.pp_handler.relay_aux_hidden_states(
                model_inputs["intermediate_tensors"], output_intermediate_tensors
            )
            if (
                not dummy_run
                and batch_desc.cg_mode == CUDAGraphMode.FULL
                and getattr(self, "_pending_post_prefill_cache_flush", False)
            ):
                self._pending_post_prefill_cache_flush = False
                reclaim_uma_memory(getattr(self, "device", None), synchronize=False)
            return relayed
        if self.layer_progress is not None and not dummy_run:
            # The engine core decides the next step once this one reaches the layer.
            return self.layer_progress.reply()
        return None

    @torch.inference_mode()
    @step_eplb_after()
    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> AsyncOutput | ModelRunnerOutput | None:
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None

        input_batch = self.execute_model_state.input_batch
        attn_metadata = self.execute_model_state.attn_metadata
        slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
        hidden_states = self.execute_model_state.hidden_states
        aux_hidden_states = self.execute_model_state.aux_hidden_states
        dp_sync = self.execute_model_state.dp_sync
        finished_req_ids = self.execute_model_state.finished_req_ids
        ec_connector_output = self.execute_model_state.ec_connector_output
        routed_experts = self.execute_model_state.routed_experts
        cudagraph_stats = self.execute_model_state.cudagraph_stats
        num_spec_tokens_to_schedule = (
            self.execute_model_state.num_spec_tokens_to_schedule
        )
        boundary_logits_only = self.execute_model_state.boundary_logits_only
        boundary_aux_block_id = self.execute_model_state.boundary_aux_block_id
        self.execute_model_state = None

        if not self.is_last_pp_rank:
            # Non-last PP rank: hidden_states is None because this rank produced
            # IntermediateTensors instead of final hidden states. Receive the
            # sampled tokens broadcast from the last rank and update local state.
            assert self.pp_handler is not None
            all_decode_next = self.pp_handler.receive(input_batch)
            # Optimistically update num_computed_tokens for entire batch here.
            # Will be adjusted for rejections if necessary in update_requests.
            self.postprocess_num_computed_tokens(input_batch)
            if not all_decode_next:
                # Might contain non-final prefill chunks, which will be scheduled
                # in the immediate next step (rather than in pp_size steps).
                self.model_state.postprocess_state(input_batch.idx_mapping, 0)

            # Post-step KV connector related operations.
            kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
            # The first PP rank holds the encoder cache, so pass its EC output on.
            output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
            return ModelRunnerOutput.with_ec_conn_output(output, ec_connector_output)

        # Last rank: sample tokens
        draft_hidden_states = hidden_states
        assert draft_hidden_states is not None
        hidden_states, input_batch = pcp.maybe_restore_pcp_for_sampling(
            self.pcp_manager, hidden_states, input_batch
        )
        if self.pcp_manager is not None and aux_hidden_states is not None:
            aux_hidden_states = [
                self.pcp_manager.restore_hidden_states(states)
                for states in aux_hidden_states
            ]

        self._ml5_ytree_verdict = None
        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )
        ml5_ytree_verdict = self._ml5_ytree_verdict
        self._ml5_ytree_verdict = None
        if ml5_ytree_verdict is not None and self.ml5_tree_compactor is not None:
            self.ml5_tree_compactor.compact_if_alt_won(
                ml5_ytree_verdict,
                slot_mappings_by_layer,
                attn_metadata,
                draft_hidden_states,
                fallback_slot_mappings=self.block_tables.slot_mappings,
            )
        ytree_alt_won: torch.Tensor | None = None
        if input_batch._ytree_verdict is not None:
            ytree_batch, accepted_nodes, ytree_alt_won = input_batch._ytree_verdict
            input_batch._ytree_verdict = None
            if self.tree_kv_compactor is not None:
                self.tree_kv_compactor.compact_from_slot_mappings(
                    self.block_tables.slot_mappings,
                    input_batch.query_start_loc,
                    num_sampled,
                    accepted_nodes,
                    ytree_alt_won,
                    max_commit_steps=ytree_batch.max_tree_depth + 1,
                )
            if self.ytree_manager is not None:
                self.ytree_manager.compact_post_verify(
                    input_batch,
                    ytree_batch.prefix_lens,
                    num_sampled,
                    accepted_nodes,
                    ytree_alt_won,
                    draft_hidden_states,
                    aux_hidden_states,
                )

        if self.pp_handler is not None:
            # Broadcast to non-last PP ranks (handles spec decode multi-token).
            self.pp_handler.broadcast(
                sampler_output.sampled_token_ids,
                num_sampled,
                num_rejected,
                input_batch,
            )

        assert self.prompt_logprobs_worker is not None
        prompt_logprobs_dict = self.prompt_logprobs_worker.compute_prompt_logprobs(
            self.model.compute_logits,
            hidden_states,
            input_batch,
            self.req_states.all_token_ids.gpu,
            self.req_states.num_computed_tokens.gpu,
            self.req_states.prompt_len.np,
        )

        # Prepare the model runner output.
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            # NOTE(woosuk): req_id_to_index is unused in this model runner.
            # Only for compatibility with the existing model runner and scheduler.
            req_id_to_index={req_id: i for i, req_id in enumerate(input_batch.req_ids)},
            sampled_token_ids=None,  # type: ignore
            prompt_logprobs_dict=prompt_logprobs_dict,  # type: ignore[arg-type]
            cudagraph_stats=cudagraph_stats,
        )
        num_verified_draft_tokens = (
            self.adaptive_verification.get_verified_draft_counts(
                input_batch.num_reqs, self._dead_row_cut
            )
            if self.adaptive_verification is not None
            and input_batch.num_draft_tokens_per_req is not None
            else None
        )
        # Start async output copy here so that it can overlap with speculator proposal.
        boundary_state = (
            None if boundary_logits_only else self.boundary_checkpoint_state
        )
        boundary_capture = None
        if boundary_state is None:
            async_output = AsyncOutput(
                model_runner_output=model_runner_output,
                sampler_output=sampler_output,
                num_sampled_tokens=num_sampled,
                main_stream=self.main_stream,
                copy_stream=self.output_copy_stream,
                check_ep_fault=self.check_ep_fault,
                routed_experts=routed_experts,
                num_verified_draft_tokens=num_verified_draft_tokens,
            )
        else:
            boundary_capture = torch.empty(
                (3, input_batch.num_reqs, NUM_BOUNDARY_CHECKPOINT_SLOTS),
                dtype=torch.int32,
                device=self.device,
            )

        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
        # The encoder runner exists only on the first PP rank, so later ranks
        # have no cached embeddings to gather.
        if (
            self.speculator is not None
            and self.speculator.supports_mm_inputs
            and self.model_state.supports_mm_inputs
        ):
            # Get cached multimodal embeddings for draft forward.
            # NOTE: This is done here because postprocess updates
            # num_computed_prefill_tokens.
            # The EAGLE/MTP drafter reads one position ahead of the target.
            # TODO(TheEpicDolphin): Gather MM embeddings for all speculative
            # steps during multi-module MTP.
            mm_inputs = self.model_state.gather_mm_embeddings(
                input_batch, draft_lookahead=1
            )

        # Postprocess results and update request states.
        # NOTE: This is intentionally done after creating the AsyncOutput,
        # ensuring that `copy_event` is recorded before calling postprocess.
        # This sequencing may slightly reduce latency as async D2H copy does not
        # need to wait for the postprocess to finish.
        self.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            None if boundary_logits_only else input_batch.query_start_loc,
            boundary_capture,
            logits_only=boundary_logits_only,
        )
        if boundary_state is not None:
            assert boundary_capture is not None
            spec_hidden = None
            if self.speculator is not None and not isinstance(
                self.speculator, DFlashSpeculator
            ):
                spec_hidden = hidden_states
                if hasattr(self.model, "get_mtp_target_hidden_states"):
                    spec_hidden = self.model.get_mtp_target_hidden_states()
            boundary_state.capture_auxiliary(
                input_batch.idx_mapping, boundary_capture, hidden_states, spec_hidden
            )
            async_output = AsyncOutput(
                model_runner_output=model_runner_output,
                sampler_output=sampler_output,
                num_sampled_tokens=num_sampled,
                main_stream=self.main_stream,
                copy_stream=self.output_copy_stream,
                check_ep_fault=self.check_ep_fault,
                routed_experts=routed_experts,
                boundary_checkpoint_tokens=boundary_capture[0],
                num_verified_draft_tokens=num_verified_draft_tokens,
            )

        draft_tokens_for_next_step: torch.Tensor | None = None
        if (
            self.speculator is not None
            and boundary_logits_only
            and num_spec_tokens_to_schedule > 0
        ):
            assert self.boundary_checkpoint_state is not None
            draft_tokens_for_next_step = self.boundary_checkpoint_state.replay_draft(
                self,
                input_batch.req_ids[0],
                int(input_batch.seq_lens_cpu_upper_bound[0]),
                boundary_aux_block_id,
                num_speculative_tokens=num_spec_tokens_to_schedule,
            )
            tilelang_inputs.scatter_rows(
                input_batch.idx_mapping,
                draft_tokens_for_next_step,
                self.req_states.draft_tokens,
            )
        elif self.speculator is not None and not boundary_logits_only and (
            num_spec_tokens_to_schedule > 0
            or isinstance(
                self.speculator, (DFlashSpeculator, AutoRegressiveSpeculator)
            )
        ):
            assert self.sampler is not None
            if (
                isinstance(self.speculator, DraftModelSpeculator)
                and self.speculator.acceptance_estimator is not None
            ):
                observed_rejected = num_rejected
                if sampler_output.sink is not None:
                    # A rejected draft zero left the drafts unjudged.
                    observed_rejected = observed_rejected.masked_fill(
                        sampler_output.sink.events[:, 0] == SinkOutcome.REJECTED, 0
                    )
                if (
                    ml5_ytree_verdict is not None
                    and self.ml5_ytree_manager is not None
                ):
                    obs_idx_mapping, observed_rejected = (
                        self.ml5_ytree_manager.adjust_observation(
                            input_batch.idx_mapping,
                            observed_rejected,
                            ml5_ytree_verdict,
                        )
                    )
                elif ytree_alt_won is not None and self.ytree_manager is not None:
                    obs_idx_mapping = self.ytree_manager.mask_obs_idx_mapping(
                        input_batch.idx_mapping, ytree_alt_won
                    )
                else:
                    obs_idx_mapping = input_batch.idx_mapping
                self.speculator.observe_verification(
                    obs_idx_mapping,
                    num_sampled,
                    observed_rejected,
                    dead_row_cut=self._dead_row_cut,
                    copy_int_state=(
                        self.copy_drafter.int_state
                        if self.copy_drafter is not None
                        else None
                    ),
                    temperatures_np=self.sampler.sampling_states.temperature.np,
                    idx_mapping_np=input_batch.idx_mapping_np,
                    temperatures_gpu=self.sampler.sampling_states.temperature.gpu,
                )
            # Let the target override the hidden state fed to the drafter
            # (_mtp_target_states).
            spec_hidden_states = _mtp_target_states(self.model, draft_hidden_states)
            if (
                isinstance(self.sampler, GPUWatermarkSampler)
                and num_spec_tokens_to_schedule > 0
            ):
                self.speculator.prepare_watermarking(
                    self.sampler._get_contexts(input_batch.idx_mapping),
                    self.sampler.watermarking.gpu[input_batch.idx_mapping],
                )
            if self.copy_drafter is not None and num_spec_tokens_to_schedule > 0:
                # Match the updated histories and update the copy state on the
                # model stream. Attach next-step alloc's asynchronous host copy
                # before DSpark, preserving its early delivery to the scheduler.
                # Requests still mid-prefill after this step have not reached the
                # end of their prompt yet and must not be matched.
                match_idx_mapping = None
                if input_batch.has_prefill:
                    incomplete_prefill_np = (
                        input_batch.num_computed_prefill_tokens_np
                        + input_batch.num_scheduled_tokens
                        < input_batch.prefill_len_np
                    )
                    if incomplete_prefill_np.any():
                        match_idx_mapping = async_tensor_h2d(
                            np.where(
                                incomplete_prefill_np, -1, input_batch.idx_mapping_np
                            ),
                            dtype=input_batch.idx_mapping.dtype,
                            device=self.device,
                        )
                verified = num_verified_draft_tokens
                self.copy_drafter.prepare_alloc(
                    input_batch.idx_mapping,
                    num_sampled,
                    verified,
                    self._dead_row_cut if verified is not None else None,
                    match_idx_mapping=match_idx_mapping,
                )
                self.copy_drafter.attach_async_output(
                    async_output,
                    input_batch.num_reqs,
                    self.output_copy_stream,
                    self.main_stream,
                )
            effective_spec_tokens = num_spec_tokens_to_schedule
            if (
                self.copy_drafter is not None
                and num_spec_tokens_to_schedule > 1
                and not input_batch.has_prefill
                and input_batch.num_reqs > 0
                and int(input_batch.num_scheduled_tokens.min())
                > 1 + self.num_draft_steps
            ):
                # Active CopyDrafter streak: run 1-step draft prefill to keep
                # the MTP KV cache exact and produce 1 fallback draft token,
                # skipping K-1 multi-step neural MTP decode forwards.
                effective_spec_tokens = 1
            with use_workspace_lane(self._draft_workspace_lane):
                if boundary_state is not None:
                    self.speculator.boundary_checkpoint_capture = (
                        boundary_state,
                        input_batch.idx_mapping,
                        boundary_capture,
                    )
                draft_tokens = self.speculator.propose(
                    input_batch,
                    attn_metadata,
                    slot_mappings_by_layer,
                    spec_hidden_states,
                    aux_hidden_states,
                    num_sampled,
                    num_rejected,
                    self.req_states.last_sampled_tokens,
                    self.req_states.next_prefill_tokens,
                    self.sampler.sampling_states.temperature.gpu,
                    self.sampler.sampling_states.seeds.gpu,
                    dp_sync=dp_sync,
                    num_speculative_tokens=effective_spec_tokens,
                    mm_inputs=mm_inputs,
                )
                if boundary_state is not None:
                    self.speculator.boundary_checkpoint_capture = None
                if effective_spec_tokens < num_spec_tokens_to_schedule:
                    self.speculator.draft_token_confidence_probs[
                        : input_batch.num_reqs,
                        effective_spec_tokens : self.num_draft_steps,
                    ] = 0.0
                    if hasattr(self.speculator, "clear_stoch_from_step"):
                        self.speculator.clear_stoch_from_step(
                            input_batch.idx_mapping[: input_batch.num_reqs],
                            effective_spec_tokens,
                        )
                    draft_tokens = self.speculator.draft_tokens[
                        : input_batch.num_reqs, : self.num_draft_steps
                    ]
                if num_spec_tokens_to_schedule > 0:
                    draft_tokens = limit_draft_tokens(
                        draft_tokens,
                        num_spec_tokens_to_schedule,
                        self.num_draft_steps,
                    )
                else:
                    draft_tokens = draft_tokens[:, :0]
                    if self.ytree_manager is not None:
                        self.ytree_manager.clear_batch_trees(
                            input_batch.idx_mapping,
                            input_batch.idx_mapping_np,
                        )
                    if self.ml5_ytree_manager is not None and input_batch.num_reqs > 0:
                        self.ml5_ytree_manager.clear_requests(input_batch.idx_mapping)
            confidences = self.speculator.draft_token_confidence_probs
            planned_confidences = None
            if self.copy_drafter is not None and num_spec_tokens_to_schedule > 0:
                # A request whose context repeats its own earlier text takes the
                # copy in place of DSpark's drafts. Warmup runs without adaptive
                # verification (fixed draft counts); its rows verify none.
                draft_tokens, confidences, planned_confidences = (
                    self.copy_drafter.propose(
                        input_batch.idx_mapping, draft_tokens, confidences
                    )
                )
                if hasattr(self.speculator, "clear_stoch_on_copy_override"):
                    self.speculator.clear_stoch_on_copy_override(
                        input_batch.idx_mapping[: input_batch.num_reqs],
                        self.copy_drafter.int_state,
                    )
                copy_cap = getattr(self, "_copy_multi_max_drafts", 0)
                if (
                    copy_cap > 0
                    and input_batch.num_reqs
                    >= getattr(self, "_copy_multi_min_reqs", 4)
                    and confidences is not None
                    and confidences.shape[1] > copy_cap
                ):
                    # Bound C>=4 batch verification to <= 16 tokens/req so 8*16 = 128
                    # stays inside Wave 4D-1 unified M<=128 tiled MoE dispatch and one
                    # copy-heavy request never forces 7 peer requests onto CSR GEMM.
                    confidences[: input_batch.num_reqs, copy_cap:].zero_()
                    if (
                        planned_confidences is not None
                        and planned_confidences is not confidences
                        and planned_confidences.shape[1] > copy_cap
                    ):
                        planned_confidences[: input_batch.num_reqs, copy_cap:].zero_()
                if self.ytree_manager is not None:
                    self.ytree_manager.mask_copy_overrides(
                        input_batch.idx_mapping, self.copy_drafter.int_state
                    )
            if self.ml5_ytree_manager is not None and num_spec_tokens_to_schedule > 0:
                self.ml5_ytree_manager.plan_draft_tree(
                    input_batch,
                    self.sampler,
                    self.speculator,
                    draft_tokens,
                    confidences,
                    self.req_states,
                    self.copy_drafter,
                )
            num_draft_tokens = draft_tokens.shape[1]
            if num_draft_tokens > 0:
                # Into the request states, and read back for the next step.
                if self.draft_tokens_handler.track_consumed_drafts:
                    tilelang_inputs.scatter_rows(
                        input_batch.idx_mapping,
                        draft_tokens,
                        self.req_states.draft_tokens,
                        gather=False,
                    )
                    draft_tokens_for_next_step = draft_tokens
                else:
                    draft_tokens_for_next_step = tilelang_inputs.scatter_rows(
                        input_batch.idx_mapping,
                        draft_tokens,
                        self.req_states.draft_tokens,
                        gather=True,
                    )
            else:
                draft_tokens_for_next_step = draft_tokens
            if (
                self.adaptive_verification is not None
                and num_spec_tokens_to_schedule > 0
            ):
                self.adaptive_verification.record_confidences(
                    confidences, input_batch, planned=planned_confidences
                )
        elif self.speculator is not None:
            draft_tokens_for_next_step = self.req_states.draft_tokens[
                : input_batch.num_reqs, :0
            ]
            if self.ytree_manager is not None and input_batch.num_reqs > 0:
                self.ytree_manager.clear_batch_trees(
                    input_batch.idx_mapping,
                    input_batch.idx_mapping_np,
                )
            if self.ml5_ytree_manager is not None and input_batch.num_reqs > 0:
                self.ml5_ytree_manager.clear_requests(input_batch.idx_mapping)

        if self.num_speculative_steps > 0:
            # Spec-decode and diffusion LLMs both use draft tokens but the latter does
            # not have a speculator (i.e. self.speculator is None)
            self.draft_tokens_handler.set_draft_tokens(
                input_batch,
                (
                    draft_tokens_for_next_step
                    if draft_tokens_for_next_step is not None
                    else self.req_states.draft_tokens[input_batch.idx_mapping]
                ),
            )

            if self.pp_handler is not None:
                self.pp_handler.broadcast_drafts(
                    self.req_states.draft_tokens, input_batch
                )

        if boundary_state is not None:
            assert boundary_capture is not None
            boundary_state.capture_attention(
                input_batch.idx_mapping, boundary_capture, self.block_tables
            )

        if self.sink is not None:
            self.sink.log_counts(get_tensor_model_parallel_rank())

        # Post-step KV connector related operations.
        kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
        model_runner_output.kv_connector_output = kv_connector_output
        model_runner_output.ec_connector_output = ec_connector_output

        if (
            getattr(self, "_pending_post_prefill_cache_flush", False)
            and getattr(self, "_last_batch_cg_mode", None) == CUDAGraphMode.FULL
        ):
            self._pending_post_prefill_cache_flush = False
            reclaim_uma_memory(getattr(self, "device", None), synchronize=False)

        return async_output

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.draft_tokens_handler.get_draft_tokens()

    @torch.inference_mode()
    @step_eplb_after()
    def pool(self) -> AsyncPoolingOutput | ModelRunnerOutput | None:
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None

        input_batch = self.execute_model_state.input_batch
        hidden_states = self.execute_model_state.hidden_states
        finished_req_ids = self.execute_model_state.finished_req_ids
        ec_connector_output = self.execute_model_state.ec_connector_output
        self.execute_model_state = None

        # Post-step KV connector related operations.
        kv_connector_output = self.kv_connector.post_forward(finished_req_ids)

        if not self.is_last_pp_rank:
            self.postprocess_num_computed_tokens(input_batch)
            output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
            return ModelRunnerOutput.with_ec_conn_output(output, ec_connector_output)

        assert self.pooling_runner is not None
        pooler_output, finished_mask = self.pooling_runner.pool(
            hidden_states, input_batch, self.req_states
        )

        # Build the model runner output.
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            req_id_to_index={req_id: i for i, req_id in enumerate(input_batch.req_ids)},
            kv_connector_output=kv_connector_output,
            ec_connector_output=ec_connector_output,
        )
        async_output = AsyncPoolingOutput(
            model_runner_output=model_runner_output,
            pooler_output=pooler_output,
            finished_mask=finished_mask,
            main_stream=self.main_stream,
            copy_stream=self.output_copy_stream,
        )

        self.postprocess_num_computed_tokens(input_batch)
        return async_output

    def postprocess_num_computed_tokens(self, input_batch: InputBatch) -> None:
        # Update the number of computed tokens.
        post_update_num_computed_tokens(
            input_batch.idx_mapping,
            self.req_states.num_computed_tokens.gpu,
            input_batch.query_start_loc,
        )

    def shutdown(self) -> None:
        """Release GPU tensors (model weights, KV caches, workspace) so that
        memory is reclaimable when running in the same process."""
        torch.accelerator.synchronize()
        self.cudagraph_manager = None
        self.fast_prefill = None
        self.boundary_checkpoint_state = None
        self.ml5_ytree_manager = None
        self.ml5_tree_compactor = None
        if hasattr(self, "kv_caches"):
            self.kv_caches.clear()
        if hasattr(self, "attn_groups"):
            self.attn_groups.clear()
        if hasattr(self, "kv_cache_config"):
            del self.kv_cache_config
        if hasattr(self, "model_state") and self.model_state.supports_mm_inputs:
            self.model_state.encoder_runner.clear()
        free_before_shutdown(self.vllm_config)
        if hasattr(self, "model_state"):
            del self.model_state
        # Detach the layer-level KV/state cache tensors before dropping the
        # models; the model objects can outlive this runner.
        speculator = getattr(self, "speculator", None)
        if speculator is not None:
            if draft_model := getattr(speculator, "model", None):
                clear_layer_kv_caches(draft_model.modules())
            self.speculator = None
        if hasattr(self, "model"):
            clear_layer_kv_caches(self.model.modules())
            del self.model

        gc.collect()
        torch.accelerator.empty_cache()
        trim_host_heap()
        logger.debug("Cleaned up model weights, KV caches, and workspace")

    ########### EPLB methods start ###########
    @property
    def eplb_state(self):
        return self.eplb.state

    @eplb_state.setter
    def eplb_state(self, state) -> None:
        self.eplb.state = state

    @property
    def eep_eplb_suppressed(self) -> bool:
        return self.eplb.suppressed

    @eep_eplb_suppressed.setter
    def eep_eplb_suppressed(self, suppressed: bool) -> None:
        self.eplb.suppressed = suppressed

    def setup_eplb_from_mapping(
        self,
        expanded_physical_to_logical: torch.Tensor,
    ) -> None:
        self.eplb.setup_from_mapping(
            self.model,
            self.model_config,
            expanded_physical_to_logical,
        )

    ########### EPLB methods end ###########

    # Out-of-tree hardware runners can select a PCP manager class.
    @property
    def pcp_manager_cls(self) -> type[pcp.PCPManager]:
        return pcp.PCPManager


class ExecuteModelState(NamedTuple):
    input_batch: InputBatch
    attn_metadata: dict[str, Any] | None
    slot_mappings_by_layer: dict[str, torch.Tensor] | None
    hidden_states: torch.Tensor | None
    aux_hidden_states: list[torch.Tensor] | None
    dp_sync: DPSyncState | None
    finished_req_ids: set[str]
    ec_connector_output: ECConnectorOutput | None
    routed_experts: RoutedExpertsTensors | None
    cudagraph_stats: CUDAGraphStat | None
    num_spec_tokens_to_schedule: int
    boundary_logits_only: bool = False
    boundary_aux_block_id: int = 0


class BatchReqState(NamedTuple):
    """CPU request state for a scheduled batch, in batch (sorted) order."""

    req_ids: list[str]
    num_scheduled_tokens: np.ndarray  # [num_reqs]
    # May be less than scheduler_output.total_num_scheduled_tokens:
    # adaptive verification trims the draft budget before running.
    num_tokens: int
    idx_mapping_np: np.ndarray  # [num_reqs]
    prefill_len_np: np.ndarray  # [num_reqs]
    num_computed_prefill_tokens_np: np.ndarray  # [num_reqs]
    is_prefilling_np: np.ndarray  # [num_reqs]
    has_prefill: bool


def sort_batch_req_ids(
    num_tokens_per_req: dict[str, int],
    draft_tokens: dict[str, list[int]],
    decode_query_len: int,
) -> list[str]:
    # Order verification/decode -> short_extend -> prefill;
    # split_decodes_and_prefills relies on decode-like requests leading.
    key = lambda r: (
        not draft_tokens.get(r),
        (num := num_tokens_per_req[r]) != decode_query_len,
        num,
    )
    return sorted(num_tokens_per_req, key=key)
