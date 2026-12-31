// Generated from abi/anira.yml by tools/abi/gen.py; edit the registry, not this file.
// One typed method per entry point of the module: the C name, the C argument order without
// the out parameters and the anira_error, which the binding makes on the instance's stack. A
// string argument is copied to that stack, a written value is returned (several as an object),
// a failed anira_status throws an AniraError, an anira_bool is a boolean, a 64-bit integer a
// bigint and a pointer or a size a number. An enumeration entry (a uint32_t* count) keeps its
// pointers as arguments. An entry the registry marks ts_returns_status (abi/anira.yml) hands
// its anira_status back, as the C entry does, where every other binding throws a failed one:
// its @returns says so.

import { AniraError } from '../AniraError'
import { anira_status } from './enums'

/** The raw exports and runtime methods of one module instance that the bindings call. */
export interface AbiModule {
  _anira_status_string(_0: number): number
  _anira_abi_version(): number
  _anira_check_abi(_0: number): number
  _anira_version(): number
  _anira_version_string(): number
  _anira_drain_log(): number
  _anira_log_rt(_0: number, _1: number, _2: number, _3: number, _4: number): void
  _anira_log(_0: number, _1: number, _2: number): void
  _anira_tensor_init_host(_0: number, _1: number, _2: number, _3: number, _4: number): void
  _anira_tensor_init_pinned(_0: number, _1: number, _2: number, _3: number, _4: number): void
  _anira_tensor_init_host_planar(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number): void
  _anira_tensor_init_cuda(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number): void
  _anira_tensor_init_gl_buffer(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number): void
  _anira_tensor_init_vulkan(_0: number, _1: bigint, _2: bigint, _3: bigint, _4: bigint, _5: bigint, _6: number, _7: number, _8: number): void
  _anira_tensor_init_opaque_fd(_0: number, _1: number, _2: bigint, _3: number, _4: number, _5: number): void
  _anira_tensor_init_wgpu_buffer(_0: number, _1: number, _2: bigint, _3: number, _4: number, _5: number, _6: number): void
  _anira_tensor_init_dmabuf(_0: number, _1: number, _2: bigint, _3: bigint, _4: number, _5: number, _6: number, _7: number): void
  _anira_tensor_init_dlpack(_0: number, _1: number, _2: number): number
  _anira_tensor_data_f32(_0: number): number
  _anira_tensor_data(_0: number, _1: number): number
  _anira_tensor_plane(_0: number, _1: number, _2: number): number
  _anira_tensor_num_elements(_0: number): number
  _anira_tensor_extent(_0: number, _1: number): number
  _anira_sizeof(_0: number): number
  _anira_sync_token_reset(_0: number): void
  _anira_sync_token_dup(_0: number, _1: number): number
  _anira_registered_ext_kinds(_0: number, _1: number): number
  _anira_tensor_spec_create(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_tensor_spec_set_axis(_0: number, _1: number, _2: number, _3: bigint): number
  _anira_tensor_spec_set_window(_0: number, _1: bigint, _2: bigint, _3: bigint): number
  _anira_tensor_spec_set_window_quantum(_0: number, _1: bigint): number
  _anira_tensor_spec_set_time_ratio(_0: number, _1: bigint, _2: bigint): number
  _anira_tensor_spec_set_latency(_0: number, _1: bigint): number
  _anira_tensor_spec_set_state_source(_0: number, _1: number): number
  _anira_tensor_spec_set_ext(_0: number, _1: number, _2: number): number
  _anira_tensor_spec_set_ext_json(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_tensor_spec_destroy(_0: number): void
  _anira_contract_create_hard(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_contract_create_async(_0: number, _1: number): number
  _anira_contract_hard_set_host_blocks(_0: number, _1: number, _2: number, _3: number): number
  _anira_contract_hard_set_host_block_quantum(_0: number, _1: number): number
  _anira_contract_hard_set_budget(_0: number, _1: number, _2: number): number
  _anira_contract_hard_set_warmup(_0: number, _1: number, _2: number): number
  _anira_contract_hard_set_on_miss(_0: number, _1: number): number
  _anira_contract_hard_set_miss_fn(_0: number, _1: number, _2: number): number
  _anira_contract_hard_set_driver_ratio(_0: number, _1: number): number
  _anira_contract_hard_set_driver_wait(_0: number, _1: number): number
  _anira_contract_hard_set_ring_dtype(_0: number, _1: number, _2: number): number
  _anira_contract_hard_set_latency(_0: number, _1: number, _2: number): number
  _anira_contract_hard_set_variant_state(_0: number, _1: number): number
  _anira_contract_hard_set_execution(_0: number, _1: number): number
  _anira_contract_async_set_deadline(_0: number, _1: number): number
  _anira_contract_async_set_policy(_0: number, _1: number, _2: number, _3: number): number
  _anira_contract_async_set_window_max(_0: number, _1: bigint): number
  _anira_contract_async_set_host_block_max(_0: number, _1: bigint): number
  _anira_contract_set_edge_cost(_0: number, _1: number): number
  _anira_contract_set_scheduling(_0: number, _1: number, _2: number): number
  _anira_contract_set_host_domain(_0: number, _1: number, _2: number): number
  _anira_contract_set_ext(_0: number, _1: number, _2: number): number
  _anira_contract_set_ext_json(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_contract_get_kind(_0: number): number
  _anira_contract_destroy(_0: number): void
  _anira_context_config_create(_0: number, _1: number): number
  _anira_context_config_set_realtime_threads(_0: number, _1: number): number
  _anira_context_config_set_realtime_idle_wait(_0: number, _1: number): number
  _anira_context_config_set_normal_threads(_0: number, _1: number): number
  _anira_context_config_set_normal_idle_wait(_0: number, _1: number): number
  _anira_context_config_set_realtime_thread_policy(_0: number, _1: number): number
  _anira_context_config_set_normal_thread_policy(_0: number, _1: number): number
  _anira_context_config_set_log_level(_0: number, _1: number): number
  _anira_context_config_set_log_drain(_0: number, _1: number, _2: number): number
  _anira_context_config_set_log_queue_capacity(_0: number, _1: number): number
  _anira_context_config_set_log_flags(_0: number, _1: number): number
  _anira_context_config_set_log_sink(_0: number, _1: number, _2: number): number
  _anira_context_config_set_log(_0: number, _1: number): number
  _anira_context_config_set_cuda(_0: number, _1: number): number
  _anira_context_config_set_gl(_0: number, _1: number): number
  _anira_context_config_set_vulkan(_0: number, _1: number): number
  _anira_context_config_set_metal(_0: number, _1: number): number
  _anira_context_config_set_d3d12(_0: number, _1: number): number
  _anira_context_config_set_webgpu(_0: number, _1: number): number
  _anira_context_config_set_ext(_0: number, _1: number, _2: number): number
  _anira_context_config_set_ext_json(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_context_config_destroy(_0: number): void
  _anira_model_config_create(_0: number, _1: number): number
  _anira_model_config_add_model_path(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number): number
  _anira_model_config_add_model_bytes(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number, _7: number, _8: number, _9: number): number
  _anira_model_config_set_model_bytes(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number, _7: number): number
  _anira_model_config_model_count(_0: number): number
  _anira_model_config_model_engine(_0: number, _1: number, _2: number, _3: number): number
  _anira_model_config_set_model_provider(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_model_config_model_provider(_0: number, _1: number, _2: number, _3: number): number
  _anira_model_config_model_path(_0: number, _1: number): number
  _anira_model_config_model_bytes(_0: number, _1: number, _2: number, _3: number): number
  _anira_model_config_set_tensor_name(_0: number, _1: number, _2: number, _3: number): number
  _anira_model_config_set_tensor_layout(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_model_config_set_model_ext(_0: number, _1: number, _2: number, _3: number): number
  _anira_model_config_set_model_ext_json(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number): number
  _anira_model_config_add_input(_0: number, _1: number): number
  _anira_model_config_add_output(_0: number, _1: number): number
  _anira_model_config_set_default_engine(_0: number, _1: number, _2: number, _3: number): number
  _anira_model_config_set_default_provider(_0: number, _1: number, _2: number): number
  _anira_model_config_set_state(_0: number, _1: number): number
  _anira_model_config_set_max_instances(_0: number, _1: number): number
  _anira_model_config_set_anchor(_0: number, _1: number): number
  _anira_model_config_set_ext(_0: number, _1: number, _2: number): number
  _anira_model_config_set_ext_json(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_model_config_destroy(_0: number): void
  _anira_job_options_create(_0: number, _1: number): number
  _anira_job_options_set_head_trim(_0: number, _1: number, _2: number): number
  _anira_job_options_set_tail_flush(_0: number, _1: number): number
  _anira_job_options_set_pad(_0: number, _1: number): number
  _anira_job_options_set_stream(_0: number, _1: number): number
  _anira_job_options_set_ext(_0: number, _1: number): number
  _anira_job_options_set_ext_json(_0: number, _1: number, _2: number, _3: number): number
  _anira_job_options_destroy(_0: number): void
  _anira_model_config_from_json(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_model_config_from_json_file(_0: number, _1: number, _2: number): number
  _anira_model_config_to_json(_0: number, _1: number, _2: number, _3: number): number
  _anira_model_config_take_legacy_contract(_0: number, _1: number): number
  _anira_context_config_from_json(_0: number, _1: number, _2: number, _3: number): number
  _anira_context_config_to_json(_0: number, _1: number, _2: number, _3: number): number
  _anira_contract_from_json(_0: number, _1: number, _2: number, _3: number): number
  _anira_tensor_spec_name(_0: number): number
  _anira_tensor_spec_dtype(_0: number): number
  _anira_tensor_spec_role(_0: number): number
  _anira_tensor_spec_ndim(_0: number): number
  _anira_tensor_spec_axis(_0: number, _1: number, _2: number, _3: number): number
  _anira_tensor_spec_window(_0: number, _1: number, _2: number, _3: number): number
  _anira_tensor_spec_window_quantum(_0: number): bigint
  _anira_tensor_spec_time_ratio(_0: number, _1: number, _2: number): number
  _anira_tensor_spec_latency(_0: number): bigint
  _anira_tensor_spec_state_source(_0: number): number
  _anira_model_config_num_inputs(_0: number): number
  _anira_model_config_num_outputs(_0: number): number
  _anira_model_config_input(_0: number, _1: number): number
  _anira_model_config_output(_0: number, _1: number): number
  _anira_model_config_default_engine(_0: number, _1: number, _2: number): number
  _anira_model_config_default_provider(_0: number, _1: number, _2: number): number
  _anira_model_config_state(_0: number): number
  _anira_model_config_max_instances(_0: number): number
  _anira_model_config_anchor(_0: number): number
  _anira_model_config_tensor_name(_0: number, _1: number, _2: number): number
  _anira_model_config_tensor_layout(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_model_config_model_ext(_0: number, _1: number, _2: number): number
  _anira_contract_hard_host_blocks(_0: number, _1: number, _2: number, _3: number): number
  _anira_contract_hard_host_block_quantum(_0: number, _1: number): number
  _anira_contract_hard_budget(_0: number, _1: number, _2: number): number
  _anira_contract_hard_warmup(_0: number, _1: number, _2: number): number
  _anira_contract_hard_on_miss(_0: number, _1: number): number
  _anira_contract_hard_miss_fn(_0: number, _1: number, _2: number): number
  _anira_contract_hard_driver_ratio(_0: number, _1: number): number
  _anira_contract_hard_driver_wait(_0: number, _1: number): number
  _anira_contract_hard_num_ring_dtypes(_0: number): number
  _anira_contract_hard_ring_dtype(_0: number, _1: number, _2: number, _3: number): number
  _anira_contract_hard_num_latencies(_0: number): number
  _anira_contract_hard_latency(_0: number, _1: number, _2: number, _3: number): number
  _anira_contract_hard_variant_state(_0: number, _1: number): number
  _anira_contract_hard_execution(_0: number, _1: number): number
  _anira_contract_async_deadline(_0: number, _1: number): number
  _anira_contract_async_policy(_0: number, _1: number, _2: number, _3: number): number
  _anira_contract_async_window_max(_0: number, _1: number): number
  _anira_contract_async_host_block_max(_0: number, _1: number): number
  _anira_contract_edge_cost(_0: number): number
  _anira_contract_scheduling(_0: number, _1: number, _2: number): number
  _anira_context_config_realtime_threads(_0: number): number
  _anira_context_config_realtime_idle_wait(_0: number): number
  _anira_context_config_normal_threads(_0: number): number
  _anira_context_config_normal_idle_wait(_0: number): number
  _anira_context_config_realtime_thread_policy(_0: number, _1: number): number
  _anira_context_config_normal_thread_policy(_0: number, _1: number): number
  _anira_context_config_log(_0: number, _1: number): number
  _anira_context_create(_0: number, _1: number, _2: number): number
  _anira_context_destroy(_0: number): void
  _anira_context_probe(_0: number, _1: number): number
  _anira_context_capabilities(_0: number): number
  _anira_capabilities_backends(_0: number, _1: number, _2: number, _3: number): number
  _anira_capabilities_domains(_0: number, _1: number, _2: number): number
  _anira_capabilities_ext_kinds(_0: number, _1: number, _2: number): number
  _anira_capabilities_edges(_0: number, _1: number, _2: number, _3: number): number
  _anira_capabilities_edge(_0: number, _1: number): number
  _anira_enabled_engines(_0: number, _1: number, _2: number): number
  _anira_context_byte_image_bytes(_0: number, _1: bigint, _2: number): bigint
  _anira_now_ms(): number
  _anira_now_ns(): bigint
  _anira_shutdown(): number
  _anira_release_core_if_idle(): number
  _anira_has_core(): number
  _anira_inference_thread_create(_0: number, _1: number, _2: number, _3: number): number
  _anira_inference_thread_run_loop(_0: number): void
  _anira_inference_thread_execute(_0: number): number
  _anira_inference_thread_start(_0: number, _1: number): number
  _anira_inference_thread_stop(_0: number): void
  _anira_inference_thread_has_exited(_0: number): number
  _anira_inference_thread_should_exit(_0: number): number
  _anira_inference_thread_is_running(_0: number): number
  _anira_inference_thread_destroy(_0: number): void
  _anira_num_realtime_threads(): number
  _anira_num_normal_threads(): number
  _anira_ring_dtype(_0: number): number
  _anira_ring_num_channels(_0: number): number
  _anira_ring_available(_0: number, _1: number): number
  _anira_ring_available_past(_0: number, _1: number): number
  _anira_ring_pop_block(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_ring_peek_past_block(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_ring_push_block(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_ring_push_fill(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_ring_discard(_0: number, _1: number, _2: number): number
  _anira_ring_pop_windows(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number, _7: number): number
  _anira_processor_input_role(_0: number, _1: number, _2: number): number
  _anira_processor_output_role(_0: number, _1: number, _2: number): number
  _anira_processor_input_ring(_0: number, _1: number, _2: number): number
  _anira_processor_output_ring(_0: number, _1: number, _2: number): number
  _anira_processor_input_tensor(_0: number, _1: number, _2: number): number
  _anira_processor_output_tensor(_0: number, _1: number, _2: number): number
  _anira_processor_input_view(_0: number, _1: number, _2: number, _3: number): number
  _anira_processor_output_view(_0: number, _1: number, _2: number, _3: number): number
  _anira_processor_continuity(_0: number, _1: number, _2: number): number
  _anira_processor_engine(_0: number, _1: number, _2: number): number
  _anira_processor_provider(_0: number, _1: number, _2: number): number
  _anira_processor_default_pre_process(_0: number): number
  _anira_processor_default_post_process(_0: number): number
  _anira_pipeline_create(_0: number, _1: number): number
  _anira_pipeline_add_inference(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number): number
  _anira_pipeline_add_processor(_0: number, _1: number, _2: number): number
  _anira_custom_engine_create(_0: number, _1: number, _2: number, _3: number): number
  _anira_custom_engine_destroy(_0: number): void
  _anira_custom_engine_detach(_0: number): void
  _anira_pipeline_add_engine(_0: number, _1: number, _2: number): number
  _anira_pipeline_capabilities_backends(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_pipeline_capabilities_edge(_0: number, _1: number, _2: number): number
  _anira_pipeline_destroy(_0: number): void
  _anira_handler_create(_0: number, _1: number, _2: number, _3: number): number
  _anira_handler_destroy(_0: number): void
  _anira_handler_prepare(_0: number, _1: number, _2: number): number
  _anira_handler_plan_report(_0: number): number
  _anira_handler_num_entries(_0: number): number
  _anira_plan_report_num_plans(_0: number): number
  _anira_plan_report_plans(_0: number, _1: number, _2: number, _3: number): number
  _anira_plan_report_slots(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number): number
  _anira_plan_report_exts(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_plan_report_find(_0: number, _1: number, _2: number): number
  _anira_handler_set_plan(_0: number, _1: number): number
  _anira_handler_get_plan(_0: number): number
  _anira_handler_get_driver_ratio(_0: number): number
  _anira_handler_get_execution(_0: number): number
  _anira_handler_get_scheduling(_0: number, _1: number, _2: number): number
  _anira_handler_set_variant(_0: number, _1: number): number
  _anira_handler_set_backend(_0: number, _1: number): number
  _anira_handler_add_variant(_0: number, _1: number, _2: number, _3: number): number
  _anira_handler_remove_variant(_0: number, _1: number, _2: number): number
  _anira_handler_process(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number): number
  _anira_handler_process_multi(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number): number
  _anira_handler_push_data(_0: number, _1: number, _2: number): number
  _anira_handler_push_data_multi(_0: number, _1: number, _2: number): number
  _anira_handler_pop_data(_0: number, _1: number, _2: number, _3: number): number
  _anira_handler_pop_data_multi(_0: number, _1: number, _2: number, _3: number): number
  _anira_handler_set_static_input(_0: number, _1: number, _2: number): number
  _anira_handler_get_static_output(_0: number, _1: number, _2: number): number
  _anira_handler_get_latency(_0: number, _1: number): number
  _anira_handler_get_latencies(_0: number, _1: number, _2: number): number
  _anira_handler_get_available_samples(_0: number, _1: number, _2: number, _3: number): number
  _anira_handler_reset(_0: number): void
  _anira_handler_rt_error(_0: number): number
  _anira_handler_process_wait(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number): number
  _anira_handler_process_multi_wait(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number): number
  _anira_handler_pop_data_wait(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_handler_pop_data_multi_wait(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_job_options_set_on_end(_0: number, _1: number, _2: number): number
  _anira_handler_submit(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number, _7: number, _8: number): number
  _anira_handler_ticket_status(_0: number, _1: number): number
  _anira_handler_ticket_wait(_0: number, _1: number, _2: number): number
  _anira_handler_ticket_info(_0: number, _1: number, _2: number): number
  _anira_handler_ticket_error(_0: number, _1: number, _2: number): number
  _anira_handler_ticket_user_data(_0: number, _1: number, _2: number): number
  _anira_handler_ticket_input_released(_0: number, _1: number, _2: number, _3: number): number
  _anira_handler_ticket_output_ready(_0: number, _1: number, _2: number, _3: number): number
  _anira_handler_ticket_output_extent(_0: number, _1: number, _2: number, _3: number): number
  _anira_handler_ticket_cancel(_0: number, _1: number): number
  _anira_handler_ticket_close(_0: number, _1: number): number
  _anira_handler_ended(_0: number, _1: number, _2: number): number
  _anira_handler_wait_ended(_0: number, _1: number): number
  _anira_handler_job_counts(_0: number, _1: number): number
  _anira_handler_allocate_input(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number): number
  _anira_handler_allocate_output(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number): number
  _anira_handler_free_tensor(_0: number, _1: number): number
  _anira_tensor_init_metal(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number): void
  _anira_tensor_init_iosurface(_0: number, _1: number, _2: bigint, _3: number, _4: number, _5: number, _6: number): void
  _anira_tensor_init_ahardwarebuffer(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number): void
  _anira_tensor_init_d3d12(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number): void
  _anira_em_processor_desc_init(_0: number, _1: number, _2: number, _3: number): number
  _anira_em_pipeline_add_js_processor(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_em_engine_desc_init(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number): number
  _anira_em_pipeline_add_js_engine(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number, _7: number): number
  _anira_em_set_log_hook(_0: number): void
  _anira_em_context_config_set_worker_module(_0: number, _1: number, _2: number): number
  _anira_em_inference_threads_in_loop(): number
  _anira_em_group_threads_in_loop(): number
  _anira_em_realtime_work_threads_in_loop(): number
  _anira_em_inference_thread_boot_failure(): number
  _anira_em_handler_end_word(_0: number): number
  _anira_em_audio_node_create(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number, _7: number, _8: number, _9: number, _10: number, _11: number, _12: number, _13: number, _14: number): number
  _anira_em_audio_node_set_static_input(_0: number, _1: number, _2: number, _3: number, _4: number): number
  _anira_em_audio_node_prepare(_0: number, _1: number, _2: number): number
  _anira_em_audio_node_hold(_0: number, _1: number, _2: number): number
  _anira_em_audio_node_destroy(_0: number): void
  _malloc(bytes: number): number
  _free(ptr: number): void
  stackSave(): number
  stackRestore(ptr: number): void
  stackAlloc(bytes: number): number
  stringToUTF8OnStack(text: string): number
  lengthBytesUTF8(text: string): number
  UTF8ToString(ptr: number, maxBytes?: number): string
  HEAPU8: Uint8Array
  HEAP32: Int32Array
  HEAPU32: Uint32Array
  HEAPF32: Float32Array
  HEAPF64: Float64Array
  HEAP64: BigInt64Array
  HEAPU64: BigUint64Array
  emscriptenRegisterAudioObject(object: unknown): number
  emscriptenGetAudioObject(handle: number): unknown
  /** The instance's shared memory: passed on the main thread, set by anira's boot elsewhere. */
  wasmMemory?: WebAssembly.Memory
}

/**
 * `m`, its heap views over the memory as it is now. The memory is shared and grows (any
 * thread's malloc may grow it): a growth gives `memory.buffer` a new, longer SharedArrayBuffer,
 * and views made before it cover only the old length. Every heap access of the package goes
 * through this helper, which rebuilds the views once after a growth (seven typed arrays: a
 * small allocation, made in JavaScript, never by the C audio path).
 */
export const heap = (m: AbiModule): AbiModule => {
  const memory = m.wasmMemory
  if (memory !== undefined && m.HEAPU8.buffer !== memory.buffer) {
    const b = memory.buffer
    m.HEAPU8 = new Uint8Array(b)
    m.HEAP32 = new Int32Array(b)
    m.HEAPU32 = new Uint32Array(b)
    m.HEAPF32 = new Float32Array(b)
    m.HEAPF64 = new Float64Array(b)
    m.HEAP64 = new BigInt64Array(b)
    m.HEAPU64 = new BigUint64Array(b)
  }
  return m
}

// An 8-byte out slot on the stack, zeroed.
const stackSlot = (m: AbiModule): number => {
  const ptr = m.stackAlloc(8)
  heap(m).HEAPU32[ptr >>> 2] = 0
  heap(m).HEAPU32[(ptr >>> 2) + 1] = 0
  return ptr
}

// An anira_error on the stack as ANIRA_ERROR_INIT leaves it: status 0, an empty message.
const stackError = (m: AbiModule): number => {
  const ptr = m.stackAlloc(520)
  heap(m).HEAPU32.fill(0, ptr >>> 2, (ptr >>> 2) + 3)
  return ptr
}

const readCString = (m: AbiModule, ptr: number): string | null =>
  ptr === 0 ? null : m.UTF8ToString(ptr >>> 0)

// A failed status throws: the entry's message when it wrote one, the status text otherwise.
const checkStatus = (m: AbiModule, status: number, entry: string, err = 0): number => {
  if (status >= 0) return status
  const message = err === 0 ? '' : m.UTF8ToString(err + 8, 512)
  const text = m.UTF8ToString(m._anira_status_string(status) >>> 0)
  throw new AniraError(status, `${entry}: ${message || text}`)
}

/**
 * The C ABI over one module instance: `new AniraBindings(module)` where `module` is the
 * instance's Module (the main thread's, a Wasm Worker's or the audio worklet's).
 */
export class AniraBindings {
  readonly module: AbiModule

  constructor(module: AbiModule) {
    this.module = module
  }

  /**
   * Static text for a status code, for diagnostics; never NULL. An unknown value yields
   * "unknown status".
   *
   * @param status Any status, known or not.
   * @returns A NUL-terminated string in static storage.
   * Thread: [thread-safe]
   */
  anira_status_string(status: number): string | null {
    const m = this.module
    return readCString(m, m._anira_status_string(status))
  }

  /**
   * The ANIRA_ABI_VERSION the library was built with.
   *
   * @returns The packed pair; unpack with ANIRA_ABI_VERSION_MAJOR /
   *   ANIRA_ABI_VERSION_MINOR.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_abi_version(): number {
    const m = this.module
    return m._anira_abi_version() >>> 0
  }

  /**
   * Negotiates the header the caller compiled against with the library it loaded:
   * ANIRA_OK iff the majors are equal and the library's minor is at least the header's;
   * while the major is 0 (before v3.0.0) the pair must match exactly.
   *
   * @param header_abi_version The caller's ANIRA_ABI_VERSION.
   * @returns ANIRA_OK, or ANIRA_ERROR_ABI_VERSION. A failed status throws an AniraError.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_check_abi(header_abi_version: number): number {
    const m = this.module
    return checkStatus(m, m._anira_check_abi(header_abi_version), 'anira_check_abi')
  }

  /**
   * The library's release version, packed as ANIRA_MAKE_VERSION(major, minor, patch).
   *
   * @returns The packed semver triple of the library.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_version(): number {
    const m = this.module
    return m._anira_version() >>> 0
  }

  /**
   * The library's full version string (git describe without the leading v), e.g.
   * "3.0.0-alpha.1-12-gabc123"; what ANIRA_VERSION_STRING was for the build that produced
   * the library.
   *
   * @returns A NUL-terminated string in static storage.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_version_string(): string | null {
    const m = this.module
    return readCString(m, m._anira_version_string())
  }

  /**
   * Delivers the queued real-time records of this copy's core to the sinks; the host's
   * pump under ANIRA_LOG_DRAIN_MANUAL (and on Wasm, where no drain thread exists; there
   * the records reach the C sinks and the JavaScript hook of anira_em_set_log_hook alike,
   * on the instance that drains). Returns 0 while no core exists. Real-time records are
   * also delivered on the thread of a failing main-thread entry: before a negative status
   * is returned the firewall drains the queue there, so the records that preceded the
   * failure are in front of the host before it acts.
   *
   * @returns The number of records delivered.
   * Thread: [thread-safe, !audio-thread]
   */
  anira_drain_log(): number {
    const m = this.module
    return m._anira_drain_log() >>> 0
  }

  /**
   * Real-time logging for callers on an ANIRA_NONBLOCKING path: writes "<message> [arg0
   * arg1]" into the real-time queue without formatting or allocating; a full queue drops
   * and counts. A no-op while no core exists.
   *
   * @param level Severity.
   * @param group "anira.<component>" or the host's own group; static storage.
   * @param static_message A static string, never a format string.
   * @param arg0 First argument, appended as "[arg0 arg1]".
   * @param arg1 Second argument.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_log_rt(
    level: number,
    group: string,
    static_message: string,
    arg0: number,
    arg1: number
  ): void {
    const m = this.module
    const sp = m.stackSave()
    try {
      const group_ = group === null ? 0 : m.stringToUTF8OnStack(group)
      const static_message_ = static_message === null ? 0 : m.stringToUTF8OnStack(static_message)
      m._anira_log_rt(level, group_, static_message_, arg0, arg1)
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Control-path logging through anira's private logger; formats and allocates like any
   * other control-path call and reaches every sink synchronously.
   *
   * @param level Severity.
   * @param group "anira.<component>" or the host's own group.
   * @param message The message; copied.
   * Thread: [thread-safe, !audio-thread]
   */
  anira_log(level: number, group: string, message: string): void {
    const m = this.module
    const sp = m.stackSave()
    try {
      const group_ = group === null ? 0 : m.stringToUTF8OnStack(group)
      const message_ = message === null ? 0 : m.stringToUTF8OnStack(message)
      m._anira_log(level, group_, message_)
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Fills a tensor over host memory. Like every anira_tensor_init_* factory it zeroes the
   * record, then fills it: domain ANIRA_DOMAIN_HOST, dtype, ndim, the first ndim extents,
   * handle.host.ptr. Everything else stays zero: strides (packed row-major), byte_offset,
   * flags, manager_ctx and release (NULL = borrowed), acquire (ANIRA_SYNC_NONE). The
   * factories return nothing: a dtype of 0, ndim above ANIRA_MAX_RANK, a NULL shape with
   * ndim above 0, or a negative extent leave the record all-zero, which reads as dtype 0
   * (never a filled record), makes the data accessors return NULL and
   * anira_tensor_num_elements return 0. Every argument is read before the record is
   * zeroed, so shape (and a token handed by pointer) may point into the record being
   * filled: anira_tensor_init_host(&t, p, t.dtype, t.ndim, t.shape) re-points a tensor.
   * The previous content is overwritten, never released: end an owning acquire token with
   * anira_sync_token_reset and call a non-NULL release before re-initialising a record. A
   * field fill: legal from a render thread and from inside a processor callback.
   *
   * @param tensor The caller's record; NULL is a no-op.
   * @param data The first byte of pageable host memory; borrowed.
   * @param dtype The element type.
   * @param ndim The rank, at most ANIRA_MAX_RANK.
   * @param shape ndim extents, each 0 or more; may be NULL when ndim is 0.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_init_host(
    tensor: number,
    data: number,
    dtype: number,
    ndim: number,
    shape: number
  ): void {
    const m = this.module
    m._anira_tensor_init_host(tensor, data, dtype, ndim, shape)
  }

  /**
   * anira_tensor_init_host for page-locked memory: domain ANIRA_DOMAIN_HOST_PINNED, the
   * same host arm, the same refusals.
   *
   * @param tensor The caller's record; NULL is a no-op.
   * @param data The first byte of page-locked host memory; borrowed.
   * @param dtype The element type.
   * @param ndim The rank, at most ANIRA_MAX_RANK.
   * @param shape ndim extents, each 0 or more; may be NULL when ndim is 0.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_init_pinned(
    tensor: number,
    data: number,
    dtype: number,
    ndim: number,
    shape: number
  ): void {
    const m = this.module
    m._anira_tensor_init_pinned(tensor, data, dtype, ndim, shape)
  }

  /**
   * Fills a tensor over planar host memory, one pointer per plane of axis 0 (the channel
   * pointers of an audio host): domain ANIRA_DOMAIN_HOST, flags ANIRA_TENSOR_PLANAR,
   * handle.planes. The pointer array travels as const void* so that a float** and a const
   * float* const* both convert without a cast, in C and in C++; it is read as an array of
   * void*, which every supported target represents like any other object pointer. There
   * is no flags parameter: a caller that built the tensor over read-only planes ORs
   * ANIRA_TENSOR_READ_ONLY into flags afterwards, and one over page-locked planes assigns
   * domain ANIRA_DOMAIN_HOST_PINNED. Zero-then-fill and the refusals of
   * anira_tensor_init_host, and two more: a rank of 0 (there is no plane axis) and a
   * count other than shape[0] leave the record all-zero. anira_tensor_data and
   * anira_tensor_data_f32 return NULL for a planar tensor; anira_tensor_plane reads it.
   *
   * @param tensor The caller's record; NULL is a no-op.
   * @param planes An array of count object pointers of one pointee type (a float**, a
   *   const int16_t* const*), read as void* objects; borrowed like the memory it names.
   *   NULL is accepted: an empty tensor.
   * @param count The number of planes; must equal shape[0].
   * @param dtype The element type.
   * @param ndim The rank, 1 to ANIRA_MAX_RANK: axis 0 is the plane axis.
   * @param shape ndim extents, each 0 or more.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_init_host_planar(
    tensor: number,
    planes: number,
    count: number,
    dtype: number,
    ndim: number,
    shape: number
  ): void {
    const m = this.module
    m._anira_tensor_init_host_planar(tensor, planes, count, dtype, ndim, shape)
  }

  /**
   * Fills a tensor over CUDA device memory: domain ANIRA_DOMAIN_CUDA, handle.cuda. A
   * non-NULL cuda_event becomes acquire (ANIRA_SYNC_CUDA_EVENT, non-owning); NULL leaves
   * ANIRA_SYNC_NONE. Zero-then-fill and the refusals of anira_tensor_init_host. In this
   * pre-release a field fill only: no adapter consumes the arm.
   *
   * @param tensor The caller's record; NULL is a no-op.
   * @param ptr The CUDA device pointer.
   * @param device CUDA device ordinal.
   * @param cuda_event cudaEvent_t the data is valid after, or NULL: already visible.
   * @param dtype The element type.
   * @param ndim The rank, at most ANIRA_MAX_RANK.
   * @param shape ndim extents, each 0 or more; may be NULL when ndim is 0.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_init_cuda(
    tensor: number,
    ptr: number,
    device: number,
    cuda_event: number,
    dtype: number,
    ndim: number,
    shape: number
  ): void {
    const m = this.module
    m._anira_tensor_init_cuda(tensor, ptr, device, cuda_event, dtype, ndim, shape)
  }

  /**
   * Fills a tensor over an OpenGL buffer object: domain ANIRA_DOMAIN_GL_BUFFER,
   * handle.gl. A non-NULL gl_sync becomes acquire (ANIRA_SYNC_GL_SYNC, non-owning); NULL
   * leaves ANIRA_SYNC_NONE. Consuming it requires the GL thread policy of the context
   * config (anira_gl_desc.threads). Zero-then-fill and the refusals of
   * anira_tensor_init_host. In this pre-release a field fill only: no adapter consumes
   * the arm.
   *
   * @param tensor The caller's record; NULL is a no-op.
   * @param id GLuint buffer name.
   * @param target GLenum binding target.
   * @param gl_sync GLsync the data is valid after, or NULL: already visible.
   * @param dtype The element type.
   * @param ndim The rank, at most ANIRA_MAX_RANK.
   * @param shape ndim extents, each 0 or more; may be NULL when ndim is 0.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_init_gl_buffer(
    tensor: number,
    id: number,
    target: number,
    gl_sync: number,
    dtype: number,
    ndim: number,
    shape: number
  ): void {
    const m = this.module
    m._anira_tensor_init_gl_buffer(tensor, id, target, gl_sync, dtype, ndim, shape)
  }

  /**
   * Fills a tensor over a native Vulkan buffer of the same process: domain
   * ANIRA_DOMAIN_VULKAN_BUFFER, handle.vk. A non-zero timeline_semaphore becomes acquire
   * (ANIRA_SYNC_VK_TIMELINE with value, non-owning); 0 leaves ANIRA_SYNC_NONE. The
   * handles travel at their wire width, which makes this one of the allowlisted 64-bit
   * ANIRA_NONBLOCKING declarations: nothing that produces a VkBuffer runs in JS.
   * Zero-then-fill and the refusals of anira_tensor_init_host. In this pre-release a
   * field fill only: no adapter consumes the arm.
   *
   * @param tensor The caller's record; NULL is a no-op.
   * @param buffer VkBuffer.
   * @param memory VkDeviceMemory.
   * @param offset Byte offset of the buffer in the memory.
   * @param timeline_semaphore VkSemaphore (timeline) the data is valid after, or 0
   *   (VK_NULL_HANDLE): already visible.
   * @param value The timeline value that signals; ignored without a semaphore.
   * @param dtype The element type.
   * @param ndim The rank, at most ANIRA_MAX_RANK.
   * @param shape ndim extents, each 0 or more; may be NULL when ndim is 0.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_init_vulkan(
    tensor: number,
    buffer: bigint,
    memory: bigint,
    offset: bigint,
    timeline_semaphore: bigint,
    value: bigint,
    dtype: number,
    ndim: number,
    shape: number
  ): void {
    const m = this.module
    m._anira_tensor_init_vulkan(
      tensor,
      buffer,
      memory,
      offset,
      timeline_semaphore,
      value,
      dtype,
      ndim,
      shape
    )
  }

  /**
   * Fills a tensor over exported opaque memory: domain ANIRA_DOMAIN_OPAQUE_FD,
   * handle.opaque. It takes no fence: acquire stays ANIRA_SYNC_NONE, and a producer with
   * one fills acquire after the call. Allowlisted 64-bit ANIRA_NONBLOCKING declaration (a
   * byte size at its wire width). Zero-then-fill and the refusals of
   * anira_tensor_init_host. In this pre-release a field fill only: no adapter consumes
   * the arm.
   *
   * @param tensor The caller's record; NULL is a no-op.
   * @param fd The exported opaque fd; on Windows the NT handle. Not owned by the tensor.
   * @param size Size of the exported allocation in bytes.
   * @param dtype The element type.
   * @param ndim The rank, at most ANIRA_MAX_RANK.
   * @param shape ndim extents, each 0 or more; may be NULL when ndim is 0.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_init_opaque_fd(
    tensor: number,
    fd: number,
    size: bigint,
    dtype: number,
    ndim: number,
    shape: number
  ): void {
    const m = this.module
    m._anira_tensor_init_opaque_fd(tensor, fd, size, dtype, ndim, shape)
  }

  /**
   * Fills a tensor over a WebGPU buffer: domain ANIRA_DOMAIN_WGPU_BUFFER, handle.wgpu.
   * The token is copied into acquire and that copy is the hand-off: an owned fd moves
   * with it and the caller does not reset its source. anira never fabricates a fence:
   * NULL is ANIRA_SYNC_NONE. When the call is refused the record is all-zero, the token
   * was not copied and stays the caller's. Allowlisted 64-bit ANIRA_NONBLOCKING
   * declaration. Zero-then-fill and the refusals of anira_tensor_init_host. In this
   * pre-release a field fill only: no adapter consumes the arm.
   *
   * @param tensor The caller's record; NULL is a no-op.
   * @param wgpu_buffer WGPUBuffer of the core's Dawn device.
   * @param offset Byte offset into the buffer.
   * @param fence Copied into acquire, or NULL: already visible (ANIRA_SYNC_NONE). Pass
   *   kind ANIRA_SYNC_QUEUE_ORDERED for work still on the producing queue.
   * @param dtype The element type.
   * @param ndim The rank, at most ANIRA_MAX_RANK.
   * @param shape ndim extents, each 0 or more; may be NULL when ndim is 0.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_init_wgpu_buffer(
    tensor: number,
    wgpu_buffer: number,
    offset: bigint,
    fence: number,
    dtype: number,
    ndim: number,
    shape: number
  ): void {
    const m = this.module
    m._anira_tensor_init_wgpu_buffer(
      tensor,
      wgpu_buffer,
      offset,
      fence,
      dtype,
      ndim,
      shape
    )
  }

  /**
   * Fills a tensor over exported buffer memory (Vulkan external memory, a GBM linear bo,
   * a dma-heap): domain ANIRA_DOMAIN_DMABUF, handle.dmabuf, typed by the descriptor like
   * every other arm. A sync_fd of 0 or more becomes acquire (ANIRA_SYNC_SYNC_FILE_FD):
   * the token owns it, so the producer must not close it and the holder of the record
   * ends it with anira_sync_token_reset; a negative sync_fd leaves ANIRA_SYNC_NONE. When
   * the call is refused the record is all-zero and sync_fd stays the caller's.
   * Allowlisted 64-bit ANIRA_NONBLOCKING declaration. Zero-then-fill and the refusals of
   * anira_tensor_init_host. In this pre-release a field fill only: no adapter consumes
   * the arm.
   *
   * @param tensor The caller's record; NULL is a no-op.
   * @param fd The dma-buf fd of exported buffer memory. Not owned by the tensor.
   * @param size Size of the exported memory in bytes.
   * @param offset Byte offset into the exported memory.
   * @param sync_fd A sync_file fd the data is valid after, owned by the tensor's acquire
   *   token from here on; negative: already visible.
   * @param dtype The element type.
   * @param ndim The rank, at most ANIRA_MAX_RANK.
   * @param shape ndim extents, each 0 or more; may be NULL when ndim is 0.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_init_dmabuf(
    tensor: number,
    fd: number,
    size: bigint,
    offset: bigint,
    sync_fd: number,
    dtype: number,
    ndim: number,
    shape: number
  ): void {
    const m = this.module
    m._anira_tensor_init_dmabuf(tensor, fd, size, offset, sync_fd, dtype, ndim, shape)
  }

  /**
   * Fills a tensor from a DLPack 1.x managed tensor. kDLCPU maps to ANIRA_DOMAIN_HOST and
   * kDLCUDAHost to ANIRA_DOMAIN_HOST_PINNED; the DLDataType is the anira_dtype (codes 0
   * to 6, any bits and lanes); shape is copied, strides are copied or, when NULL (a
   * producer older than DLPack 1.2), left all-zero = packed row-major; strides that are
   * present and all zero over more than one element (a fully broadcast view) are refused,
   * because all-zero is this record's spelling of packed; data and byte_offset are
   * copied; DLPACK_FLAG_BITMASK_READ_ONLY sets ANIRA_TENSOR_READ_ONLY; acquire is
   * ANIRA_SYNC_NONE; the result is never planar. Ownership: on success the managed tensor
   * belongs to the record: manager_ctx holds it and release is a trampoline that disarms
   * the record (release and manager_ctx NULL) and then calls the producer's deleter
   * exactly once; a NULL deleter gives a borrowed tensor (release NULL). The trampoline
   * guards one descriptor, not its bitwise copies: call release on one copy only, and
   * expect it to be as blocking as the producer's deleter. On failure nothing is
   * consumed: anira never calls the deleter of a tensor it refused, the caller keeps
   * ownership, and *tensor is untouched.
   *
   * @param tensor The caller's record; written on success only.
   * @param dl_managed_tensor_versioned A DLManagedTensorVersioned* of DLPack major 1,
   *   passed as void* so that this header never includes dlpack.h.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL tensor or managed tensor,
   *   a rank below 0 or above ANIRA_MAX_RANK, a NULL shape with a rank above 0, a negative
   *   extent, or a dtype of 0 bits or 0 lanes; ANIRA_ERROR_NOT_SUPPORTED for a DLPack major
   *   other than 1 (nothing past the version is read), a device other than kDLCPU and
   *   kDLCUDAHost, a dtype code above 6, or all-zero strides over more than one element. A
   *   failed status throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_tensor_init_dlpack(tensor: number, dl_managed_tensor_versioned: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_tensor_init_dlpack(tensor, dl_managed_tensor_versioned, err),
        'anira_tensor_init_dlpack',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The first element of a host float tensor: handle.host.ptr plus byte_offset. NULL for
   * every domain but ANIRA_DOMAIN_HOST and ANIRA_DOMAIN_HOST_PINNED, for every dtype but
   * ANIRA_DTYPE_F32, for a planar tensor (ANIRA_TENSOR_PLANAR: anira_tensor_plane reads
   * it) and for a NULL base pointer: a processor that receives a device tensor or a uint8
   * tensor learns so from the NULL, not from a crash. It never converts and never looks
   * at strides: they are returned as declared, the caller reads by them (all-zero =
   * packed row-major).
   *
   * @param tensor The tensor; NULL returns NULL.
   * @returns The element pointer, or NULL.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_data_f32(tensor: number): number {
    const m = this.module
    return m._anira_tensor_data_f32(tensor) >>> 0
  }

  /**
   * The typed read path of a host tensor: anira_tensor_data_f32 for any element type.
   * NULL unless dtype equals the tensor's own dtype (and is not 0); never converts.
   *
   * @param tensor The tensor; NULL returns NULL.
   * @param dtype The element type the caller is about to read.
   * @returns The element pointer, or NULL.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_data(tensor: number, dtype: number): number {
    const m = this.module
    return m._anira_tensor_data(tensor, dtype) >>> 0
  }

  /**
   * The first element of one plane of a planar host tensor: handle.planes.ptrs[plane]
   * plus byte_offset. NULL for a tensor without ANIRA_TENSOR_PLANAR, for every domain but
   * ANIRA_DOMAIN_HOST and ANIRA_DOMAIN_HOST_PINNED, for a plane at or above
   * handle.planes.count, for a NULL pointer array or plane pointer, and unless dtype
   * equals the tensor's own dtype (and is not 0); never converts. It is how a callback
   * that is handed planar tensors reaches their memory. The caller reads by the strides
   * from axis 1 on (all-zero = packed).
   *
   * @param tensor The tensor; NULL returns NULL.
   * @param plane The plane, below handle.planes.count.
   * @param dtype The element type the caller is about to read.
   * @returns The element pointer, or NULL.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_plane(tensor: number, plane: number, dtype: number): number {
    const m = this.module
    return m._anira_tensor_plane(tensor, plane, dtype) >>> 0
  }

  /**
   * The number of elements: the product of the first ndim extents, whatever the domain
   * and whether planar or not. 1 at rank 0 (the empty product), 0 when any extent is 0. 0
   * as well for what is not a count: a record of dtype 0 (the all-zero record of a
   * refused factory, never a filled one), ndim above ANIRA_MAX_RANK, a negative extent,
   * or a product that does not fit size_t.
   *
   * @param tensor The tensor; NULL returns 0.
   * @returns The element count; a plain number on wasm32.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_num_elements(tensor: number): number {
    const m = this.module
    return m._anira_tensor_num_elements(tensor) >>> 0
  }

  /**
   * One extent of the shape. Runtime extents are counts, never ANIRA_DYNAMIC; the raw
   * int64_t shape stays readable through the record.
   *
   * @param tensor The tensor; NULL returns 0.
   * @param axis The axis, below ndim.
   * @returns shape[axis]; 0 for an axis at or above ndim or ANIRA_MAX_RANK, a negative
   *   extent, or one that does not fit size_t.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_extent(tensor: number, axis: number): number {
    const m = this.module
    return m._anira_tensor_extent(tensor, axis) >>> 0
  }

  /**
   * sizeof of a record of this library, for an allocator that cannot see the header
   * (TypeScript, a binding): the Tier-1 records, whose size is the same on every target,
   * and the enumerated Tier-2 records, whose size is the target's and is the element
   * stride of the array enumerators.
   *
   * @param id The record.
   * @returns The size in bytes; 0 for an id this library does not know.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_sizeof(id: number): number {
    const m = this.module
    return m._anira_sizeof(id) >>> 0
  }

  /**
   * Ends a token: closes the descriptor of an owning kind (ANIRA_SYNC_SYNC_FILE_FD,
   * ANIRA_SYNC_OPAQUE_FD_SEMAPHORE with an fd of 0 or more; on Windows an NT handle above
   * 0, closed with CloseHandle) and zeroes the record: kind becomes ANIRA_SYNC_NONE,
   * under which the payload is never read, so a second reset closes nothing. Test kind,
   * never the payload: a token moved out of by a later pre-release carries fd -1 instead.
   * Every other kind is a non-owning handle and is only zeroed. Closing is a system call,
   * hence never on the driver thread. On WebAssembly no sync kind owns an
   * operating-system object and nothing is closed.
   *
   * @param token The token; NULL is a no-op.
   * Thread: [thread-safe, !audio-thread]
   */
  anira_sync_token_reset(token: number): void {
    const m = this.module
    m._anira_sync_token_reset(token)
  }

  /**
   * Duplicates a token so that it outlives its source: for the two owning fd kinds with
   * an fd of 0 or more a new descriptor of the same open file, close-on-exec (on Windows
   * DuplicateHandle for an NT handle above 0); the duplicate owns it and ends with
   * anira_sync_token_reset. A plain copy for every other kind. Duplicating is a system
   * call, hence never on the driver thread.
   *
   * @param token The token to duplicate, typically a non-owning view read from a ticket.
   * @param out Receives the duplicate on success; whatever it held is overwritten, not
   *   reset. Must not alias token.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL or aliasing argument or a
   *   descriptor that is not open; ANIRA_ERROR_OUT_OF_MEMORY when the process is out of
   *   descriptors; ANIRA_ERROR_NOT_SUPPORTED for an owning kind with an fd of 0 or more on
   *   WebAssembly, where nothing can own one. *out is untouched on failure. A failed status
   *   throws an AniraError.
   * Thread: [thread-safe, !audio-thread]
   */
  anira_sync_token_dup(token: number, out: number): number {
    const m = this.module
    return checkStatus(m, m._anira_sync_token_dup(token, out), 'anira_sync_token_dup')
  }

  /**
   * Scalar enumeration of the extension kinds this build understands, without a context:
   * NULL out returns the count, a short buffer is filled as far as it goes and returns
   * ANIRA_INCOMPLETE.
   *
   * @param count In: the capacity of out; out: the number of registered kinds.
   * @param out Receives the kind names (static storage), or NULL to ask for the count
   *   only.
   * @returns ANIRA_OK, ANIRA_INCOMPLETE, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL
   *   count. A failed status throws an AniraError.
   * Thread: [thread-safe]
   */
  anira_registered_ext_kinds(count: number, out: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_registered_ext_kinds(count, out),
      'anira_registered_ext_kinds'
    )
  }

  /**
   * Creates a tensor spec: no axes yet, window 0/0/0, time ratio (0, 0) = derive, latency
   * 0.
   *
   * @param name The canonical name: your name for this tensor, UTF-8, copied. Every other
   *   part of the configuration refers to the tensor by it (the per-entry name and layout
   *   records, the anchor, error messages). It reaches the engine too, for a slot the
   *   entry's tensors record does not name: a built-in engine whose side has names binds
   *   the slot by it (anira_plan_slot.binding), and a custom engine's load record carries
   *   it (anira_engine_load_info.input_names, output_names). Unique across the inputs and
   *   outputs of one model config.
   * @param dtype The model's true dtype (section 1).
   * @param role STREAMED, BUFFER, STATIC or STATE (both halves of a declared state pair
   *   carry STATE).
   * @returns What the entry writes to out. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_tensor_spec_create(name: string, dtype: number, role: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const name_ = name === null ? 0 : m.stringToUTF8OnStack(name)
      const out_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_tensor_spec_create(name_, dtype, role, out_, err),
        'anira_tensor_spec_create',
        err
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Sets one axis; axis index order is model memory order (NCHW vs NHWC is just axis
   * order). Which axis and role a marker may stand on is checked when the model is
   * validated (anira_handler_create, anira_handler_prepare), ANIRA_ERROR_CONFIG naming
   * the tensor.
   *
   * @param spec The spec.
   * @param i Axis index in model memory order; i < ANIRA_MAX_RANK; ndim becomes max(i +
   *   1).
   * @param tag The axis' meaning.
   * @param extent Extent > 0; ANIRA_DYNAMIC (set by the job) on the Time axis of a
   *   Streamed or Buffer spec; ANIRA_DATA_DEPENDENT (decided by the model) on one axis of a
   *   Buffer output.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for i >= ANIRA_MAX_RANK, an
   *   unknown tag, or an extent that is neither positive nor ANIRA_DYNAMIC nor
   *   ANIRA_DATA_DEPENDENT. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_tensor_spec_set_axis(
    spec: number,
    i: number,
    tag: number,
    extent: bigint
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_tensor_spec_set_axis(spec, i, tag, extent),
      'anira_tensor_spec_set_axis'
    )
  }

  /**
   * The window of a Streamed or Buffer spec: the Time extents one inference accepts, in
   * elements along the Time axis; the fixed case is window_min == window_max, and a
   * window quantum (anira_tensor_spec_set_window_quantum) narrows it to its multiples.
   * Beyond window_max the role decides: a Streamed job is cut into windows advancing by
   * the hop, a Buffer job (one inference, never cut) is refused at submit. A Buffer's
   * overlap is 0 (one object has no previous window): any other is ANIRA_ERROR_CONFIG,
   * naming the tensor. Optional: a Streamed spec, or a Buffer spec with a Time axis,
   * without a window (this setter never called, or called with (0, 0)) has one derived at
   * validation, the fixed window of its Time extent, or, on a dynamic Time axis, the
   * flexible window [1, ANIRA_UNBOUNDED], which for a Streamed spec follows the anchor
   * hops like any flexible window; the overlap is 0 then. A flexible window on the
   * dynamic Time axis of a Streamed spec (a flexible window on a fixed Time extent is
   * ANIRA_ERROR_CONFIG, naming the tensor) is a promise that the model runs any legal
   * length per call (no host block pins one): every plan's engine sets
   * ANIRA_ENGINE_FLAG_DYNAMIC_TIME, else anira_handler_prepare drops or refuses the plan;
   * a model of one length declares a fixed window. Every inference of the tensor runs a
   * legal window: the anchor hops a Hard session's calls run are the joint grid of the
   * time ratios and the window quanta within every window, and each call runs the largest
   * legal windows its elements allow (they accumulate until the window at the smallest
   * anchor hop, a small host block waiting for the next, and every window is then the
   * largest legal one at or below what has accumulated, up to the largest a call can
   * hold, so a large block runs as several inferences, each at its own Time extent, the
   * overlap retained). A declared window always wins. A Static or State spec, a Buffer
   * spec without a Time axis and a data-dependent Time axis (ANIRA_DATA_DEPENDENT) have
   * no window: a declared one is ANIRA_ERROR_CONFIG, naming the tensor. The derivation
   * never writes into the spec: anira_tensor_spec_window reads (0, 0, 0),
   * anira_model_config_to_json writes no window back, and the window in use is the plan
   * report's (anira_plan_slot.window, window_derived). An overlap without a window is not
   * derived: ANIRA_ERROR_CONFIG, naming the tensor. Defaults 0, 0, 0. Cross-field
   * legality (overlap < window_min, window_max >= window_min) is checked at prepare.
   *
   * @param spec The spec.
   * @param window_min The model's smallest legal Time extent, in elements; 0 with a
   *   window_max of 0: no window.
   * @param window_max The largest, or ANIRA_UNBOUNDED.
   * @param overlap Overlap of consecutive windows: the elements kept from the previous
   *   window. The advance per inference, the hop, is window_used - overlap. An output's
   *   window is aligned like an input's: the model writes the whole window, its newest hop
   *   at the tail, and the default post_process pushes that hop; the head answers older
   *   positions and is not pushed (an overlap-add is the model's or a processor's own).
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a negative value other than
   *   ANIRA_UNBOUNDED as window_max. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_tensor_spec_set_window(
    spec: number,
    window_min: bigint,
    window_max: bigint,
    overlap: bigint
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_tensor_spec_set_window(spec, window_min, window_max, overlap),
      'anira_tensor_spec_set_window'
    )
  }

  /**
   * The window quantum of a Streamed or Buffer spec (the model file's "window_quantum"):
   * the legal windows, the Time extents one inference accepts, are the multiples of the
   * quantum inside [window_min, window_max], the window declared or derived
   * (anira_tensor_spec_set_window); the two ends need not be multiples (a quantum of 128
   * over [100, 1000] admits 128, 256, ..., 896). What a model needs of its length is
   * divisibility (a U-Net's multiples of 128), so the grid starts at 0, not at
   * window_min. Checked when the model is validated (anira_handler_create,
   * anira_handler_prepare), ANIRA_ERROR_CONFIG naming the tensor: a window with no
   * multiple of the quantum inside it, and a quantum above 1 on a spec without a window
   * (Static, State, a Buffer without a Time axis, a data-dependent Time axis). Under an
   * Async contract a job whose extent is off the grid is refused or padded by the job's
   * pad option (anira_job_options_set_pad). Under a Hard contract the quantum is part of
   * the anchor hops of a Streamed tensor (the hops its window, the hop plus the overlap,
   * is a multiple at), so every inference runs a legal window; quanta and time ratios
   * that leave no anchor hop are ANIRA_ERROR_CONFIG naming the tensor. A second call
   * replaces the quantum.
   *
   * @param spec The spec.
   * @param quantum The quantum in elements along the Time axis, >= 0; 0 (the default)
   *   declares none, and 1 means the same.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL spec or a negative
   *   quantum. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_tensor_spec_set_window_quantum(spec: number, quantum: bigint): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_tensor_spec_set_window_quantum(spec, quantum),
      'anira_tensor_spec_set_window_quantum'
    )
  }

  /**
   * The tensor's Time advance relative to the anchor tensor
   * (anira_model_config_set_anchor), on a Streamed spec or a Buffer spec with a Time
   * axis: a Buffer output's Time extent follows the anchor's by it. A flexible window
   * follows the anchor hop, the anchor elements one inference consumes, one for every
   * tensor of an inference: the tensor's hop is the anchor hop times this ratio, so every
   * legal anchor hop is a multiple of den (the ratio reduced), and no host block pins
   * one; a ratio of 0 is ANIRA_ERROR_CONFIG at prepare. A Static or State spec, a Buffer
   * spec without a Time axis and an output with an ANIRA_DATA_DEPENDENT axis have no time
   * ratio, and neither has any tensor of a model without an anchor: ANIRA_ERROR_CONFIG,
   * naming the tensor.
   *
   * @param spec The spec.
   * @param num This tensor advances num elements ...
   * @param den ... per den anchor elements; (0, 0) = derive (default): a fixed window's
   *   ratio from its hop, a flexible window's 1/1.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a negative value or den == 0
   *   with num != 0. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_tensor_spec_set_time_ratio(spec: number, num: bigint, den: bigint): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_tensor_spec_set_time_ratio(spec, num, den),
      'anira_tensor_spec_set_time_ratio'
    )
  }

  /**
   * Outputs only: the model's internal delay along the Time axis, which the reported
   * latency adds.
   *
   * @param spec The spec.
   * @param latency Model-internal delay along Time, in elements; default 0.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a negative latency. A failed
   *   status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_tensor_spec_set_latency(spec: number, latency: bigint): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_tensor_spec_set_latency(spec, latency),
      'anira_tensor_spec_set_latency'
    )
  }

  /**
   * Declared state passing: pairs a state input with the state output it is fed from on
   * the next inference. Both halves carry ANIRA_ROLE_STATE; the pairing is stated once,
   * on the input (JSON: "state_source" on the input spec). anira holds the pair in the
   * handler, two buffers on the port of the state input in the spec's shape and dtype
   * (zeroed at create and at prepare), and copies nothing: as the first step of every
   * inference, ahead of the processor's before_inference, the model's state input is
   * bound to the read buffer (the last state) and the state output to the write buffer,
   * and as the last step, behind the processor's after_inference, the two flip; under a
   * plan whose engine sets ANIRA_ENGINE_FLAG_STATE_ALIAS both halves are bound to the
   * read buffer and nothing flips. A failed inference (an engine failure, a non-OK
   * processor) does not flip, so the state keeps its last good value. anira_handler_reset
   * re-initialises the state at the first inference of the new stream; the state survives
   * a plan switch inside one variant, and a switch to another variant re-initialises it
   * unless the contract keeps it (anira_contract_hard_set_variant_state;
   * ANIRA_VARIANT_STATE_FRESH is the default). A model with a pair runs as
   * ANIRA_MODEL_STATEFUL whatever its state says. Validation (ANIRA_ERROR_CONFIG naming
   * the tensor, at create and at prepare): every state input names exactly one state
   * output and every state output is named by exactly one state input; the two halves
   * have equal dtype and shape; a state spec has no Time axis, window, time ratio or
   * latency, and neither a ring dtype nor the anchor may name it. Its buffers take the
   * spec's dtype, as every model tensor does: a custom engine binds what its load
   * accepts, and a built-in engine refuses at load (ANIRA_ERROR_NOT_SUPPORTED) what its
   * runtime cannot carry. ANIRA_ERROR_NOT_SUPPORTED: a state tensor with a transposed
   * layout. A second call replaces the name.
   *
   * @param spec The spec of a state INPUT (role ANIRA_ROLE_STATE).
   * @param output_canonical The canonical name of the state output this input is fed
   *   from, UTF-8, copied; resolved when the model is validated (anira_handler_create,
   *   anira_handler_prepare), like the anchor's name.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL spec, a NULL or empty
   *   name, or a spec whose role is not ANIRA_ROLE_STATE. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_tensor_spec_set_state_source(spec: number, output_canonical: string): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const output_canonical_ = output_canonical === null ? 0 : m.stringToUTF8OnStack(output_canonical)
      return checkStatus(
        m,
        m._anira_tensor_spec_set_state_source(spec, output_canonical_),
        'anira_tensor_spec_set_state_source'
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Sets an extension on the spec (section 1b); one slot per kind, a second set replaces
   * the first.
   *
   * @param spec The spec.
   * @param ext The payload; deep-copied through the registry row.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL or short header;
   *   ANIRA_ERROR_EXTENSION_VERSION for a known kind at an unregistered version. A failed
   *   status throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_tensor_spec_set_ext(spec: number, ext: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_tensor_spec_set_ext(spec, ext, err),
        'anira_tensor_spec_set_ext',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The JSON twin of set_ext: a known kind is parsed through its registry row, an unknown
   * kind keeps the text.
   *
   * @param spec The spec.
   * @param kind The extension kind.
   * @param utf8 The extension object as JSON text, optionally with a "version" member
   *   (default 1).
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL kind or text;
   *   ANIRA_ERROR_JSON for malformed text; ANIRA_ERROR_EXTENSION_VERSION for a known kind
   *   at an unregistered version. A failed status throws an AniraError with the entry's
   *   message.
   * Thread: [main-thread]
   */
  anira_tensor_spec_set_ext_json(spec: number, kind: string, utf8: string): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const kind_ = kind === null ? 0 : m.stringToUTF8OnStack(kind)
      const utf8_ = utf8 === null ? 0 : m.stringToUTF8OnStack(utf8)
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_tensor_spec_set_ext_json(
          spec,
          kind_,
          utf8_,
          utf8 === null ? 0 : m.lengthBytesUTF8(utf8),
          err
        ),
        'anira_tensor_spec_set_ext_json',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Destroys a spec; NULL-safe. A spec added to a model config was copied and may be
   * destroyed right after.
   *
   * @param spec The spec, or NULL.
   * Thread: [main-thread]
   */
  anira_tensor_spec_destroy(spec: number): void {
    const m = this.module
    m._anira_tensor_spec_destroy(spec)
  }

  /**
   * Creates a Hard (real-time) contract with the host blocks; the fixed-block host earns
   * the tight latency. The defaults: MEASURED budget, UNTIL_STABLE warmup, BYPASS on
   * miss, driver_ratio ANIRA_DRIVER_RATIO_AUTO, driver_wait ANIRA_WAIT_BLOCKING
   * (ANIRA_WAIT_SPIN_BACKOFF on WebAssembly), auto execution (ANIRA_EXECUTION_AUTO), no
   * edge-cost limit (ANIRA_EDGE_UNKNOWN). The blocks are both 0 (the host blocks left
   * unset, completed by hard_set_host_blocks or refused at prepare: 0, 0, 0 is legal
   * here) or both finite and > 0 with host_block_min <= host_block_max
   * (anira_handler_prepare refuses a host_block_max above 2^48 anchor elements,
   * ANIRA_ERROR_CONFIG); host_block_min < host_block_max allows the blocks between them
   * on the range's quantum (anira_contract_hard_set_host_block_quantum: its multiples;
   * without one, every whole anchor element, or every multiple of host_block_min where
   * that is below one anchor element, so a host that may pass blocks below its announced
   * minimum announces a smaller one). A block need not be whole: a fractional block (for
   * a model with no stream at the host rate, e.g. a control-rate decoder at
   * samplesPerBlock / 2048.0) is taken as the rational the latency calculation recovers
   * from it (1e-6 relative, denominator at most 2^20), and the host moves an element of a
   * stream only once a whole one has accumulated: after its k-th call it has pushed and
   * popped floor(k * b) elements of a stream whose block is b, so one call carries
   * floor(b) or ceil(b) of them (0 or 1 for 0.25, the 1 on every fourth call); under a
   * range of fractional blocks, floor(b_1 + ... + b_k) of the blocks so far, the same
   * rule for a varying block, and such a range declares its quantum
   * (anira_contract_hard_set_host_block_quantum: audio blocks of 1 to 512 samples over
   * 2048 are the range 1/2048 to 512/2048 with the quantum 1/2048).
   *
   * @param host_block_min Smallest block the host callback delivers, in Time-axis
   *   elements of the anchor tensor; may be fractional (0.25: one element every fourth
   *   callback).
   * @param host_block_max Largest; host_block_min == host_block_max is the fixed-block
   *   host. May be fractional like host_block_min.
   * @param host_rate Anchor elements per second the host runs at (48000 for audio).
   * @returns What the entry writes to out. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_contract_create_hard(
    host_block_min: number,
    host_block_max: number,
    host_rate: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_contract_create_hard(
          host_block_min,
          host_block_max,
          host_rate,
          out_,
          err
        ),
        'anira_contract_create_hard',
        err
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Creates an Async contract: no deadline (the offline posture), FINISH on late,
   * parallel and max_tickets auto (0), no window_max (ANIRA_UNBOUNDED), no host_block_max
   * (0), no edge-cost limit (ANIRA_EDGE_UNKNOWN).
   *
   * @returns What the entry writes to out. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_contract_create_async(): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_contract_create_async(out_, err),
        'anira_contract_create_async',
        err
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Patches the host blocks, e.g. of a contract loaded from a file (section 8), under the
   * rules of anira_contract_create_hard; a refusal leaves the host blocks as they were. A
   * stored host_block_quantum stays: its multiples between the new ends are the new
   * range's blocks (anira_contract_hard_set_host_block_quantum).
   *
   * @param contract A Hard contract.
   * @param host_block_min See anira_contract_create_hard; may be fractional.
   * @param host_block_max See anira_contract_create_hard; may be fractional.
   * @param host_rate See anira_contract_create_hard.
   * @returns ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract, a block that is NaN, infinite or
   *   negative, one block 0 and the other not, host_block_min > host_block_max, or a
   *   negative host_rate. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_set_host_blocks(
    contract: number,
    host_block_min: number,
    host_block_max: number,
    host_rate: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_contract_hard_set_host_blocks(
        contract,
        host_block_min,
        host_block_max,
        host_rate
      ),
      'anira_contract_hard_set_host_blocks'
    )
  }

  /**
   * The quantum of the host block range: a range's blocks are its two ends as they are
   * and every multiple of host_block_quantum between them (the rule of a tensor's window
   * quantum), and the worker latency and inference-slot count, the inline load and its
   * verdict (anira_rt_verdict), hybrid execution's delay and verdict and
   * ANIRA_EXECUTION_AUTO's time rule count exactly those blocks. The ends need not be
   * multiples: a quantum of 64 over the range 32 to 64 gives the blocks 32 and 64 (40
   * gives 32, 40 and 64), and a quantum at or above host_block_max, of any finite size,
   * its two ends alone. For a range of fractional blocks, whose blocks no grid of whole
   * samples finds: audio blocks of 1 to 512 samples on a control-rate anchor at 1/2048 of
   * the audio rate are the range 1/2048 to 512/2048 with the quantum 1/2048 (a range from
   * 64 samples has the smallest block 1/32, and 65/2048 occurs). The host moves a
   * stream's elements by the accumulation rule, floor(b_1 + ... + b_k) by its k-th call,
   * whatever block each call carries (anira_contract_create_hard). With a quantum or
   * without, the latency covers every sequence of the range's blocks, those of a burst
   * host included, which calls the blocks of one device period back to back (issue #228;
   * under inline execution the adaptation alone). 0, the default, declares none: the
   * quantum is then one anchor element, or host_block_min where that is smaller (the
   * blocks of a range from 1/2048 are its multiples), counted from host_block_min on
   * every figure; a range whose host_block_min is below one anchor element logs one
   * Warning at anira_handler_prepare naming that step and this field. Known limit: a host
   * whose blocks are finer than such a minimum (a 64-sample host's range from 1/32 of a
   * control-rate frame, where 65/2048 occurs) is under-counted, which anira cannot
   * detect: it declares its quantum. A fixed contract (host_block_min == host_block_max),
   * and two ends a relative 1e-6 apart, have one block whatever the quantum. Read at
   * prepare, which refuses blocks and a quantum, declared or the default, that share no
   * common denominator of at most 2^31 per hop with the anchor's hop, a block or quantum
   * too small to represent (below about 1e-6 of a hop), and a range whose largest block
   * is too large to count on that grid (ANIRA_ERROR_CONFIG). The contract file's
   * "host_block_quantum".
   *
   * @param contract A Hard contract.
   * @param host_block_quantum The quantum of the host block range, in Time-axis elements
   *   of the anchor tensor, finite and > 0; 0 (the default) declares none.
   * @returns ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract or a quantum that is NaN, infinite
   *   or negative; a refusal leaves the quantum as it was. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_set_host_block_quantum(
    contract: number,
    host_block_quantum: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_contract_hard_set_host_block_quantum(contract, host_block_quantum),
      'anira_contract_hard_set_host_block_quantum'
    )
  }

  /**
   * The per-inference budget of a Hard contract (v2's max_inference_time when EXPLICIT):
   * the inference time the session's latency and entries are sized for (beside an idle
   * inference thread's worst pickup, once per call, where the inference threads run the
   * inferences). The warm-up pass also measures the inference time; a measured budget is
   * the maximum of its last four inferences; under an explicit budget the timings are
   * only reported. A MEASURED budget makes the latency depend on the machine; an explicit
   * one gives a reproducible latency.
   *
   * @param contract A Hard contract.
   * @param kind MEASURED (default) is what the warm-up pass measures at prepare; EXPLICIT
   *   reads explicit_ms.
   * @param explicit_ms Per-inference budget in milliseconds, read for EXPLICIT only.
   * @returns ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
   *   ANIRA_ERROR_INVALID_ARGUMENT for an unknown kind or, with EXPLICIT, explicit_ms <= 0.
   *   A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_set_budget(
    contract: number,
    kind: number,
    explicit_ms: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_contract_hard_set_budget(contract, kind, explicit_ms),
      'anira_contract_hard_set_budget'
    )
  }

  /**
   * The warm-up pass of a Hard contract at prepare (anira_warmup_mode; v2's warm_up when
   * FIXED, which ran per instance at load, now per plan through the session). The warm-up
   * pass also measures the inference time; a measured budget is the maximum of its last
   * four inferences; under an explicit budget the timings are only reported.
   *
   * @param contract A Hard contract.
   * @param mode UNTIL_STABLE (default), FIXED, or NONE. A MEASURED budget needs a pass of
   *   at least one inference: NONE and FIXED 0 are ANIRA_ERROR_CONFIG at prepare.
   * @param iterations Iterations for FIXED only.
   * @returns ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
   *   ANIRA_ERROR_INVALID_ARGUMENT for an unknown mode. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_set_warmup(
    contract: number,
    mode: number,
    iterations: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_contract_hard_set_warmup(contract, mode, iterations),
      'anira_contract_hard_set_warmup'
    )
  }

  /**
   * What the handler delivers when an inference misses its deadline.
   *
   * @param contract A Hard contract.
   * @param policy BYPASS (default; requires shape-compatible I/O along the anchored Time
   *   axis), HOLD_LAST, ZEROS or CALLBACK (needs anira_contract_hard_set_miss_fn, in either
   *   order; checked at prepare).
   * @returns ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
   *   ANIRA_ERROR_INVALID_ARGUMENT for an unknown policy. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_set_on_miss(contract: number, policy: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_contract_hard_set_on_miss(contract, policy),
      'anira_contract_hard_set_on_miss'
    )
  }

  /**
   * The backup function of ANIRA_MISS_CALLBACK. The pair is copied with the contract at
   * anira_handler_prepare and must outlive the prepared handler; it is read only under
   * the CALLBACK policy, in whichever order the two setters ran. A contract file can say
   * "on_miss": "callback" but cannot carry a function: set the pair on the parsed
   * contract before prepare.
   *
   * @param contract A Hard contract.
   * @param fn The backup function, or NULL to clear the pair.
   * @param user_data Handed to fn as it is; never read by anira.
   * @returns ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_set_miss_fn(
    contract: number,
    fn: number,
    user_data: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_contract_hard_set_miss_fn(contract, fn, user_data),
      'anira_contract_hard_set_miss_fn'
    )
  }

  /**
   * The share of each host block's period the driver thread may spend on inference,
   * running it or waiting for it: under worker execution the ordinary Hard entries that
   * request a Streamed output (anira_handler_process, anira_handler_pop_data and their
   * multi forms) wait for their block (over a range whose calls collect what they submit,
   * for the inferences in flight too) up to that share of the call's own block (one that
   * does not carry the anchored slot, a pop of an input-driven model among them: the
   * block the last call that carried it moved, at most host_block_max), and the latency
   * is sized for that wait; a call that requests no Streamed output never waits in an
   * ordinary entry. Under inline execution (anira_contract_hard_set_execution) nothing
   * waits: a plan's verdict is ANIRA_RT_COMFORTABLE while the share of a block's period
   * its inferences take stays below the ratio (anira_rt_verdict), and
   * ANIRA_EXECUTION_AUTO chooses inline only while every plan's share does. Under hybrid
   * execution a call whose block is not deliverable after its own share waits for the
   * chunks the inference threads took (over a range whose calls collect what they submit,
   * also once its block is) up to that share of its own block, and the latency is sized
   * with it as a worker's wait (at 0 it never waits, and a batch is collected a call
   * later or more). ANIRA_DRIVER_RATIO_AUTO (the default) resolves when the handler is
   * prepared: 0, no wait, under worker execution, 0.5 under inline and hybrid execution;
   * an explicit value from 0 to 1 applies to either as it is;
   * anira_handler_get_driver_ratio answers the resolved value. Replaces 3.0.0-alpha's
   * wait_ratio; the 2.x blocking_ratio.
   *
   * @param contract A Hard contract.
   * @param ratio ANIRA_DRIVER_RATIO_AUTO (the default), or a share from 0 to 1; the 2.x
   *   blocking_ratio one-to-one.
   * @returns ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract, or a ratio that is neither
   *   ANIRA_DRIVER_RATIO_AUTO nor from 0 to 1 (NaN included). A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_set_driver_ratio(contract: number, ratio: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_contract_hard_set_driver_ratio(contract, ratio),
      'anira_contract_hard_set_driver_ratio'
    )
  }

  /**
   * How the driver thread waits for a result: the ordinary Hard entries under a
   * driver_ratio above 0, the _wait twins, the non-real-time mode of the 2.x class, the
   * warm-up pass of a prepare and of anira_handler_add_variant (on the thread that calls
   * them). ANIRA_WAIT_BLOCKING: the backoff schedule's immediate and paused looks at the
   * chunk's completion word (no sleep), then asleep on the chunk's semaphore, which a
   * completion releases only for a registered waiter; ANIRA_WAIT_SPIN_BACKOFF: polling
   * the chunk's completion word with the backoff the inference threads use, no sleep past
   * the deadline. A call that does not wait reads the completion words alone under
   * either. A completion ends a BLOCKING wait at once; a timed one ends as late as the
   * kernel's timer allows on Linux, Android and Apple platforms (the operating system's
   * own wait: a futex, a Mach semaphore), and on Windows on a high-resolution timer of
   * the semaphore's, about half a millisecond past its deadline, where a SPIN_BACKOFF
   * wait sleeps on its session's (the usage guide lists the measured limits). Default
   * BLOCKING; SPIN_BACKOFF on WebAssembly, where the driver thread (the audio worklet,
   * the page's main thread) may not block: there a BLOCKING that is set resolves to
   * SPIN_BACKOFF when the handler is prepared, with an Info record, and a wait spins
   * without a sleep. Read at prepare only; every plan slot's wait_strategy reports what
   * the prepare resolved. The inference threads' wait for work is the idle wait of the
   * thread group that runs the handler's work
   * (anira_context_config_set_realtime_idle_wait;
   * anira_context_config_set_normal_idle_wait under a realtime ANIRA_THREADS_SHARED).
   *
   * @param contract A Hard contract.
   * @param wait ANIRA_WAIT_BLOCKING (the default natively) or ANIRA_WAIT_SPIN_BACKOFF
   *   (the default on WebAssembly).
   * @returns ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract or a value that is no
   *   anira_wait_strategy. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_set_driver_wait(contract: number, wait: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_contract_hard_set_driver_wait(contract, wait),
      'anira_contract_hard_set_driver_wait'
    )
  }

  /**
   * The ring dtype of one tensor under a Hard contract: the element type the tensor forms
   * of the Hard entries carry across the ABI and anira_ring_dtype reports, held by the
   * ring as is. Nothing in anira converts: the Hard entries copy between the host and the
   * ring, a ring dtype that differs from the spec's dtype (the model's) is
   * ANIRA_ERROR_CONFIG at prepare, unless a processor of the pipeline fills the phase
   * that moves that ring (pre_process for an input, post_process for an output) and so
   * takes the difference on itself; the default bodies of anira/abi/processor.h refuse
   * such a slot at run time. Set per tensor by canonical name, so an input and an output
   * may differ; a tensor never set streams its spec's dtype, so a host whose samples are
   * the model's sets nothing, and one of another sample type sets its type here and adds
   * the converting processor. A name that matches no Streamed tensor is checked at
   * prepare, not here.
   *
   * @param contract A Hard contract.
   * @param canonical The tensor's canonical name (the one its spec was created with).
   * @param dtype The element type of the host's samples for that tensor; the spec's dtype
   *   for every tensor that was never set.
   * @returns ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract, a NULL or empty name, or a dtype of
   *   0. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_set_ring_dtype(
    contract: number,
    canonical: string,
    dtype: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const canonical_ = canonical === null ? 0 : m.stringToUTF8OnStack(canonical)
      return checkStatus(
        m,
        m._anira_contract_hard_set_ring_dtype(contract, canonical_, dtype),
        'anira_contract_hard_set_ring_dtype'
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The declared stream latency of one output under a Hard contract, in samples of that
   * output: what anira_handler_get_latency reports for the slot and what its receive ring
   * is primed with, REPLACING the figure anira computes (the buffer-adaptation delay, the
   * queue term, the wait credit and the model's internal latency;
   * docs/sphinx/latency.rst). A host that needs one figure across block sizes, or one
   * that aligns this stream with another, sets it; every output never named keeps the
   * computed figure. Never below the model's internal latency
   * (anira_tensor_spec_set_latency: a stream cannot deliver before the model does).
   * Checked at anira_handler_prepare, not here: a figure below that floor, and a name
   * that matches no Streamed output (an input has no stream latency), are
   * ANIRA_ERROR_CONFIG there. Set per output by canonical name, a second set of a name
   * replacing the first. In a contract file the key is "latencies": {"<name>": samples}
   * in the hard object.
   *
   * @param contract A Hard contract.
   * @param canonical The canonical name of a Streamed output (the one its spec was
   *   created with).
   * @param samples The stream latency in samples of that output, at most INT32_MAX.
   * @returns ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract, a NULL or empty name, or samples
   *   above INT32_MAX (the scheduler's per-output figure is a long: one bound on every
   *   platform). A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_set_latency(
    contract: number,
    canonical: string,
    samples: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const canonical_ = canonical === null ? 0 : m.stringToUTF8OnStack(canonical)
      return checkStatus(
        m,
        m._anira_contract_hard_set_latency(contract, canonical_, samples),
        'anira_contract_hard_set_latency'
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The state of a variant switch (anira_variant_state; the JSON key "variant_state":
   * "fresh" or "keep" of the hard object): what the model's state is when
   * anira_handler_set_plan moves the stream to a plan of another variant of the inference
   * stage. FRESH, the default: the new variant starts from its initial state. The driver
   * thread notes the switch when it forms the first chunk on the other variant, and ahead
   * of that chunk's inference, on the inference thread, every declared State pair
   * (ANIRA_ROLE_STATE) is re-initialised to zeros and the engine of the chunk's plan is
   * reset (anira_engine_desc.reset, an exclusive handler's), each plan at its own first
   * inference behind the switch; chunks formed before it finish on the state they ran
   * with and are delivered, the processor's reset is not called (the stream continues)
   * and the latency does not change. A switch back is a switch: A, B, A starts A fresh
   * again. KEEP: nothing happens at the switch, and the declared state carries over from
   * one variant to the next. Under either value a plan switch inside one variant
   * re-initialises nothing, and state an engine keeps inside itself is never carried from
   * one plan's engine to another's: under KEEP each engine continues from where it
   * stopped, under FRESH it starts over. Read at anira_handler_prepare with the rest of
   * the contract; a handler over one variant never switches.
   *
   * @param contract A Hard contract.
   * @param state ANIRA_VARIANT_STATE_FRESH (default) or ANIRA_VARIANT_STATE_KEEP.
   * @returns ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract or a value anira_variant_state does
   *   not name. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_set_variant_state(contract: number, state: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_contract_hard_set_variant_state(contract, state),
      'anira_contract_hard_set_variant_state'
    )
  }

  /**
   * Where the handler's inferences run (anira_execution; the JSON key "execution":
   * "worker", "inline", "hybrid" or "auto" of the hard object). WORKER: on the inference
   * threads. INLINE: on the driver thread, inside the Hard entry that completes the hop,
   * on an executor of the handler's own, with the latency's queue term dropped
   * (anira_handler_get_latency). An inline handler needs no inference thread: its prepare
   * runs the warm-up pass on the calling thread, and a context without inference threads
   * of its own streams it. On WebAssembly no plan of an inline handler runs on a
   * JavaScript engine (anira_em_pipeline_add_js_engine), which runs on the inference
   * threads alone: a forced INLINE over one is ANIRA_ERROR_NOT_SUPPORTED at prepare,
   * naming the plan and the engine, and so is anira_handler_add_variant of such a variant
   * beside an inline stream, forced or chosen by AUTO. HYBRID: as INLINE, a call that
   * runs several inferences (several hops, or where the calls vary in length several
   * windows) sharing them with the inference threads, its latency sized as a worker's
   * with the driver thread as one more parallel inference (natively only: a WebAssembly
   * build refuses it at prepare with ANIRA_ERROR_NOT_SUPPORTED; a stateful handler, a
   * host block range in which no call runs two inferences and a context without inference
   * threads of its own resolve it to INLINE with an Info record). A processor that fills
   * before_inference or after_inference must promise them in realtime_phases under INLINE
   * and HYBRID, since they run on the driver thread then (ANIRA_ERROR_CONFIG at prepare
   * otherwise; under HYBRID they run on an inference thread too, at once with the driver
   * thread's); an engine that does not set ANIRA_ENGINE_FLAG_REALTIME_SAFE runs with a
   * Warning, outside RealtimeSanitizer's scope. AUTO, the default: the prepare chooses
   * inline where every plan's engine and every filled inference hook promise real-time
   * safety and every plan's inline load is below the driver_ratio, worker otherwise, with
   * an Info record (ANIRA_EXECUTION_AUTO); it never chooses HYBRID. Read at
   * anira_handler_prepare with the rest of the contract; the handler's, for every plan of
   * its table (anira_handler_get_execution, anira_plan_info.execution).
   *
   * @param contract A Hard contract.
   * @param execution ANIRA_EXECUTION_WORKER, ANIRA_EXECUTION_INLINE,
   *   ANIRA_EXECUTION_HYBRID or ANIRA_EXECUTION_AUTO (default).
   * @returns ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract or a value anira_execution does not
   *   name. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_set_execution(contract: number, execution: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_contract_hard_set_execution(contract, execution),
      'anira_contract_hard_set_execution'
    )
  }

  /**
   * The per-job deadline of an Async contract (the contract file's "deadline_ms" of the
   * async object); an absolute per-job override is the deadline_ms argument of
   * anira_handler_submit. A contract deadline also warms the handler's plans up at
   * anira_handler_prepare: each fixed-shape plan (no Time axis the job sets runs more
   * than one window, no output is data-dependent) runs ordinary inferences on the thread
   * group that runs the handler's class under ANIRA_WARMUP_UNTIL_STABLE (or takes the
   * model's figure an earlier prepare measured), and its plan row reports the figure and
   * its verdict against this deadline (anira_plan_info.rt_factor, rt_verdict); the
   * prepare never fails for slowness, and a figure lets ANIRA_LATE_DROP cancel a job at
   * admission. A refusal leaves the deadline as it was.
   *
   * @param contract An Async contract.
   * @param deadline_ms The relative deadline in milliseconds, the clock starting at
   *   submit, at most 9223372036854 (about 292 years, the range of a signed 64-bit count of
   *   nanoseconds); < 0 (the default) = none, the offline posture.
   * @returns ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on a Hard contract;
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract, or a deadline that is NaN, infinite
   *   or above 9223372036854 ms (no read-back could hold it). A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_contract_async_set_deadline(contract: number, deadline_ms: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_contract_async_set_deadline(contract, deadline_ms),
      'anira_contract_async_set_deadline'
    )
  }

  /**
   * The scheduling policy of an Async contract: what a job past its deadline does, how
   * many of the handler's inferences run at once, and how many tickets it holds open (the
   * contract file's "on_late", "parallel" and "max_tickets" of the async object). Read at
   * anira_handler_prepare, which resolves the two autos and refuses a parallel above 1
   * for a stateful model (ANIRA_ERROR_NOT_SUPPORTED) and a max_tickets above 65536, the
   * slots a ticket's 16 bits number (ANIRA_ERROR_CONFIG). A job's deadline is its
   * submit's (anira_handler_submit's deadline_ms), else the submit time plus the
   * contract's relative one (anira_contract_async_set_deadline); a job without one is
   * never late. ANIRA_LATE_DROP cancels a job at its first chunk boundary past its
   * deadline, and at admission where its plan has a figure (a contract deadline's
   * warm-up, anira_contract_async_set_deadline). A refusal leaves the policy as it was.
   *
   * @param contract An Async contract.
   * @param on_late FINISH (default: every window runs, a job ends DONE or LATE by its
   *   end) or DROP (cancels a job at its first chunk boundary past its deadline, or at
   *   admission when its plan's figure says it cannot end in time: ANIRA_ERROR_DEADLINE).
   *   Under either class, REALTIME or NORMAL.
   * @param parallel The most inferences of the handler that run at once, the plan row's
   *   rt_parallel; 0 (the default) = auto, the resolved instance count of the load the
   *   handler runs on (max_instances), so a stateless job's chunks fill every instance. A
   *   stateful handler runs one at a time on its own executor, and above 1 it is
   *   ANIRA_ERROR_NOT_SUPPORTED at prepare. A value below auto leaves threads to everything
   *   else (an offline render beside a stream). On the threads that serve REALTIME work the
   *   Hard reserve bounds every Async handler's jobs together as well: at most those
   *   threads minus the parallel inferences of the prepared Hard handlers that use them
   *   (worker: their instances; hybrid: their shared slots), and one when that leaves none,
   *   which the change that makes it so (a prepare, a group's start, a host thread made or
   *   destroyed) logs as a Warning naming the handlers. The reserve holds back the jobs
   *   that would start; one already running when the limit falls (a Hard prepare that adds
   *   places: a handler's first, a re-prepare to more parallel inferences,
   *   anira_handler_add_variant's warm-up pass while it runs; a thread that serves REALTIME
   *   work destroyed) runs to its end (no job is interrupted). A re-prepare keeps its
   *   previous session's places counted until the new session takes them over, or, for an
   *   inline or an Async session, gives them back by its end.
   * @param max_tickets The most tickets the handler holds open: a ticket is open from its
   *   submit to its close (anira_handler_ticket_close), and one closed while its job is
   *   pending counts until the job ends; a submit with none free is ANIRA_ERROR_CAPACITY. 0
   *   (the default) = auto: parallel + 1 under a contract deadline (one job per parallel
   *   inference and the next one), 64 without.
   * @returns ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on a Hard contract;
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract or an on_late that anira_late_policy
   *   does not name. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_async_set_policy(
    contract: number,
    on_late: number,
    parallel: number,
    max_tickets: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_contract_async_set_policy(contract, on_late, parallel, max_tickets),
      'anira_contract_async_set_policy'
    )
  }

  /**
   * The host's limit on one inference of an Async job (the contract file's "window_max"
   * of the async object), what it can hold in memory: a maximum only (the smallest window
   * is the model's window_min; a job below it is the job's pad option's,
   * anira_job_options_set_pad). Three limits meet in one inference: the model's in the
   * spec's window (anira_tensor_spec_set_window), the engine's as a refusal of an
   * unbounded load, and the host's here; the effective window of one inference is the
   * job's extent clamped to [window_min, min(the spec's window_max, this window_max)] on
   * the window quantum's grid (anira_tensor_spec_set_window_quantum), the tensors other
   * than the anchor following by their time ratios. A Streamed job longer than the
   * effective maximum is cut into windows of at most that size; a Buffer job above it is
   * refused at submit. An unbounded effective maximum stages nothing of the job's size:
   * prepare refuses a slot that could need staging, naming this field. Read at
   * anira_handler_prepare, which refuses a window_max below the anchor's window_min, one
   * that holds no legal window of it, one at which a tensor's extents at the largest
   * window or the chunk's storage would not fit the address space, one that leaves a
   * follower none of its own windows, one at which no count of the anchor's range is a
   * multiple of a follower's time ratio's denominator, and one that a follower's time
   * ratio carries past int64 where the follower has no window of its own
   * (ANIRA_ERROR_CONFIG, naming the slot). A refusal leaves the limit as it was.
   *
   * @param contract An Async contract.
   * @param window_max The largest window one inference of a job takes, in Time-axis
   *   elements of the model's anchor tensor (anira_model_config_set_anchor), from 1 to
   *   9007199254740991 (2^53 - 1, which every read-back holds exactly, TypeScript's number
   *   included); ANIRA_UNBOUNDED (the default) sets no limit.
   * @returns ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on a Hard contract;
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract, or a window_max of 0, negative
   *   other than ANIRA_UNBOUNDED, or above 9007199254740991. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_contract_async_set_window_max(contract: number, window_max: bigint): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_contract_async_set_window_max(contract, window_max),
      'anira_contract_async_set_window_max'
    )
  }

  /**
   * The host's block maximum under an Async contract (the contract file's
   * "host_block_max" of the async object): the longest continued job
   * (ANIRA_JOB_STREAM_CONTINUE) the host feeds its stream with, which the stream's ring
   * holds beside what the windows in flight read. A handler whose model has a Streamed
   * input anchor and a bounded effective window allocates the ring at prepare: 2 *
   * parallel + 2 of the anchor's largest legal hops plus this maximum, the overlap, and
   * one window more behind them (a mirror), by each Streamed input's time ratio, times
   * its frame (the slot's other extents) and its element size. A continued job holds up
   * to 2 * parallel + 1 of those hops plus this maximum; a longer one is refused at
   * submit (ANIRA_ERROR_CONFIG). Without one (0) the ring holds the 2 * parallel + 2 hops
   * alone, so a stateful model (parallel 1) takes continued jobs of up to 3 hops: declare
   * the host's block when it is longer, an analyser fed audio callbacks of 1024 frames at
   * a hop of 256 for one. Read at anira_handler_prepare, which refuses a block maximum
   * where the handler has no ring to size (a model without a Streamed input anchor, an
   * unbounded effective window, the edge cost ANIRA_EDGE_ZERO_COPY, under which no
   * continued job runs) and one at which the ring would not fit the address space
   * (ANIRA_ERROR_CONFIG, naming host_block_max). A refusal leaves the maximum as it was.
   *
   * @param contract An Async contract.
   * @param host_block_max The longest continued job the host submits, in Time-axis
   *   elements of the model's anchor tensor, from 1 to 9007199254740991 (2^53 - 1); 0 (the
   *   default) declares none.
   * @returns ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on a Hard contract;
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract, or a host_block_max that is
   *   negative or above 9007199254740991. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_async_set_host_block_max(
    contract: number,
    host_block_max: bigint
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_contract_async_set_host_block_max(contract, host_block_max),
      'anira_contract_async_set_host_block_max'
    )
  }

  /**
   * The edge cost of the plans (section 7), plan validation, not scheduling: at
   * anira_handler_prepare a plan with a slot whose edge_class is above worst_allowed is
   * not eligible (an ANIRA_EDGE_UNKNOWN edge is above every class of the scale, so any
   * limit refuses it; with no limit nothing is checked): it is dropped from the plans,
   * under the default candidate set and named candidates alike, with an Info record of
   * the group anira.capi naming each such slot, its class, who moves its bytes and why;
   * the report and the plan indices hold the eligible plans alone. The session is then
   * made again over the remaining plans while the first still holds their loaded models,
   * so no model loads twice; an exclusive session's own executor is made, and warmed up,
   * a second time. The edge is the plan engine's (anira_plan_slot.edge_class), known once
   * its model has loaded.
   *
   * @param contract Either contract kind.
   * @param worst_allowed The worst class a plan may take for any of its slots, a limit of
   *   the cost scale or none: ANIRA_EDGE_DEDICATED_TRANSFER admits every known edge,
   *   ANIRA_EDGE_UNIFIED_TRANSFER crossings between the CPU and a device within unified
   *   memory only (no bus), ANIRA_EDGE_COPY no crossing between domains,
   *   ANIRA_EDGE_ZERO_COPY no copy at all; under each of them an ANIRA_EDGE_UNKNOWN edge is
   *   refused. ANIRA_EDGE_UNKNOWN, the default, is no limit: every edge allowed, even
   *   unknown ones.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract or a value
   *   anira_edge_class does not name. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_set_edge_cost(contract: number, worst_allowed: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_contract_set_edge_cost(contract, worst_allowed),
      'anira_contract_set_edge_cost'
    )
  }

  /**
   * The handler's scheduling class and its value (anira_scheduling), common to both
   * contract kinds like anira_contract_set_edge_cost: the order in which the inference
   * threads take the chunks of the handlers of the process. Within one REALTIME priority
   * a chunk's deadline orders it; a Hard chunk's is when the driver thread will collect
   * it (docs/sphinx/latency.rst, "A chunk's deadline"). Two Hard handlers may differ: a
   * main effect at 80, a meter at 60. The numbers order anira's own run list and never
   * reach the kernel; the threads' OS priority is the context's thread policy
   * (anira_context_config_set_realtime_thread_policy). AUTO resolves once, at
   * anira_handler_prepare, from the contract alone (Hard: REALTIME 80), and the prepare's
   * Info record and anira_handler_get_scheduling name the pair it runs with. In a
   * contract file the key is a top-level "scheduling": {"policy": "realtime", "priority":
   * 80}, {"policy": "normal", "nice": 0} or {"policy": "auto"}; without the key, AUTO. A
   * refusal leaves the pair as it was. The run list orders by them: of the handlers whose
   * next chunk may start now, an inference thread takes the highest priority's first,
   * within one priority the chunk due first, and handlers equal in both in turn, so under
   * overload a higher-priority handler goes first and a hop-64 handler's chunks that are
   * due first are taken before a hop-4096 handler's pushed earlier; a running chunk is
   * never interrupted.
   *
   * @param contract Either contract kind.
   * @param policy ANIRA_SCHEDULING_AUTO (the default), ANIRA_SCHEDULING_REALTIME or
   *   ANIRA_SCHEDULING_NORMAL (an Async contract's only).
   * @param value Under REALTIME the priority, 1 to 99; under NORMAL the nice value, -20
   *   to 19; under AUTO 0.
   * @returns ANIRA_OK; ANIRA_ERROR_CONFIG for ANIRA_SCHEDULING_NORMAL on a Hard contract
   *   (a Hard handler is always REALTIME); ANIRA_ERROR_INVALID_ARGUMENT for a NULL
   *   contract, a policy anira_scheduling does not name, or a value outside the policy's
   *   range (a priority outside 1 to 99, a nice value outside -20 to 19, anything but 0
   *   under AUTO). A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_set_scheduling(contract: number, policy: number, value: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_contract_set_scheduling(contract, policy, value),
      'anira_contract_set_scheduling'
    )
  }

  /**
   * The host-end domain of one tensor, common to both contract kinds like
   * anira_contract_set_edge_cost: the domain anira allocates the ring, the model tensor
   * and the Static store of the slot in, and the domain all four phases of a processor,
   * the feed and the capture work in; for a State input it overrides the domain of the
   * pair's two buffers, which is the backend's domain of the plans that run the pair
   * otherwise (host memory for every backend of this pre-release), the domain the bound
   * State descriptors report; the planner joins it to the backend's domain per slot with
   * the edge of the registry's rows (anira_plan_slot.from_domain / to_domain / edge_class
   * / recipe). A tensor declared in the backend's own domain has no edge to cross. The
   * ring, the model tensor and the tensors the context accessors fill share the declared
   * domain, readable from the domain field of any tensor an accessor fills or from the
   * plan row. Set per tensor by canonical name, resolved at anira_handler_prepare: a name
   * that matches no tensor is ANIRA_ERROR_CONFIG there, and in this pre-release any
   * domain but ANIRA_DOMAIN_HOST is ANIRA_ERROR_NOT_SUPPORTED there, naming the tensor
   * (the declaration is data; anira's runtime allocates in host memory only). In a
   * contract file the key is a top-level "host_domains": {"<name>": "<domain word>"}, the
   * words the lower-case suffixes of anira_domain ("host", "host_pinned", "cuda", ...).
   *
   * @param contract Either contract kind.
   * @param canonical The tensor's canonical name (the one its spec was created with): any
   *   tensor of either side, Streamed, Buffer, Static and State alike.
   * @param domain The domain of the tensor's host end; ANIRA_DOMAIN_HOST for every tensor
   *   that was never set.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract, a NULL or empty
   *   name, or a domain that is no anira_domain value. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_contract_set_host_domain(
    contract: number,
    canonical: string,
    domain: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const canonical_ = canonical === null ? 0 : m.stringToUTF8OnStack(canonical)
      return checkStatus(
        m,
        m._anira_contract_set_host_domain(contract, canonical_, domain),
        'anira_contract_set_host_domain'
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Sets an extension on the contract (section 1b); v3.0.0 registers none for this host.
   *
   * @param contract Either contract kind.
   * @param ext The payload; deep-copied through the registry row.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL or short header;
   *   ANIRA_ERROR_EXTENSION_VERSION for a known kind at an unregistered version. A failed
   *   status throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_contract_set_ext(contract: number, ext: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_contract_set_ext(contract, ext, err),
        'anira_contract_set_ext',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The JSON twin of anira_contract_set_ext.
   *
   * @param contract Either contract kind.
   * @param kind The extension kind.
   * @param utf8 The extension object as JSON text.
   * @returns As anira_tensor_spec_set_ext_json. A failed status throws an AniraError with
   *   the entry's message.
   * Thread: [main-thread]
   */
  anira_contract_set_ext_json(contract: number, kind: string, utf8: string): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const kind_ = kind === null ? 0 : m.stringToUTF8OnStack(kind)
      const utf8_ = utf8 === null ? 0 : m.stringToUTF8OnStack(utf8)
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_contract_set_ext_json(
          contract,
          kind_,
          utf8_,
          utf8 === null ? 0 : m.lengthBytesUTF8(utf8),
          err
        ),
        'anira_contract_set_ext_json',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Whether the contract is Hard or Async.
   *
   * @param contract The contract.
   * @returns ANIRA_CONTRACT_HARD or ANIRA_CONTRACT_ASYNC.
   * Thread: [main-thread]
   */
  anira_contract_get_kind(contract: number): number {
    const m = this.module
    return m._anira_contract_get_kind(contract) >>> 0
  }

  /**
   * Destroys a contract; NULL-safe.
   *
   * @param contract The contract, or NULL.
   * Thread: [main-thread]
   */
  anira_contract_destroy(contract: number): void {
    const m = this.module
    m._anira_contract_destroy(contract)
  }

  /**
   * Creates a context config with the defaults: ANIRA_THREADS_AUTO realtime and normal
   * threads, each group waiting for work by the platform's default (BLOCKING natively,
   * SPIN_BACKOFF on WebAssembly), log level WARNING, the drain thread every 10 ms, a
   * 512-record queue, no sink, no device blocks.
   *
   * @returns What the entry writes to out. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_context_config_create(): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_context_config_create(out_, err),
        'anira_context_config_create',
        err
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The realtime threads (named "anira-realtime"): the thread group that runs REALTIME
   * work, every Hard handler's, at the real-time OS class (SCHED_FIFO where the system
   * grants it, Apple's time-constraint policy, Windows' TIME_CRITICAL). The group starts
   * at the first prepare of a handler whose work it runs and stops with the last session
   * (on WebAssembly a group with threads of its own starts with the first context that
   * asks for them and lives while a context does); each group's size is the largest count
   * among the live contexts: a prepare grows the group to its context's count, and no
   * running group shrinks. anira_context_create refuses both groups ANIRA_THREADS_SHARED
   * (ANIRA_ERROR_CONFIG).
   *
   * @param config The config.
   * @param count The realtime threads anira starts: a count, ANIRA_THREADS_AUTO (the
   *   default: half the hardware threads, at least one), 0 (none: the host's threads that
   *   serve REALTIME work are the ones there are) or ANIRA_THREADS_SHARED (none of its own:
   *   REALTIME work runs on the normal threads).
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config. A failed status
   *   throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_realtime_threads(config: number, count: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_realtime_threads(config, count),
      'anira_context_config_set_realtime_threads'
    )
  }

  /**
   * How an idle realtime thread waits for work, anira's and a host thread's that serves
   * REALTIME work (anira_inference_thread_create), and a NORMAL host thread's under a
   * normal ANIRA_THREADS_SHARED. The strategy is the inference threads' alone: how the
   * driver thread waits for a result is the Hard contract's driver_wait
   * (anira_contract_hard_set_driver_wait). A Hard latency counts its worst pickup once
   * per call (anira_plan_info.pickup_margin_ms). On WebAssembly BLOCKING becomes
   * SPIN_BACKOFF, with a Warning (an idle Wasm Worker parks on the core's wake word all
   * the same). anira_context_create refuses it on a realtime group set to
   * ANIRA_THREADS_SHARED (ANIRA_ERROR_CONFIG): no thread of its own waits.
   *
   * @param config The config.
   * @param wait BLOCKING (the default natively; a call that pushes chunks to the run list
   *   wakes the threads asleep on the group's semaphore once, a system call on the driver
   *   thread while a thread sleeps there) or SPIN_BACKOFF (the default on WebAssembly; a
   *   push signals nothing).
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config or an unknown
   *   wait strategy. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_realtime_idle_wait(config: number, wait: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_realtime_idle_wait(config, wait),
      'anira_context_config_set_realtime_idle_wait'
    )
  }

  /**
   * The normal threads (named "anira-normal"): the thread group that runs NORMAL work
   * (the Async contract's background jobs) at the normal OS class, so that the kernel
   * sets them aside whenever a realtime thread needs the core. The group starts at the
   * first prepare of a handler whose work it runs, so a host of Hard handlers never has
   * normal threads, unless the realtime group is ANIRA_THREADS_SHARED (its work then runs
   * here); on WebAssembly a count above 0 starts it with the context, as the realtime
   * group starts there; it grows as the realtime group does and never shrinks while it
   * runs. anira_context_create refuses both groups ANIRA_THREADS_SHARED
   * (ANIRA_ERROR_CONFIG).
   *
   * @param config The config.
   * @param count The normal threads anira starts: a count, ANIRA_THREADS_AUTO (the
   *   default: half the hardware threads natively, at least one; ANIRA_THREADS_SHARED on
   *   WebAssembly), 0 (none: the host's threads that serve NORMAL work are the ones there
   *   are) or ANIRA_THREADS_SHARED (none of its own: NORMAL work runs on the realtime
   *   threads).
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config. A failed status
   *   throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_normal_threads(config: number, count: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_normal_threads(config, count),
      'anira_context_config_set_normal_threads'
    )
  }

  /**
   * How an idle normal thread waits for work, anira's and a host thread's that serves
   * NORMAL work alone (anira_inference_thread_create), and under a realtime
   * ANIRA_THREADS_SHARED every host thread's, since the normal threads then run the
   * REALTIME work. Its own setting beside the realtime threads', since a submit may run
   * on an audio thread: a host that keeps that thread out of the kernel chooses
   * SPIN_BACKOFF for both groups. On WebAssembly BLOCKING becomes SPIN_BACKOFF, with a
   * Warning. anira_context_create refuses it on a normal group set to
   * ANIRA_THREADS_SHARED (ANIRA_ERROR_CONFIG): no thread of its own waits. Under the
   * normal threads' ANIRA_THREADS_AUTO on WebAssembly, SHARED there, it is accepted and
   * without effect, so one context file serves both targets.
   *
   * @param config The config.
   * @param wait BLOCKING (the default natively; a submit that finds a normal thread
   *   asleep wakes it with a system call on the submitting thread) or SPIN_BACKOFF (the
   *   default on WebAssembly; a submit signals nothing).
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config or an unknown
   *   wait strategy. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_normal_idle_wait(config: number, wait: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_normal_idle_wait(config, wait),
      'anira_context_config_set_normal_idle_wait'
    )
  }

  /**
   * The realtime threads' OS policy (anira_thread_policy), by default REALTIME:
   * SCHED_FIFO 4 on Linux and Android (below JACK2's clients at 5, above every thread
   * that is not real-time; where the user has no rtprio rights, VERY_HIGH at nice -10
   * with a Warning), Apple's time-constraint policy at 7.5 ms within 15 ms, Windows'
   * TIME_CRITICAL. No SCHED_FIFO priority serves a host whose audio thread is SCHED_OTHER
   * (a JUCE standalone on ALSA): a level below REALTIME, or the realtime threads
   * ANIRA_THREADS_SHARED, suits it (the troubleshooting page's ordering rule). The setter
   * checks nothing but the record's size: anira_context_create refuses what
   * anira_thread_policy says.
   *
   * @param config The config.
   * @param policy The policy, read within its struct_size and copied; NULL unsets it
   *   (every field AUTO, and nothing set for a SHARED group to refuse).
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config or a struct_size
   *   below the record's fields. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_realtime_thread_policy(
    config: number,
    policy: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_realtime_thread_policy(config, policy),
      'anira_context_config_set_realtime_thread_policy'
    )
  }

  /**
   * The normal threads' OS policy (anira_thread_policy), by default NORMAL: SCHED_OTHER
   * at nice 0, the default QoS class, Windows' NORMAL. Its level stays below the realtime
   * threads' (anira_context_create refuses it otherwise). Accepted and without effect
   * where the normal threads are SHARED by their ANIRA_THREADS_AUTO (WebAssembly);
   * refused for a normal group set to ANIRA_THREADS_SHARED, as its idle wait is.
   *
   * @param config The config.
   * @param policy The policy, read within its struct_size and copied; NULL unsets it
   *   (every field AUTO, and nothing set for a SHARED group to refuse).
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config or a struct_size
   *   below the record's fields. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_normal_thread_policy(config: number, policy: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_normal_thread_policy(config, policy),
      'anira_context_config_set_normal_thread_policy'
    )
  }

  /**
   * The runtime log level.
   *
   * @param config The config.
   * @param level Default WARNING; the most verbose request across contexts wins.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an unknown level. A failed
   *   status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_log_level(config: number, level: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_log_level(config, level),
      'anira_context_config_set_log_level'
    )
  }

  /**
   * Who drains the real-time log queue and how often.
   *
   * @param config The config.
   * @param drain THREAD (default) or MANUAL (anira_drain_log).
   * @param interval_ms Drain-thread period in milliseconds; 0 keeps the default of 10.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an unknown drain. A failed
   *   status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_log_drain(
    config: number,
    drain: number,
    interval_ms: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_log_drain(config, drain, interval_ms),
      'anira_context_config_set_log_drain'
    )
  }

  /**
   * The real-time log queue's capacity.
   *
   * @param config The config.
   * @param capacity Records; clamped to [64, 65536]; fixed for the life of the core.
   * @returns ANIRA_OK. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_log_queue_capacity(config: number, capacity: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_log_queue_capacity(config, capacity),
      'anira_context_config_set_log_queue_capacity'
    )
  }

  /**
   * Log flags, e.g. ANIRA_LOG_FLAG_DISABLE_PLATFORM_SINK.
   *
   * @param config The config.
   * @param flags ANIRA_LOG_FLAG_* bits.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an unknown bit. A failed
   *   status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_log_flags(config: number, flags: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_log_flags(config, flags),
      'anira_context_config_set_log_flags'
    )
  }

  /**
   * The context's log sink, on every target: on WebAssembly a C sink compiled into the
   * module receives the records like any other, and anira_em_set_log_hook
   * (anira/anira_em.h) adds the JavaScript hook beside it.
   *
   * @param config The config.
   * @param callback The sink, or NULL for none.
   * @param user_data Passed to callback.
   * @returns ANIRA_OK. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_log_sink(
    config: number,
    callback: number,
    user_data: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_log_sink(config, callback, user_data),
      'anira_context_config_set_log_sink'
    )
  }

  /**
   * The C one-shot convenience equal to the five scalar log setters.
   *
   * @param config The config.
   * @param desc The log block; read within min(struct_size, sizeof(anira_log_desc)).
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL or short descriptor;
   *   ANIRA_ERROR_ABI_VERSION when desc->abi_version fails anira_check_abi. A failed status
   *   throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_log(config: number, desc: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_log(config, desc),
      'anira_context_config_set_log'
    )
  }

  /**
   * Declares the CUDA device block; presence is the user's declaration, no implicit
   * probing.
   *
   * @param config The config.
   * @param desc The block, or NULL = domain unavailable, edges pruned.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a short descriptor. A failed
   *   status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_cuda(config: number, desc: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_cuda(config, desc),
      'anira_context_config_set_cuda'
    )
  }

  /**
   * Declares the OpenGL device block.
   *
   * @param config The config.
   * @param desc The block, or NULL.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a short descriptor. A failed
   *   status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_gl(config: number, desc: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_gl(config, desc),
      'anira_context_config_set_gl'
    )
  }

  /**
   * Declares the Vulkan device block.
   *
   * @param config The config.
   * @param desc The block, or NULL.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a short descriptor. A failed
   *   status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_vulkan(config: number, desc: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_vulkan(config, desc),
      'anira_context_config_set_vulkan'
    )
  }

  /**
   * Declares the Metal device block.
   *
   * @param config The config.
   * @param desc The block, or NULL.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a short descriptor. A failed
   *   status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_metal(config: number, desc: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_metal(config, desc),
      'anira_context_config_set_metal'
    )
  }

  /**
   * Declares the Direct3D 12 device block.
   *
   * @param config The config.
   * @param desc The block, or NULL.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a short descriptor. A failed
   *   status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_d3d12(config: number, desc: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_d3d12(config, desc),
      'anira_context_config_set_d3d12'
    )
  }

  /**
   * Declares the WebGPU device block (native Dawn); ANIRA_ERROR_NOT_SUPPORTED under
   * Emscripten in 3.0.
   *
   * @param config The config.
   * @param desc The block, or NULL.
   * @returns ANIRA_OK, ANIRA_ERROR_NOT_SUPPORTED, or ANIRA_ERROR_INVALID_ARGUMENT for a
   *   short descriptor. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_set_webgpu(config: number, desc: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_set_webgpu(config, desc),
      'anira_context_config_set_webgpu'
    )
  }

  /**
   * Sets an extension on the context config (section 1b).
   *
   * @param config The config.
   * @param ext The payload; deep-copied through the registry row.
   * @returns As anira_tensor_spec_set_ext. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_context_config_set_ext(config: number, ext: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_context_config_set_ext(config, ext, err),
        'anira_context_config_set_ext',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The JSON twin of anira_context_config_set_ext.
   *
   * @param config The config.
   * @param kind The extension kind.
   * @param utf8 The extension object as JSON text.
   * @returns As anira_tensor_spec_set_ext_json. A failed status throws an AniraError with
   *   the entry's message.
   * Thread: [main-thread]
   */
  anira_context_config_set_ext_json(config: number, kind: string, utf8: string): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const kind_ = kind === null ? 0 : m.stringToUTF8OnStack(kind)
      const utf8_ = utf8 === null ? 0 : m.stringToUTF8OnStack(utf8)
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_context_config_set_ext_json(
          config,
          kind_,
          utf8_,
          utf8 === null ? 0 : m.lengthBytesUTF8(utf8),
          err
        ),
        'anira_context_config_set_ext_json',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Destroys a context config; NULL-safe.
   *
   * @param config The config, or NULL.
   * Thread: [main-thread]
   */
  anira_context_config_destroy(config: number): void {
    const m = this.module
    m._anira_context_config_destroy(config)
  }

  /**
   * Creates an empty model config: no models, no tensors, default engine NONE (= plan 0,
   * the first plan of the table), STATELESS, max_instances ANIRA_INSTANCES_AUTO, anchor =
   * the first Streamed input.
   *
   * @returns What the entry writes to out. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_model_config_create(): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_model_config_create(out_, err),
        'anira_model_config_create',
        err
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Appends a model entry that loads from a file, for the engine the pair names (the pair
   * rule of anira_engine). Whether a built-in engine is in this build is decided at
   * anira_handler_create (an entry of an engine the build lacks is skipped when the
   * candidates leave it out, refused when they name it), so a config can name every
   * engine a deployment might have. A custom engine is named by the id
   * anira_custom_engine_create gave it; the entry and the engine's addition to the
   * pipeline (anira_pipeline_add_engine) may come in either order, and an id no engine of
   * the pipeline has is ANIRA_ERROR_NOT_SUPPORTED at anira_handler_create, naming the id.
   *
   * @param config The config.
   * @param engine A built-in engine, or ANIRA_ENGINE_CUSTOM for a custom engine (not
   *   NONE).
   * @param engine_id The custom engine's reverse-URI id (must contain a '.'), copied,
   *   beside ANIRA_ENGINE_CUSTOM; NULL beside a built-in engine.
   * @param utf8_path Model file path, UTF-8, copied; NULL for an entry without a source,
   *   which anira_handler_create admits for a custom engine that declares
   *   ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL alone (the JSON form: an entry without "path").
   * @returns What the entry writes to out_index. A failed status throws an AniraError
   *   with the entry's message.
   * Thread: [main-thread]
   */
  anira_model_config_add_model_path(
    config: number,
    engine: number,
    engine_id: string | null,
    utf8_path: string | null
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const engine_id_ = engine_id === null ? 0 : m.stringToUTF8OnStack(engine_id)
      const utf8_path_ = utf8_path === null ? 0 : m.stringToUTF8OnStack(utf8_path)
      const out_index_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_model_config_add_model_path(
          config,
          engine,
          engine_id_,
          utf8_path_,
          out_index_,
          err
        ),
        'anira_model_config_add_model_path',
        err
      )
      return heap(m).HEAPU32[out_index_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Appends a model entry that loads from memory, for the engine the pair names (as
   * anira_model_config_add_model_path).
   *
   * @param config The config.
   * @param engine A built-in engine, or ANIRA_ENGINE_CUSTOM for a custom engine (not
   *   NONE).
   * @param engine_id The custom engine's reverse-URI id, copied, beside
   *   ANIRA_ENGINE_CUSTOM; NULL beside a built-in engine.
   * @param bytes The model bytes.
   * @param size Their size; > 0.
   * @param ownership COPY, or BORROW (the plugin default for embedded blobs).
   * @param release Optional release callback for BORROW; fires once when the last carrier
   *   dies.
   * @param ctx Passed to release.
   * @returns What the entry writes to out_index. A failed status throws an AniraError
   *   with the entry's message.
   * Thread: [main-thread]
   */
  anira_model_config_add_model_bytes(
    config: number,
    engine: number,
    engine_id: string | null,
    bytes: number,
    size: number,
    ownership: number,
    release: number,
    ctx: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const engine_id_ = engine_id === null ? 0 : m.stringToUTF8OnStack(engine_id)
      const out_index_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_model_config_add_model_bytes(
          config,
          engine,
          engine_id_,
          bytes,
          size,
          ownership,
          release,
          ctx,
          out_index_,
          err
        ),
        'anira_model_config_add_model_bytes',
        err
      )
      return heap(m).HEAPU32[out_index_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Replaces an entry's source with bytes, e.g. to patch a path entry a JSON file
   * produced; the path is kept for anira_model_config_to_json, model_path() then returns
   * NULL.
   *
   * @param config The config.
   * @param model_index An existing entry.
   * @param bytes The model bytes.
   * @param size Their size; > 0.
   * @param ownership COPY or BORROW.
   * @param release Optional release callback for BORROW.
   * @param ctx Passed to release.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an index out of range, NULL
   *   bytes, a zero size or an unknown ownership. A failed status throws an AniraError with
   *   the entry's message.
   * Thread: [main-thread]
   */
  anira_model_config_set_model_bytes(
    config: number,
    model_index: number,
    bytes: number,
    size: number,
    ownership: number,
    release: number,
    ctx: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_model_config_set_model_bytes(
          config,
          model_index,
          bytes,
          size,
          ownership,
          release,
          ctx,
          err
        ),
        'anira_model_config_set_model_bytes',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The number of model entries.
   *
   * @param config The config.
   * @returns The count; 0 for NULL.
   * Thread: [main-thread]
   */
  anira_model_config_model_count(config: number): number {
    const m = this.module
    return m._anira_model_config_model_count(config) >>> 0
  }

  /**
   * The entry's engine as the pair (anira_engine's pair rule). A status getter of the
   * read-back: its out-parameters are written on ANIRA_OK only; the id out-parameter may
   * be NULL when the caller wants the value alone, and the id comes back NULL unless the
   * value is CUSTOM (the pair rule).
   *
   * @param config The config.
   * @param model_index An entry.
   * @returns What the entry writes to engine, engine_id. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_model_config_model_engine(
    config: number,
    model_index: number
  ): { engine: number; engine_id: string | null } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const engine_ = stackSlot(m)
      const engine_id_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_model_config_model_engine(config, model_index, engine_, engine_id_),
        'anira_model_config_model_engine'
      )
      return {
        engine: heap(m).HEAPU32[engine_ >>> 2],
        engine_id: readCString(m, heap(m).HEAPU32[engine_id_ >>> 2]),
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Pins the entry to a provider: its file is built for one (an ExecuTorch export lowered
   * for a provider (an ExecuTorch delegate), an ONNX Runtime .ort compiled for an
   * execution provider), so only a candidate naming that provider runs it, and a
   * candidate naming it picks this entry. An entry without a pin is neutral: it runs on
   * any provider of its engine, the candidate deciding. Two entries of one engine may
   * coexist when their pins differ. JSON: the entry's "provider" key beside its "engine",
   * "coreml" or "cpu" (the enum's spellings) or "com.example.npu" (a custom name); no key
   * is a neutral entry, and the words "default" and "none" are refused.
   *
   * @param config The config.
   * @param model_index An entry.
   * @param provider A provider of the enum, or ANIRA_PROVIDER_CUSTOM with a provider_id
   *   for a custom one; ANIRA_PROVIDER_NONE (with a NULL provider_id) unpins the entry;
   *   ANIRA_PROVIDER_CPU pins it to the CPU path.
   * @param provider_id A custom provider's name in the engine's vocabulary (the runtime's
   *   own name for a built-in engine, an entry of a custom engine's providers list),
   *   copied, beside ANIRA_PROVIDER_CUSTOM; NULL beside a provider of the enum.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config, an index out of
   *   range, an unknown provider value, or a pair against the pair rule of anira_provider
   *   (a provider_id beside a provider other than ANIRA_PROVIDER_CUSTOM, CUSTOM without a
   *   provider_id or with an empty one). A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_model_config_set_model_provider(
    config: number,
    model_index: number,
    provider: number,
    provider_id: string | null
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const provider_id_ = provider_id === null ? 0 : m.stringToUTF8OnStack(provider_id)
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_model_config_set_model_provider(
          config,
          model_index,
          provider,
          provider_id_,
          err
        ),
        'anira_model_config_set_model_provider',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The provider the entry is pinned to, as the pair (anira_provider's pair rule). A
   * status getter of the read-back: its out-parameters are written on ANIRA_OK only; the
   * id out-parameter may be NULL when the caller wants the value alone, and the id comes
   * back NULL unless the value is CUSTOM (the pair rule).
   *
   * @param config The config.
   * @param model_index An entry.
   * @returns What the entry writes to provider, provider_id. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_model_config_model_provider(
    config: number,
    model_index: number
  ): { provider: number; provider_id: string | null } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const provider_ = stackSlot(m)
      const provider_id_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_model_config_model_provider(
          config,
          model_index,
          provider_,
          provider_id_
        ),
        'anira_model_config_model_provider'
      )
      return {
        provider: heap(m).HEAPU32[provider_ >>> 2],
        provider_id: readCString(m, heap(m).HEAPU32[provider_id_ >>> 2]),
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The entry's model path.
   *
   * @param config The config.
   * @param model_index An entry.
   * @returns Object-owned; NULL for a NULL config, an index out of range, a bytes entry
   *   and an entry without a source (anira_model_config_add_model_path with a NULL path: a
   *   custom engine's entry that names no model file).
   * Thread: [main-thread]
   */
  anira_model_config_model_path(config: number, model_index: number): string | null {
    const m = this.module
    return readCString(m, m._anira_model_config_model_path(config, model_index))
  }

  /**
   * The entry's model bytes.
   *
   * @param config The config.
   * @param model_index An entry.
   * @returns What the entry writes to bytes, size. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_model_config_model_bytes(
    config: number,
    model_index: number
  ): { bytes: number; size: number } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const bytes_ = stackSlot(m)
      const size_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_model_config_model_bytes(config, model_index, bytes_, size_),
        'anira_model_config_model_bytes'
      )
      return {
        bytes: heap(m).HEAPU32[bytes_ >>> 2],
        size: heap(m).HEAPU32[size_ >>> 2],
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Records what this entry's file calls the tensor you named canonical, and switches
   * that tensor of this entry from positional binding (input slot i to the file's input
   * i, the slot order being the add_input/add_output order; ONNX Runtime's session order,
   * on TFLite and LiteRT the key order of the model's first signature, its names sorted,
   * and on TFLite the interpreter's order for a file without signatures) to binding by
   * that name. An entry without a record for a tensor binds it positionally. A name the
   * engine cannot resolve fails prepare with ANIRA_ERROR_CONFIG naming what the file has;
   * a name on a side the engine binds only by position is ANIRA_ERROR_NOT_SUPPORTED at
   * anira_handler_create and at prepare (drop the name, keep the layout). Together with
   * anira_model_config_set_tensor_layout this is the per-entry tensor record, the JSON
   * file's models[].tensors.
   *
   * @param config The config.
   * @param model_index An entry.
   * @param canonical Your canonical name of the tensor (the spec's name); the spec may be
   *   added later, the name is resolved at prepare.
   * @param export_name The export's name for that tensor, copied: ONNX Runtime the
   *   graph's input or output name; TFLite and LiteRT the signature key ("args_0",
   *   "output_0"), or the tensor name for a file without signatures; LibTorch the method's
   *   argument name (inputs only); ExecuTorch the tensor name when the export carries one.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an index out of range or a
   *   NULL or empty name. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_model_config_set_tensor_name(
    config: number,
    model_index: number,
    canonical: string,
    export_name: string
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const canonical_ = canonical === null ? 0 : m.stringToUTF8OnStack(canonical)
      const export_name_ = export_name === null ? 0 : m.stringToUTF8OnStack(export_name)
      return checkStatus(
        m,
        m._anira_model_config_set_tensor_name(
          config,
          model_index,
          canonical_,
          export_name_
        ),
        'anira_model_config_set_tensor_name'
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The axis order in which this entry's file holds the tensor you named canonical, when
   * it differs from the spec's (a TensorFlow export holding batch, time, channel where
   * the spec says batch, channel, time is {0, 2, 1}). A spec axis left out must have
   * extent 1. A layout that moves only axes of extent 1 is a view: the same bytes with
   * other dims, at no cost. One that moves an axis of another extent is a transpose,
   * refused at prepare in this pre-release with ANIRA_ERROR_NOT_SUPPORTED. Agreement with
   * the spec's rank and extents is checked at prepare, and against the file where the
   * engine reports its dims.
   *
   * @param config The config.
   * @param model_index An entry.
   * @param canonical Your canonical name of the tensor (the spec's name); resolved at
   *   prepare.
   * @param axes ndim entries, copied: axes[k] is the spec axis (an index into
   *   anira_tensor_spec_set_axis's order, each at most once) that this entry's file holds
   *   at position k, or ANIRA_AXIS_INSERT for an axis of extent 1 the file has and the spec
   *   does not. NULL with ndim 0 clears.
   * @param ndim 1..ANIRA_MAX_RANK, or 0 to clear.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an index out of range, a NULL
   *   or empty canonical, ndim > ANIRA_MAX_RANK, NULL axes with ndim > 0, a spec axis index
   *   >= ANIRA_MAX_RANK that is not ANIRA_AXIS_INSERT, or a spec axis listed twice. A
   *   failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_model_config_set_tensor_layout(
    config: number,
    model_index: number,
    canonical: string,
    axes: number,
    ndim: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const canonical_ = canonical === null ? 0 : m.stringToUTF8OnStack(canonical)
      return checkStatus(
        m,
        m._anira_model_config_set_tensor_layout(
          config,
          model_index,
          canonical_,
          axes,
          ndim
        ),
        'anira_model_config_set_tensor_layout'
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Sets an extension on one model entry (host "model"), e.g. anira_ext_entry.
   *
   * @param config The config.
   * @param model_index An entry.
   * @param ext The payload; deep-copied through the registry row.
   * @returns As anira_tensor_spec_set_ext, plus ANIRA_ERROR_INVALID_ARGUMENT for an index
   *   out of range. A failed status throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_model_config_set_model_ext(
    config: number,
    model_index: number,
    ext: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_model_config_set_model_ext(config, model_index, ext, err),
        'anira_model_config_set_model_ext',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The JSON twin of anira_model_config_set_model_ext.
   *
   * @param config The config.
   * @param model_index An entry.
   * @param kind The extension kind.
   * @param utf8 The extension object as JSON text.
   * @returns As anira_tensor_spec_set_ext_json, plus ANIRA_ERROR_INVALID_ARGUMENT for an
   *   index out of range. A failed status throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_model_config_set_model_ext_json(
    config: number,
    model_index: number,
    kind: string,
    utf8: string
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const kind_ = kind === null ? 0 : m.stringToUTF8OnStack(kind)
      const utf8_ = utf8 === null ? 0 : m.stringToUTF8OnStack(utf8)
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_model_config_set_model_ext_json(
          config,
          model_index,
          kind_,
          utf8_,
          utf8 === null ? 0 : m.lengthBytesUTF8(utf8),
          err
        ),
        'anira_model_config_set_model_ext_json',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Appends an input tensor spec (copied; the caller keeps ownership of spec). The order
   * of the add_input calls is the slot order an entry without a name record binds
   * positionally.
   *
   * @param config The config.
   * @param spec The spec; copied.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL spec or a spec whose
   *   canonical name an input or output of this config already has. A failed status throws
   *   an AniraError.
   * Thread: [main-thread]
   */
  anira_model_config_add_input(config: number, spec: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_model_config_add_input(config, spec),
      'anira_model_config_add_input'
    )
  }

  /**
   * Appends an output tensor spec (copied). The order of the add_output calls is the slot
   * order an entry without a name record binds positionally.
   *
   * @param config The config.
   * @param spec The spec; copied.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL spec or a spec whose
   *   canonical name an input or output of this config already has. A failed status throws
   *   an AniraError.
   * Thread: [main-thread]
   */
  anira_model_config_add_output(config: number, spec: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_model_config_add_output(config, spec),
      'anira_model_config_add_output'
    )
  }

  /**
   * The engine the handler starts on, the pair of anira_engine's pair rule: its first
   * plan in plan-table order, on the default provider when one is set
   * (anira_model_config_set_default_provider), so an engine with several plans (one entry
   * under several providers, or several entries) starts on the pinned provider. One rule
   * for both defaults (this one and anira_model_config_set_default_provider): what the
   * configuration alone decides is checked at anira_handler_create and at prepare,
   * ANIRA_ERROR_CONFIG for a default engine that names no model entry ("default_engine
   * 'x' names no model entry") and for a default provider no entry of the default engine
   * could run (every one pinned to another provider); whether a plan runs the default
   * here is the candidates' and the context's, and when none does the handler starts on
   * the default engine's first plan, else on plan 0, with one Warning at
   * anira_handler_prepare naming what was asked and the plan it starts on; never a
   * refusal. anira_handler_get_plan says which plan runs.
   *
   * @param config The config.
   * @param engine A built-in engine, ANIRA_ENGINE_CUSTOM for a custom engine, or
   *   ANIRA_ENGINE_NONE = plan 0, the first plan of the table (default).
   * @param engine_id The custom engine's reverse-URI id, copied, beside
   *   ANIRA_ENGINE_CUSTOM; NULL beside a built-in engine and NONE.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config, an unknown
   *   engine or a pair against the pair rule (an id beside a built-in engine or NONE,
   *   ANIRA_ENGINE_CUSTOM without an id or with an id without a '.'). A failed status
   *   throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_model_config_set_default_engine(
    config: number,
    engine: number,
    engine_id: string | null
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const engine_id_ = engine_id === null ? 0 : m.stringToUTF8OnStack(engine_id)
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_model_config_set_default_engine(config, engine, engine_id_, err),
        'anira_model_config_set_default_engine',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The provider the handler starts on, beside the default engine: the handler starts on
   * the first plan in plan-table order whose engine is the default engine (any engine
   * without one) and whose provider is this one, so a default engine with several plans
   * (one entry under several providers, or several entries) starts on the pinned provider
   * rather than on the first of its plans. The rule of
   * anira_model_config_set_default_engine holds for both defaults: ANIRA_ERROR_CONFIG at
   * anira_handler_create when every entry of the default engine (every entry without one)
   * is pinned to another provider ("default_provider 'x' runs no model entry ..."; a
   * neutral entry may run on it); when no plan runs on it here (not a candidate, not
   * usable here) the handler starts as without it, with the one Warning at
   * anira_handler_prepare.
   *
   * @param config The config.
   * @param provider A provider of the enum, or ANIRA_PROVIDER_CUSTOM beside a
   *   provider_id; ANIRA_PROVIDER_NONE (with a NULL provider_id) sets none (default).
   * @param provider_id A custom provider's name in the engine's own vocabulary
   *   (anira_provider), copied, beside ANIRA_PROVIDER_CUSTOM; NULL beside a provider of the
   *   enum.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config, a provider this
   *   header does not name, or a pair against the pair rule of anira_provider (a
   *   provider_id beside a provider other than ANIRA_PROVIDER_CUSTOM, CUSTOM without a
   *   provider_id or with an empty one). A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_model_config_set_default_provider(
    config: number,
    provider: number,
    provider_id: string | null
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const provider_id_ = provider_id === null ? 0 : m.stringToUTF8OnStack(provider_id)
      return checkStatus(
        m,
        m._anira_model_config_set_default_provider(config, provider, provider_id_),
        'anira_model_config_set_default_provider'
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Whether the model carries state across inferences (v2's session_exclusive_processor).
   *
   * @param config The config.
   * @param state STATELESS (default) or STATEFUL (session-exclusive, one inference at a
   *   time).
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an unknown state. A failed
   *   status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_model_config_set_state(config: number, state: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_model_config_set_state(config, state),
      'anira_model_config_set_state'
    )
  }

  /**
   * The ceiling within which the planner allocates pool instances (v2's
   * num_parallel_processors), and so the most inferences an Async handler of the model
   * runs at once (anira_contract_async_set_policy's parallel). Each instance is a full
   * copy of the model in memory; set 1 to keep one. A stateful model (or one with a
   * declared State pair) has no shared instance whatever it says: each of its handlers
   * runs on its own. The variants of one inference stage declare the same value, unless
   * their handler is exclusive (the form rule of anira_pipeline_add_inference).
   *
   * @param config The config.
   * @param max_instances Memory ceiling of loaded model instances; >= 1, or
   *   ANIRA_INSTANCES_AUTO (the default): the thread count of the group that runs the
   *   handler's work.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for 0. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_model_config_set_max_instances(config: number, max_instances: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_model_config_set_max_instances(config, max_instances),
      'anira_model_config_set_max_instances'
    )
  }

  /**
   * The anchor: the tensor whose Time axis is the model's clock. A Hard contract's host
   * blocks and host rate (host_block_min, host_block_max, host_rate) and an Async
   * contract's window_max (anira_contract_async_set_window_max) are counted in its
   * elements, and every other tensor's time ratio is stated against it (v2's HostConfig
   * reference stream). A Streamed tensor, or under an Async contract a Buffer tensor with
   * a Time axis (an encoder-decoder anchors its target; a Buffer output's Time extent
   * follows the anchor's by its ratio). Default: the first Streamed input, else, for a
   * model without one (a generator), the first Streamed output, else, for a model without
   * a Streamed tensor, the first Buffer input with a Time axis; a model with none of them
   * (an image model) has no anchor and runs under an Async contract alone. Resolved when
   * the model is validated (anira_handler_create, anira_handler_prepare): a name that is
   * no tensor of this config, a Static or State tensor, a Buffer tensor without a Time
   * axis or with a data-dependent one (ANIRA_DATA_DEPENDENT) fails with
   * ANIRA_ERROR_CONFIG. Under a Hard contract a Buffer anchor, like every Buffer spec, is
   * refused first with ANIRA_ERROR_NOT_SUPPORTED (ANIRA_ROLE_BUFFER), and a model without
   * a Streamed tensor is ANIRA_ERROR_CONFIG.
   *
   * @param config The config.
   * @param canonical Your canonical name of a Streamed tensor, or of a Buffer tensor with
   *   a Time axis, copied; NULL or empty restores the default.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config. A failed status
   *   throws an AniraError.
   * Thread: [main-thread]
   */
  anira_model_config_set_anchor(config: number, canonical: string | null): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const canonical_ = canonical === null ? 0 : m.stringToUTF8OnStack(canonical)
      return checkStatus(
        m,
        m._anira_model_config_set_anchor(config, canonical_),
        'anira_model_config_set_anchor'
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Sets an extension on the whole config (host "model_config").
   *
   * @param config The config.
   * @param ext The payload; deep-copied through the registry row.
   * @returns As anira_tensor_spec_set_ext. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_model_config_set_ext(config: number, ext: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_model_config_set_ext(config, ext, err),
        'anira_model_config_set_ext',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The JSON twin of anira_model_config_set_ext.
   *
   * @param config The config.
   * @param kind The extension kind.
   * @param utf8 The extension object as JSON text.
   * @returns As anira_tensor_spec_set_ext_json. A failed status throws an AniraError with
   *   the entry's message.
   * Thread: [main-thread]
   */
  anira_model_config_set_ext_json(config: number, kind: string, utf8: string): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const kind_ = kind === null ? 0 : m.stringToUTF8OnStack(kind)
      const utf8_ = utf8 === null ? 0 : m.stringToUTF8OnStack(utf8)
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_model_config_set_ext_json(
          config,
          kind_,
          utf8_,
          utf8 === null ? 0 : m.lengthBytesUTF8(utf8),
          err
        ),
        'anira_model_config_set_ext_json',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Destroys a model config; NULL-safe. Borrowed model bytes are released (their callback
   * fires) when the last carrier dies.
   *
   * @param config The config, or NULL.
   * Thread: [main-thread]
   */
  anira_model_config_destroy(config: number): void {
    const m = this.module
    m._anira_model_config_destroy(config)
  }

  /**
   * Creates job options with the defaults: no head trim, the tail flush unset (a NEW job
   * flushes, a CONTINUE job does not), ANIRA_PAD_REJECT for a job whose extent is no
   * legal window, ANIRA_JOB_STREAM_NEW, no wake (anira_job_options_set_on_end), no choice
   * of the job's own plan (the handler's selection). Build once, reuse across submits;
   * never mutate concurrently with a submit that reads it. A job's own variant or backend
   * is an extension on them that anira_handler_submit consumes itself
   * (anira_ext_job_variant, anira_ext_job_backend). An extension set on them
   * (anira_job_options_set_ext, _set_ext_json) that nothing consumes is no refusal of the
   * submit: the submit hands out the ticket, and the job ends ANIRA_TICKET_FAILED at its
   * start, without an inference, on the inference thread that would have run it
   * (anira_handler_ticket_error: ANIRA_ERROR_EXTENSION_UNCONSUMED); until then its ticket
   * is pending, as every job's is.
   *
   * @returns What the entry writes to out. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_job_options_create(): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_job_options_create(out_, err),
        'anira_job_options_create',
        err
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Per-output head trim of an Async job's outputs: a Streamed output's destination holds
   * its stream from the trim on (the job's stream position of the trim is the
   * destination's first element), for each output in its own elements; a trim on an
   * output of another role changes nothing. Without a tail flush
   * (anira_job_options_set_tail_flush) the destination's tail past what the job's windows
   * wrote is zeros, and anira_handler_submit refuses a trim past the job's stream
   * (ANIRA_ERROR_CONFIG: it would drop every element the job makes). A continued stream
   * (ANIRA_JOB_STREAM_CONTINUE) takes the trims of its first job alone; its later jobs'
   * trims change nothing. Default: no trim, the raw stream (the model's own latency as
   * leading elements).
   *
   * @param options The options.
   * @param count Number of trims: 0 for none, else one per output of the handler's model
   *   (anira_handler_submit refuses another count for a job with a Streamed tensor).
   * @param trims Elements to drop at the head of each output; -1 = that output's own
   *   latency (its spec's, anira_tensor_spec_set_latency: the output input-aligned).
   *   Copied.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL trims with count > 0,
   *   or a value below -1. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_job_options_set_head_trim(options: number, count: number, trims: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_job_options_set_head_trim(options, count, trims),
      'anira_job_options_set_head_trim'
    )
  }

  /**
   * ViewChunker reassembly semantics: whether the tail of a job is flushed through the
   * model. On, a job's stream runs past its end on zeros for as many elements of the
   * anchor as the largest head trim of a Streamed output with a destination takes
   * (anira_job_options_set_head_trim; by that output's time ratio, rounded up), so that
   * every trimmed destination is complete: with a trim of -1 the output input-aligned,
   * the model's latency flushed out. Off, the stream runs the job's own extent, and a
   * trimmed destination's tail past it is zeros. A trim of 0 (the default) flushes
   * nothing either way. Unset (the options' default), a NEW job flushes and a CONTINUE
   * job does not: a continued stream's last job asks for the flush, which runs the
   * stream's rest and the flush to their end, as a NEW job's windows run its stretch, and
   * ends the stream (anira_handler_submit).
   *
   * @param options The options.
   * @param tail_flush Unset by default: a NEW job flushes, a CONTINUE job does not.
   * @returns ANIRA_OK. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_job_options_set_tail_flush(options: number, tail_flush: boolean): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_job_options_set_tail_flush(options, tail_flush ? 1 : 0),
      'anira_job_options_set_tail_flush'
    )
  }

  /**
   * What happens to a job whose extent is no legal window, a submitted buffer shorter
   * than the window minimum or off the window quantum's grid
   * (anira_tensor_spec_set_window_quantum): ANIRA_PAD_REJECT (the default) refuses it at
   * submit, ANIRA_PAD_ZEROS pads it with zeros up to the next legal window (staged), its
   * outputs trimmed back by their ratios (anira_handler_submit refuses it,
   * ANIRA_ERROR_CONFIG, over a data-dependent output with a Time axis the job sets, which
   * the engine writes at the padded window). For a job of a model with a Streamed tensor
   * this option decides on the job's extent alone: a job whose extent fits the largest
   * legal anchor hop and is no legal hop itself is refused under ANIRA_PAD_REJECT and
   * runs under ANIRA_PAD_ZEROS; the tail flush's zeros never make a job of a legal extent
   * illegal (a stream that fits the largest window runs in one shot at the next legal hop
   * at or above it), and a fixed window, and the last window of a longer job, always run
   * the stream's zeros past its end.
   *
   * @param options The options.
   * @param policy REJECT (default) or ZEROS.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an unknown policy. A failed
   *   status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_job_options_set_pad(options: number, policy: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_job_options_set_pad(options, policy),
      'anira_job_options_set_pad'
    )
  }

  /**
   * Whether a job starts its handler's stream or continues it. A NEW job's declared state
   * starts from zeros (a stateful model's State pairs, its engine's own state, the
   * processor's reset before its inference); a CONTINUE job runs with the state the
   * stream's previous job left, the stream being the handler's jobs from its latest NEW
   * one on, in the order they start. A stateful model's jobs start one at a time in
   * submit order (the order of the handler's queue, which concurrent submits enter one at
   * a time), so a stream's state passes from job to job in that order; the choice is
   * taken when the job starts, so a job cancelled before it ran, or one that failed
   * before its inference (an extension nothing consumes), leaves the stream as it was.
   * Without declared state (a stateless model) the choice changes nothing. A prepare
   * starts the stream over. A CONTINUE job whose plan differs from its stream's previous
   * job's (a selection changed between their submits) carries the declared state; the new
   * plan's engine starts its own state over. A CONTINUE job of a model whose Streamed
   * anchor is an input carries the Streamed history as well, its windows spanning jobs
   * (anira_handler_submit: continued jobs); a NEW job, and a continued one that flushes
   * its tail, ends that history, so the next continued job's windows start with zeros
   * while its declared state carries on. anira_ticket_info.sequence counts a continued
   * stream's windows; a continued job that ends cancelled or failed loses its windows'
   * output while the stream goes on (its input the history of the windows behind it, the
   * declared state as the windows that ran left it), and the job of the stream behind it
   * reports anira_ticket_info.discontinuity.
   *
   * @param options The options.
   * @param stream ANIRA_JOB_STREAM_NEW (default) or ANIRA_JOB_STREAM_CONTINUE.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL options or an unknown
   *   value. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_job_options_set_stream(options: number, stream: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_job_options_set_stream(options, stream),
      'anira_job_options_set_stream'
    )
  }

  /**
   * Sets a per-job extension (host "job"): borrowed, not copied, because submit is
   * ANIRA_NONBLOCKING and copies what it needs into the job record; one slot per kind, a
   * second set of a kind replacing the first and the kind's JSON form
   * (anira_job_options_set_ext_json). The submit consumes two kinds itself, the job's own
   * variant and backend (anira_ext_job_variant, anira_ext_job_backend, version 1), and
   * resolves the job's plan from them; a pair without a plan is the one refusal of the
   * submit an extension causes (ANIRA_ERROR_NOT_FOUND, no ticket: no job could run it),
   * and a record of the two that cannot be read is ANIRA_ERROR_INVALID_ARGUMENT. For
   * every other kind, and the two at another version, the consumed-or-fail check runs at
   * submit and fails the job, not the handler: the submit succeeds, and the job ends
   * FAILED at its start, without an inference, on the thread that ends it
   * (anira_handler_ticket_error: ANIRA_ERROR_EXTENSION_UNCONSUMED).
   *
   * @param options The options.
   * @param ext The payload; BORROWED until every submit that reads the options has
   *   returned.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL or short header. A
   *   failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_job_options_set_ext(options: number, ext: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_job_options_set_ext(options, ext),
      'anira_job_options_set_ext'
    )
  }

  /**
   * The JSON twin every config handle carries; the parsed payload is owned by the
   * options. One slot per kind across both forms: a set replaces the kind's record set by
   * anira_job_options_set_ext. The JSON forms of the job's own variant and backend are
   * their records' (anira_ext_job_variant, anira_ext_job_backend).
   *
   * @param options The options.
   * @param kind The extension kind.
   * @param utf8 The extension object as JSON text.
   * @returns ANIRA_OK, ANIRA_ERROR_INVALID_ARGUMENT for a NULL kind or text,
   *   ANIRA_ERROR_JSON for malformed text, ANIRA_ERROR_EXTENSION_VERSION for a known kind
   *   at an unregistered version. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_job_options_set_ext_json(options: number, kind: string, utf8: string): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const kind_ = kind === null ? 0 : m.stringToUTF8OnStack(kind)
      const utf8_ = utf8 === null ? 0 : m.stringToUTF8OnStack(utf8)
      return checkStatus(
        m,
        m._anira_job_options_set_ext_json(
          options,
          kind_,
          utf8_,
          utf8 === null ? 0 : m.lengthBytesUTF8(utf8)
        ),
        'anira_job_options_set_ext_json'
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Destroys job options; NULL-safe.
   *
   * @param options The options, or NULL.
   * Thread: [main-thread]
   */
  anira_job_options_destroy(options: number): void {
    const m = this.module
    m._anira_job_options_destroy(options)
  }

  /**
   * Loads a model config from JSON text (section 8.1): an axis extent is a positive
   * integer, "dynamic" (ANIRA_DYNAMIC) or "data_dependent" (ANIRA_DATA_DEPENDENT), a
   * tensor's "window" is {"min": n, "max": n or "unbounded"} beside its "overlap", and
   * its "window_quantum" an integer >= 0 (anira_tensor_spec_set_window_quantum). A
   * version 2 document is upgraded (section 8.4): the result carries the models, tensors
   * and scalars, holds back max_inference_time / warm_up / blocking_ratio as a legacy
   * Hard contract for anira_model_config_take_legacy_contract (blocking_ratio as its
   * driver_ratio, one-to-one up to 1, a larger one clamped to 1 with a Warning), logs one
   * warning per process, and returns ANIRA_SUCCESS_UPGRADED. Unknown keys are stored as
   * extensions and fail prepare by name.
   *
   * @param utf8 The document text (a v3 model file, or a v2 document with an
   *   inference_config root).
   * @param base_dir Directory relative model paths resolve against (the joined path uses
   *   forward slashes on every platform; a rooted path stays as written), or NULL to keep
   *   every path as written.
   * @returns What the entry writes to out. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_model_config_from_json(utf8: string, base_dir: string | null): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const utf8_ = utf8 === null ? 0 : m.stringToUTF8OnStack(utf8)
      const base_dir_ = base_dir === null ? 0 : m.stringToUTF8OnStack(base_dir)
      const out_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_model_config_from_json(
          utf8_,
          utf8 === null ? 0 : m.lengthBytesUTF8(utf8),
          base_dir_,
          out_,
          err
        ),
        'anira_model_config_from_json',
        err
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Reads a file and loads it as anira_model_config_from_json with base_dir = the file's
   * directory.
   *
   * @param utf8_path Path of the file; its directory is the base_dir of the model paths.
   * @returns What the entry writes to out. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_model_config_from_json_file(utf8_path: string): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const utf8_path_ = utf8_path === null ? 0 : m.stringToUTF8OnStack(utf8_path)
      const out_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_model_config_from_json_file(utf8_path_, out_, err),
        'anira_model_config_from_json_file',
        err
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Writes the config in v3 spelling (section 8.1), fixed key order; reading a v2 file
   * and writing it out is the migration tool. Bytes entries keep the path they were
   * loaded with.
   *
   * @param config The config.
   * @returns What the entry writes to buf. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_model_config_to_json(config: number): string {
    const m = this.module
    const sp = m.stackSave()
    try {
      const len = stackSlot(m)
      let buf = 0
      let cap = 0
      const sized = m._anira_model_config_to_json(config, buf, cap, len)
      if (sized !== anira_status.ANIRA_ERROR_BUFFER_TOO_SMALL) {
        checkStatus(m, sized, 'anira_model_config_to_json')
      }
      cap = heap(m).HEAPU32[len >>> 2] + 1
      buf = m._malloc(cap)
      if (buf === 0) {
        throw new AniraError(anira_status.ANIRA_ERROR_OUT_OF_MEMORY, 'anira_model_config_to_json')
      }
      try {
        checkStatus(
          m,
          m._anira_model_config_to_json(config, buf, cap, len),
          'anira_model_config_to_json'
        )
        return m.UTF8ToString(buf)
      } finally {
        m._free(buf)
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Hands out the Hard contract a version 2 upgrade held back (budget, warmup and driver
   * ratio, from blocking_ratio; no host blocks). Non-NULL only once after an upgrade: a
   * second call, or a v3 document, yields NULL.
   *
   * @param config The config.
   * @returns What the entry writes to out. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_model_config_take_legacy_contract(config: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_model_config_take_legacy_contract(config, out_),
        'anira_model_config_take_legacy_contract'
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Loads a context config from JSON text (section 8.2). Device blocks in JSON imply
   * ANIRA_OWNERSHIP_OWNED; borrowed handles are code-only and patched afterwards with the
   * device setters. A version 2 document is upgraded (context_config; the bare log_level
   * key becomes log.level; one that names no wait_strategy keeps 2.x's default,
   * spin_backoff, where a version 3 file reads the platform's) and returns
   * ANIRA_SUCCESS_UPGRADED.
   *
   * @param utf8 The document text (a v3 context file, or a v2 document with a
   *   context_config root).
   * @returns What the entry writes to out. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_context_config_from_json(utf8: string): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const utf8_ = utf8 === null ? 0 : m.stringToUTF8OnStack(utf8)
      const out_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_context_config_from_json(
          utf8_,
          utf8 === null ? 0 : m.lengthBytesUTF8(utf8),
          out_,
          err
        ),
        'anira_context_config_from_json',
        err
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Writes the config in v3 spelling (section 8.2), fixed key order; the sink is
   * code-only and not written, device blocks are written without their borrowed handles.
   *
   * @param config The config.
   * @returns What the entry writes to buf. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_to_json(config: number): string {
    const m = this.module
    const sp = m.stackSave()
    try {
      const len = stackSlot(m)
      let buf = 0
      let cap = 0
      const sized = m._anira_context_config_to_json(config, buf, cap, len)
      if (sized !== anira_status.ANIRA_ERROR_BUFFER_TOO_SMALL) {
        checkStatus(m, sized, 'anira_context_config_to_json')
      }
      cap = heap(m).HEAPU32[len >>> 2] + 1
      buf = m._malloc(cap)
      if (buf === 0) {
        throw new AniraError(anira_status.ANIRA_ERROR_OUT_OF_MEMORY, 'anira_context_config_to_json')
      }
      try {
        checkStatus(
          m,
          m._anira_context_config_to_json(config, buf, cap, len),
          'anira_context_config_to_json'
        )
        return m.UTF8ToString(buf)
      } finally {
        m._free(buf)
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Loads a contract from JSON text (section 8.3): budget is "measured" or {"ms": x},
   * warmup is "until_stable", "none" or {"fixed": n}, variant_state is "fresh" or "keep"
   * (anira_contract_hard_set_variant_state), host_block_quantum is a number, under the
   * setter's rule (anira_contract_hard_set_host_block_quantum; absent: none), driver_wait
   * is "blocking" or "spin_backoff" (anira_contract_hard_set_driver_wait; absent: the
   * platform's default, blocking natively and spin_backoff on WebAssembly), the async
   * object's window_max is an integer from 1 to 9007199254740991 or "unbounded"
   * (anira_contract_async_set_window_max; absent: unbounded); a file with both roots or
   * neither is ANIRA_ERROR_JSON. A version 2 document yields its legacy Hard contract
   * directly (ANIRA_SUCCESS_UPGRADED).
   *
   * @param utf8 The document text: {"hard": {...}} or {"async": {...}} with an optional
   *   top-level edge_cost (the worst edge class allowed, by its word: "zero_copy", "copy",
   *   "unified_transfer" or "dedicated_transfer"; anira_contract_set_edge_cost; without the
   *   key no limit) and an optional top-level host_domains ({"<name>": "<domain word>"},
   *   anira_contract_set_host_domain), or a v2 document.
   * @returns What the entry writes to out. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_contract_from_json(utf8: string): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const utf8_ = utf8 === null ? 0 : m.stringToUTF8OnStack(utf8)
      const out_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_contract_from_json(
          utf8_,
          utf8 === null ? 0 : m.lengthBytesUTF8(utf8),
          out_,
          err
        ),
        'anira_contract_from_json',
        err
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The canonical name the spec was created with.
   *
   * @param spec The spec.
   * @returns Object-owned; NULL for a NULL spec.
   * Thread: [main-thread]
   */
  anira_tensor_spec_name(spec: number): string | null {
    const m = this.module
    return readCString(m, m._anira_tensor_spec_name(spec))
  }

  /**
   * The element type the spec was created with: the model's.
   *
   * @param spec The spec.
   * @returns The dtype; 0, which is no dtype, for a NULL spec.
   * Thread: [main-thread]
   */
  anira_tensor_spec_dtype(spec: number): number {
    const m = this.module
    return m._anira_tensor_spec_dtype(spec) >>> 0
  }

  /**
   * The role the spec was created with.
   *
   * @param spec The spec.
   * @returns The role; ANIRA_ROLE_FORCE32, which is no role, for a NULL spec.
   * Thread: [main-thread]
   */
  anira_tensor_spec_role(spec: number): number {
    const m = this.module
    return m._anira_tensor_spec_role(spec) >>> 0
  }

  /**
   * The rank: one more than the highest axis anira_tensor_spec_set_axis set. An axis
   * below it that was never set is a hole, which anira_tensor_spec_axis reads as
   * {ANIRA_AXIS_ANY, 0}.
   *
   * @param spec The spec.
   * @returns The rank; 0 for a spec without axes and for a NULL spec.
   * Thread: [main-thread]
   */
  anira_tensor_spec_ndim(spec: number): number {
    const m = this.module
    return m._anira_tensor_spec_ndim(spec) >>> 0
  }

  /**
   * One axis as anira_tensor_spec_set_axis stored it. A hole below the rank reads
   * {ANIRA_AXIS_ANY, 0}, the value of an axis never set.
   *
   * @param spec The spec.
   * @param i The axis, below anira_tensor_spec_ndim.
   * @returns What the entry writes to tag, extent. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_tensor_spec_axis(spec: number, i: number): { tag: number; extent: bigint } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const tag_ = stackSlot(m)
      const extent_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_tensor_spec_axis(spec, i, tag_, extent_),
        'anira_tensor_spec_axis'
      )
      return {
        tag: heap(m).HEAPU32[tag_ >>> 2],
        extent: heap(m).HEAP64[extent_ >>> 3],
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The window as anira_tensor_spec_set_window stored it; 0, 0, 0 until it ran, on every
   * role. Never the window a validation derives for a spec without one: that one is the
   * plan report's (anira_plan_slot.window).
   *
   * @param spec The spec.
   * @returns What the entry writes to window_min, window_max, overlap. A failed status
   *   throws an AniraError.
   * Thread: [main-thread]
   */
  anira_tensor_spec_window(
    spec: number
  ): { window_min: bigint; window_max: bigint; overlap: bigint } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const window_min_ = stackSlot(m)
      const window_max_ = stackSlot(m)
      const overlap_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_tensor_spec_window(spec, window_min_, window_max_, overlap_),
        'anira_tensor_spec_window'
      )
      return {
        window_min: heap(m).HEAP64[window_min_ >>> 3],
        window_max: heap(m).HEAP64[window_max_ >>> 3],
        overlap: heap(m).HEAP64[overlap_ >>> 3],
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The window quantum as anira_tensor_spec_set_window_quantum or the model file's
   * "window_quantum" stored it; 0 (none) when never set.
   *
   * @param spec The spec.
   * @returns The quantum; 0 for a spec without one and for a NULL spec.
   * Thread: [main-thread]
   */
  anira_tensor_spec_window_quantum(spec: number): bigint {
    const m = this.module
    return m._anira_tensor_spec_window_quantum(spec)
  }

  /**
   * The time ratio as anira_tensor_spec_set_time_ratio stored it.
   *
   * @param spec The spec.
   * @returns What the entry writes to num, den. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_tensor_spec_time_ratio(spec: number): { num: bigint; den: bigint } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const num_ = stackSlot(m)
      const den_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_tensor_spec_time_ratio(spec, num_, den_),
        'anira_tensor_spec_time_ratio'
      )
      return {
        num: heap(m).HEAP64[num_ >>> 3],
        den: heap(m).HEAP64[den_ >>> 3],
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The model-internal latency anira_tensor_spec_set_latency stored.
   *
   * @param spec The spec.
   * @returns The latency in elements; 0 for a spec without one and for a NULL spec.
   * Thread: [main-thread]
   */
  anira_tensor_spec_latency(spec: number): bigint {
    const m = this.module
    return m._anira_tensor_spec_latency(spec)
  }

  /**
   * The canonical name of the State output a State input is fed from
   * (anira_tensor_spec_set_state_source).
   *
   * @param spec The spec.
   * @returns Object-owned; NULL for a spec without one and for a NULL spec.
   * Thread: [main-thread]
   */
  anira_tensor_spec_state_source(spec: number): string | null {
    const m = this.module
    return readCString(m, m._anira_tensor_spec_state_source(spec))
  }

  /**
   * The number of input specs, State specs included.
   *
   * @param config The config.
   * @returns The count; 0 for NULL.
   * Thread: [main-thread]
   */
  anira_model_config_num_inputs(config: number): number {
    const m = this.module
    return m._anira_model_config_num_inputs(config) >>> 0
  }

  /**
   * The number of output specs, State specs included.
   *
   * @param config The config.
   * @returns The count; 0 for NULL.
   * Thread: [main-thread]
   */
  anira_model_config_num_outputs(config: number): number {
    const m = this.module
    return m._anira_model_config_num_outputs(config) >>> 0
  }

  /**
   * The config's own copy of an input spec (anira_model_config_add_input copied it), for
   * the anira_tensor_spec getters only: never a spec to set or to destroy. Valid until
   * the config's next anira_model_config_add_input or anira_model_config_add_output,
   * which moves its specs, or its destruction.
   *
   * @param config The config.
   * @param index The slot: the spec's position in the input list.
   * @returns Object-owned; NULL for a NULL config or an index out of range.
   * Thread: [main-thread]
   */
  anira_model_config_input(config: number, index: number): number {
    const m = this.module
    return m._anira_model_config_input(config, index) >>> 0
  }

  /**
   * The output twin of anira_model_config_input, with the same lifetime.
   *
   * @param config The config.
   * @param index The slot: the spec's position in the output list.
   * @returns Object-owned; NULL for a NULL config or an index out of range.
   * Thread: [main-thread]
   */
  anira_model_config_output(config: number, index: number): number {
    const m = this.module
    return m._anira_model_config_output(config, index) >>> 0
  }

  /**
   * The pair anira_model_config_set_default_engine stored. A status getter of the
   * read-back: its out-parameters are written on ANIRA_OK only; the id out-parameter may
   * be NULL when the caller wants the value alone, and the id comes back NULL unless the
   * value is CUSTOM (the pair rule).
   *
   * @param config The config.
   * @returns What the entry writes to engine, engine_id. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_model_config_default_engine(
    config: number
  ): { engine: number; engine_id: string | null } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const engine_ = stackSlot(m)
      const engine_id_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_model_config_default_engine(config, engine_, engine_id_),
        'anira_model_config_default_engine'
      )
      return {
        engine: heap(m).HEAPU32[engine_ >>> 2],
        engine_id: readCString(m, heap(m).HEAPU32[engine_id_ >>> 2]),
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The pair anira_model_config_set_default_provider stored. A status getter of the
   * read-back: its out-parameters are written on ANIRA_OK only; the id out-parameter may
   * be NULL when the caller wants the value alone, and the id comes back NULL unless the
   * value is CUSTOM (the pair rule).
   *
   * @param config The config.
   * @returns What the entry writes to provider, provider_id. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_model_config_default_provider(
    config: number
  ): { provider: number; provider_id: string | null } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const provider_ = stackSlot(m)
      const provider_id_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_model_config_default_provider(config, provider_, provider_id_),
        'anira_model_config_default_provider'
      )
      return {
        provider: heap(m).HEAPU32[provider_ >>> 2],
        provider_id: readCString(m, heap(m).HEAPU32[provider_id_ >>> 2]),
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The state as anira_model_config_set_state stored it; a config with a declared State
   * pair runs as ANIRA_MODEL_STATEFUL whatever it reads.
   *
   * @param config The config.
   * @returns The state; ANIRA_MODEL_STATE_FORCE32, which is no state, for NULL.
   * Thread: [main-thread]
   */
  anira_model_config_state(config: number): number {
    const m = this.module
    return m._anira_model_config_state(config) >>> 0
  }

  /**
   * The instance limit anira_model_config_set_max_instances stored, unresolved:
   * ANIRA_INSTANCES_AUTO when never set (the handler resolves it to the thread count of
   * the group that runs its work when it is prepared; anira_engine_load_info.instances
   * reports the resolved count).
   *
   * @param config The config.
   * @returns The limit, at least 1, or ANIRA_INSTANCES_AUTO; 0 for NULL.
   * Thread: [main-thread]
   */
  anira_model_config_max_instances(config: number): number {
    const m = this.module
    return m._anira_model_config_max_instances(config) >>> 0
  }

  /**
   * The anchor's canonical name as anira_model_config_set_anchor wrote it, unresolved:
   * whether it names a tensor that may be the anchor is validation's question
   * (anira_handler_create, anira_handler_prepare).
   *
   * @param config The config.
   * @returns Object-owned; NULL for the default anchor and for NULL.
   * Thread: [main-thread]
   */
  anira_model_config_anchor(config: number): string | null {
    const m = this.module
    return readCString(m, m._anira_model_config_anchor(config))
  }

  /**
   * The export's name of the tensor in the entry's tensor record
   * (anira_model_config_set_tensor_name, the JSON file's models[].tensors).
   *
   * @param config The config.
   * @param model_index An entry.
   * @param canonical The tensor's canonical name.
   * @returns Object-owned; NULL when the entry binds the tensor positionally, and for a
   *   NULL config or canonical or an index out of range.
   * Thread: [main-thread]
   */
  anira_model_config_tensor_name(
    config: number,
    model_index: number,
    canonical: string
  ): string | null {
    const m = this.module
    const sp = m.stackSave()
    try {
      const canonical_ = canonical === null ? 0 : m.stringToUTF8OnStack(canonical)
      const raw =
        m._anira_model_config_tensor_name(config, model_index, canonical_)
      return readCString(m, raw)
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The axis order of the tensor in the entry's tensor record, with the count protocol of
   * anira_handler_get_latencies.
   *
   * @param config The config.
   * @param model_index An entry.
   * @param canonical The tensor's canonical name.
   * @param count In: the capacity of axes; out: the length of the layout, 0 when the
   *   entry holds the tensor in the spec's order.
   * @param axes Receives the layout as anira_model_config_set_tensor_layout stored it
   *   (per position of the file, a spec axis or ANIRA_AXIS_INSERT); or NULL to ask for the
   *   length.
   * @returns ANIRA_OK, count 0 for a tensor without a layout; ANIRA_INCOMPLETE when axes
   *   is too short (count holds the length, the first capacity entries are written);
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL config or count, an index out of range, or a
   *   NULL or empty canonical. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_model_config_tensor_layout(
    config: number,
    model_index: number,
    canonical: string,
    count: number,
    axes: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const canonical_ = canonical === null ? 0 : m.stringToUTF8OnStack(canonical)
      return checkStatus(
        m,
        m._anira_model_config_tensor_layout(config, model_index, canonical_, count, axes),
        'anira_model_config_tensor_layout'
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The typed record of a known extension kind on one entry (host "model"), set as a
   * struct or as JSON alike: the header of the kind's payload, read within
   * header->struct_size (for "entry", ((const anira_ext_entry*)header)->name). The record
   * and its strings are object-owned, valid until the entry's next set of that kind or
   * the config's destruction.
   *
   * @param config The config.
   * @param model_index An entry.
   * @param kind The extension kind, e.g. "entry".
   * @returns Object-owned; NULL for a kind the entry does not carry, for a kind this
   *   build does not register (stored for prepare to name), and for a NULL config or kind
   *   or an index out of range.
   * Thread: [main-thread]
   */
  anira_model_config_model_ext(
    config: number,
    model_index: number,
    kind: string
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const kind_ = kind === null ? 0 : m.stringToUTF8OnStack(kind)
      return m._anira_model_config_model_ext(config, model_index, kind_) >>> 0
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The host blocks as anira_contract_create_hard or anira_contract_hard_set_host_blocks
   * stored them; 0, 0, 0 on the legacy contract of a version 2 upgrade until set.
   *
   * @param contract A Hard contract.
   * @returns What the entry writes to host_block_min, host_block_max, host_rate. A failed
   *   status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_host_blocks(
    contract: number
  ): { host_block_min: number; host_block_max: number; host_rate: number } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const host_block_min_ = stackSlot(m)
      const host_block_max_ = stackSlot(m)
      const host_rate_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_hard_host_blocks(
          contract,
          host_block_min_,
          host_block_max_,
          host_rate_
        ),
        'anira_contract_hard_host_blocks'
      )
      return {
        host_block_min: heap(m).HEAPF64[host_block_min_ >>> 3],
        host_block_max: heap(m).HEAPF64[host_block_max_ >>> 3],
        host_rate: heap(m).HEAPF64[host_rate_ >>> 3],
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The quantum of the host block range as anira_contract_hard_set_host_block_quantum or
   * the contract file's "host_block_quantum" stored it: 0, the default, when none is
   * declared.
   *
   * @param contract A Hard contract.
   * @returns What the entry writes to host_block_quantum. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_host_block_quantum(contract: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const host_block_quantum_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_hard_host_block_quantum(contract, host_block_quantum_),
        'anira_contract_hard_host_block_quantum'
      )
      return heap(m).HEAPF64[host_block_quantum_ >>> 3]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The budget as anira_contract_hard_set_budget stored it.
   *
   * @param contract A Hard contract.
   * @returns What the entry writes to kind, explicit_ms. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_budget(contract: number): { kind: number; explicit_ms: number } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const kind_ = stackSlot(m)
      const explicit_ms_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_hard_budget(contract, kind_, explicit_ms_),
        'anira_contract_hard_budget'
      )
      return {
        kind: heap(m).HEAPU32[kind_ >>> 2],
        explicit_ms: heap(m).HEAPF64[explicit_ms_ >>> 3],
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The warmup as anira_contract_hard_set_warmup stored it.
   *
   * @param contract A Hard contract.
   * @returns What the entry writes to mode, iterations. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_warmup(contract: number): { mode: number; iterations: number } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const mode_ = stackSlot(m)
      const iterations_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_hard_warmup(contract, mode_, iterations_),
        'anira_contract_hard_warmup'
      )
      return {
        mode: heap(m).HEAPU32[mode_ >>> 2],
        iterations: heap(m).HEAPU32[iterations_ >>> 2],
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The miss policy as anira_contract_hard_set_on_miss stored it.
   *
   * @param contract A Hard contract.
   * @returns What the entry writes to policy. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_on_miss(contract: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const policy_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_hard_on_miss(contract, policy_),
        'anira_contract_hard_on_miss'
      )
      return heap(m).HEAPU32[policy_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The pair anira_contract_hard_set_miss_fn stored, whatever the policy; a contract file
   * carries none.
   *
   * @param contract A Hard contract.
   * @returns What the entry writes to fn, user_data. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_miss_fn(contract: number): { fn: number; user_data: number } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const fn_ = stackSlot(m)
      const user_data_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_hard_miss_fn(contract, fn_, user_data_),
        'anira_contract_hard_miss_fn'
      )
      return {
        fn: heap(m).HEAPU32[fn_ >>> 2],
        user_data: heap(m).HEAPU32[user_data_ >>> 2],
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The driver ratio as anira_contract_hard_set_driver_ratio stored it:
   * ANIRA_DRIVER_RATIO_AUTO when never set (a prepare resolves it;
   * anira_handler_get_driver_ratio answers what it resolved to).
   *
   * @param contract A Hard contract.
   * @returns What the entry writes to ratio. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_driver_ratio(contract: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const ratio_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_hard_driver_ratio(contract, ratio_),
        'anira_contract_hard_driver_ratio'
      )
      return heap(m).HEAPF64[ratio_ >>> 3]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The driver thread's wait strategy as anira_contract_hard_set_driver_wait stored it:
   * the platform's default when never set, ANIRA_WAIT_BLOCKING natively and
   * ANIRA_WAIT_SPIN_BACKOFF on WebAssembly (a BLOCKING set there is resolved by the
   * prepare; the plan slots' wait_strategy reports what it resolved to).
   *
   * @param contract A Hard contract.
   * @returns What the entry writes to wait. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_driver_wait(contract: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const wait_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_hard_driver_wait(contract, wait_),
        'anira_contract_hard_driver_wait'
      )
      return heap(m).HEAPU32[wait_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The number of tensors anira_contract_hard_set_ring_dtype (or a contract file's
   * ring_dtypes) named; every other tensor's ring dtype is its spec's dtype.
   *
   * @param contract A Hard contract.
   * @returns The count; 0 on an Async contract and for NULL.
   * Thread: [main-thread]
   */
  anira_contract_hard_num_ring_dtypes(contract: number): number {
    const m = this.module
    return m._anira_contract_hard_num_ring_dtypes(contract) >>> 0
  }

  /**
   * One ring dtype the contract names, enumerated by index in bytewise order of the
   * canonical names: what lists what was set. A name it does not list streams its spec's
   * dtype, which the contract does not know (a contract has no model), so a lookup by
   * name could not answer it.
   *
   * @param contract A Hard contract.
   * @param index Below anira_contract_hard_num_ring_dtypes.
   * @returns What the entry writes to canonical, dtype. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_ring_dtype(
    contract: number,
    index: number
  ): { canonical: string | null; dtype: number } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const canonical_ = stackSlot(m)
      const dtype_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_hard_ring_dtype(contract, index, canonical_, dtype_),
        'anira_contract_hard_ring_dtype'
      )
      return {
        canonical: readCString(m, heap(m).HEAPU32[canonical_ >>> 2]),
        dtype: heap(m).HEAPU32[dtype_ >>> 2],
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The number of outputs anira_contract_hard_set_latency (or a contract file's
   * latencies) named; every other output keeps the computed figure.
   *
   * @param contract A Hard contract.
   * @returns The count; 0 on an Async contract and for NULL.
   * Thread: [main-thread]
   */
  anira_contract_hard_num_latencies(contract: number): number {
    const m = this.module
    return m._anira_contract_hard_num_latencies(contract) >>> 0
  }

  /**
   * One declared stream latency the contract names, enumerated by index in bytewise order
   * of the canonical names, the shape of anira_contract_hard_ring_dtype.
   *
   * @param contract A Hard contract.
   * @param index Below anira_contract_hard_num_latencies.
   * @returns What the entry writes to canonical, samples. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_latency(
    contract: number,
    index: number
  ): { canonical: string | null; samples: number } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const canonical_ = stackSlot(m)
      const samples_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_hard_latency(contract, index, canonical_, samples_),
        'anira_contract_hard_latency'
      )
      return {
        canonical: readCString(m, heap(m).HEAPU32[canonical_ >>> 2]),
        samples: heap(m).HEAPU32[samples_ >>> 2],
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The state of a variant switch as anira_contract_hard_set_variant_state or the JSON
   * key "variant_state" stored it; ANIRA_VARIANT_STATE_FRESH when never set.
   *
   * @param contract A Hard contract.
   * @returns What the entry writes to state. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_variant_state(contract: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const state_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_hard_variant_state(contract, state_),
        'anira_contract_hard_variant_state'
      )
      return heap(m).HEAPU32[state_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The execution as anira_contract_hard_set_execution or the JSON key "execution" stored
   * it; ANIRA_EXECUTION_AUTO when never set. What a prepared handler runs is
   * anira_handler_get_execution's to say.
   *
   * @param contract A Hard contract.
   * @returns What the entry writes to execution. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_hard_execution(contract: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const execution_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_hard_execution(contract, execution_),
        'anira_contract_hard_execution'
      )
      return heap(m).HEAPU32[execution_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The per-job deadline as anira_contract_async_set_deadline or the contract file's
   * "deadline_ms" stored it: -1 (none, the offline posture) when never set.
   *
   * @param contract An Async contract.
   * @returns What the entry writes to deadline_ms. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_async_deadline(contract: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const deadline_ms_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_async_deadline(contract, deadline_ms_),
        'anira_contract_async_deadline'
      )
      return heap(m).HEAPF64[deadline_ms_ >>> 3]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The scheduling policy as anira_contract_async_set_policy or the contract file's
   * "on_late", "parallel" and "max_tickets" stored it: ANIRA_LATE_FINISH, 0 and 0 when
   * never set. An auto value stays 0 here: a prepare resolves it.
   *
   * @param contract An Async contract.
   * @returns What the entry writes to on_late, parallel, max_tickets. A failed status
   *   throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_async_policy(
    contract: number
  ): { on_late: number; parallel: number; max_tickets: number } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const on_late_ = stackSlot(m)
      const parallel_ = stackSlot(m)
      const max_tickets_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_async_policy(contract, on_late_, parallel_, max_tickets_),
        'anira_contract_async_policy'
      )
      return {
        on_late: heap(m).HEAPU32[on_late_ >>> 2],
        parallel: heap(m).HEAPU32[parallel_ >>> 2],
        max_tickets: heap(m).HEAPU32[max_tickets_ >>> 2],
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The limit on one inference of a job as anira_contract_async_set_window_max or the
   * contract file's "window_max" stored it: ANIRA_UNBOUNDED (no limit) when never set.
   *
   * @param contract An Async contract.
   * @returns What the entry writes to window_max. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_contract_async_window_max(contract: number): bigint {
    const m = this.module
    const sp = m.stackSave()
    try {
      const window_max_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_async_window_max(contract, window_max_),
        'anira_contract_async_window_max'
      )
      return heap(m).HEAP64[window_max_ >>> 3]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The host's block maximum as anira_contract_async_set_host_block_max or the contract
   * file's "host_block_max" stored it: 0 (none) when never set.
   *
   * @param contract An Async contract.
   * @returns What the entry writes to host_block_max. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_contract_async_host_block_max(contract: number): bigint {
    const m = this.module
    const sp = m.stackSave()
    try {
      const host_block_max_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_async_host_block_max(contract, host_block_max_),
        'anira_contract_async_host_block_max'
      )
      return heap(m).HEAP64[host_block_max_ >>> 3]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The edge cost anira_contract_set_edge_cost stored: the worst edge class a plan may
   * take, ANIRA_EDGE_UNKNOWN for no limit (even unknown edges allowed).
   *
   * @param contract Either contract kind.
   * @returns The class; ANIRA_EDGE_UNKNOWN, the default (no limit), for NULL.
   * Thread: [main-thread]
   */
  anira_contract_edge_cost(contract: number): number {
    const m = this.module
    return m._anira_contract_edge_cost(contract) >>> 0
  }

  /**
   * The scheduling class and value as anira_contract_set_scheduling or the contract
   * file's "scheduling" stored them: ANIRA_SCHEDULING_AUTO and 0 when never set. AUTO
   * stays AUTO here; what a prepared handler runs with is anira_handler_get_scheduling's
   * to say.
   *
   * @param contract Either contract kind.
   * @returns What the entry writes to policy, value. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_contract_scheduling(contract: number): { policy: number; value: number } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const policy_ = stackSlot(m)
      const value_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_contract_scheduling(contract, policy_, value_),
        'anira_contract_scheduling'
      )
      return {
        policy: heap(m).HEAPU32[policy_ >>> 2],
        value: heap(m).HEAP32[value_ >>> 2],
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The realtime threads' count as anira_context_config_set_realtime_threads (or a
   * context file's "realtime_threads") stored it, unresolved.
   *
   * @param config The config.
   * @returns The count: a number, 0, ANIRA_THREADS_SHARED, or ANIRA_THREADS_AUTO when
   *   never set; 0 for NULL.
   * Thread: [main-thread]
   */
  anira_context_config_realtime_threads(config: number): number {
    const m = this.module
    return m._anira_context_config_realtime_threads(config) >>> 0
  }

  /**
   * How the realtime threads wait for work, as
   * anira_context_config_set_realtime_idle_wait (or a context file's
   * "realtime_idle_wait") stored it.
   *
   * @param config The config.
   * @returns The idle wait as stored, the platform's default (BLOCKING natively,
   *   SPIN_BACKOFF on WebAssembly) when never set; ANIRA_WAIT_STRATEGY_FORCE32 for NULL.
   * Thread: [main-thread]
   */
  anira_context_config_realtime_idle_wait(config: number): number {
    const m = this.module
    return m._anira_context_config_realtime_idle_wait(config) >>> 0
  }

  /**
   * The normal threads' count as anira_context_config_set_normal_threads (or a context
   * file's "normal_threads") stored it, unresolved.
   *
   * @param config The config.
   * @returns The count: a number, 0, ANIRA_THREADS_SHARED, or ANIRA_THREADS_AUTO when
   *   never set; 0 for NULL.
   * Thread: [main-thread]
   */
  anira_context_config_normal_threads(config: number): number {
    const m = this.module
    return m._anira_context_config_normal_threads(config) >>> 0
  }

  /**
   * How the normal threads wait for work, as anira_context_config_set_normal_idle_wait
   * (or a context file's "normal_idle_wait") stored it.
   *
   * @param config The config.
   * @returns The idle wait as stored, the platform's default (BLOCKING natively,
   *   SPIN_BACKOFF on WebAssembly) when never set; ANIRA_WAIT_STRATEGY_FORCE32 for NULL.
   * Thread: [main-thread]
   */
  anira_context_config_normal_idle_wait(config: number): number {
    const m = this.module
    return m._anira_context_config_normal_idle_wait(config) >>> 0
  }

  /**
   * The realtime threads' policy as anira_context_config_set_realtime_thread_policy (or a
   * context file's "realtime_thread_policy") stored it, unresolved: an AUTO field reads
   * back as AUTO.
   *
   * @param config The config.
   * @param out Receives the policy as stored, every field AUTO when never set, written
   *   within its struct_size (set it before the call), which it keeps.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL argument or a struct_size
   *   below the record's fields. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_realtime_thread_policy(config: number, out: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_realtime_thread_policy(config, out),
      'anira_context_config_realtime_thread_policy'
    )
  }

  /**
   * The normal threads' policy as anira_context_config_set_normal_thread_policy (or a
   * context file's "normal_thread_policy") stored it, unresolved.
   *
   * @param config The config.
   * @param out Receives the policy as stored, every field AUTO when never set, written
   *   within its struct_size (set it before the call), which it keeps.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL argument or a struct_size
   *   below the record's fields. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_normal_thread_policy(config: number, out: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_normal_thread_policy(config, out),
      'anira_context_config_normal_thread_policy'
    )
  }

  /**
   * Every log field the config stores, in the record anira_context_config_set_log takes:
   * the sink and its user_data, the level, the drain mode and interval, the queue
   * capacity (clamped as the setters clamp it) and the flags.
   *
   * @param config The config.
   * @param out Receives the log settings, written within its struct_size (set it before
   *   the call), which it keeps; abi_version receives this build's ANIRA_ABI_VERSION.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL argument or a struct_size
   *   below the three leading slots (struct_size, abi_version, user_data). A failed status
   *   throws an AniraError.
   * Thread: [main-thread]
   */
  anira_context_config_log(config: number, out: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_context_config_log(config, out),
      'anira_context_config_log'
    )
  }

  /**
   * Creates a context over this copy's core: reconciles the config into the core (see the
   * file comment), registers the config's log sink so that it receives every record from
   * here on, applies the config's ANIRA_LOG_FLAG_* switches while the context lives, and
   * probes the capabilities. A device block on the config is refused in this pre-release,
   * and so are both thread groups ANIRA_THREADS_SHARED and an idle wait set for a SHARED
   * group (on WebAssembly, where the normal group's ANIRA_THREADS_AUTO is SHARED, a
   * realtime SHARED needs a normal count). On WebAssembly the inference threads are Wasm
   * Workers (anira_em_context_config_set_worker_module names the module they import), and
   * each group with threads of its own (the realtime threads, and the normal threads
   * under a count above 0) is started here and kept while a context or a handler's
   * session lives (natively a group starts at a session's prepare); a Worker enters its
   * loop only once the main thread yields, which a prepare that warms up needs
   * (anira_em_group_threads_in_loop, anira_em_realtime_work_threads_in_loop,
   * Context.ready() of the web package); an ANIRA_WAIT_BLOCKING the config sets (the
   * default there is SPIN_BACKOFF) and ANIRA_LOG_DRAIN_THREAD are coerced to SPIN_BACKOFF
   * and MANUAL with a warning.
   *
   * @param config The context config; copied, destroyable right after.
   * @returns What the entry writes to out. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_context_create(config: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_context_create(config, out_, err),
        'anira_context_create',
        err
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Drops the user's reference: flushes the real-time log queue when this was the last
   * user of the core, unregisters the context's log sink and waits for its in-flight
   * calls, withdraws its ANIRA_LOG_FLAG_* switches, and invalidates the handle for the
   * caller whatever the internal count (a handler that added a reference keeps the memory
   * alive). Joins nothing. A destroy issued from inside the context's own sink is refused
   * with one Error record and nothing happens. A plugin must destroy its handlers, then
   * its contexts, before its host unloads it (its instance teardown or module-exit entry
   * point), and never from its own static destructors or DllMain, which run inside the
   * unload under the loader lock.
   *
   * @param context The handle; NULL is a no-op.
   * Thread: [main-thread & !loader-lock]
   */
  anira_context_destroy(context: number): void {
    const m = this.module
    m._anira_context_destroy(context)
  }

  /**
   * Re-runs the probe in full and refreshes the capabilities the handle reports: the
   * compiled-in engines on the providers their runtimes report usable now, asked anew
   * (anira_capabilities_backends), two edges per backend row (anira_capabilities_edges),
   * the host domain. The memory kinds the context kept (anira_memory_kind) are forgotten
   * too: the next row or prepare that needs a device provider's kind asks its device's
   * API again. Nothing else is cached, so every probe is a full one.
   *
   * @param context The handle.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL context. A failed
   *   status throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_context_probe(context: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_context_probe(context, err),
        'anira_context_probe',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The capabilities the last probe established; context-owned, valid while the context
   * is, replaced in place by anira_context_probe.
   *
   * @param context The handle.
   * @returns The capabilities, or NULL for a NULL context.
   * Thread: [thread-safe]
   */
  anira_context_capabilities(context: number): number {
    const m = this.module
    return m._anira_context_capabilities(context) >>> 0
  }

  /**
   * The backends that are compiled in and usable here, one record per (engine, provider)
   * the build and its runtimes report: the enum's providers by provider, any other as
   * ANIRA_PROVIDER_CUSTOM with provider_id in the runtime's own words (an ONNX Runtime
   * execution provider by its name); a custom engine's rows are its pipeline's
   * (anira_pipeline_capabilities_backends), since an engine belongs to a pipeline, not to
   * the context. Stride-explicit enumeration: min(element_size, the library's record
   * size) bytes are written per element. The strings the rows point to (provider_id) are
   * the context's, valid until its next anira_context_probe replaces them or the context
   * is destroyed: copy what must outlive a probe.
   *
   * @param capabilities The capabilities.
   * @param element_size sizeof(anira_backend_id) of the caller's header, the stride of
   *   out.
   * @param count In: the capacity of out in elements; out: the number of backends.
   * @param out Receives the rows at the caller's stride, or NULL to ask for the count
   *   only.
   * @returns ANIRA_OK, ANIRA_INCOMPLETE for a short buffer, or
   *   ANIRA_ERROR_INVALID_ARGUMENT for NULL capabilities or count or an element_size below
   *   the struct_size slot. A failed status throws an AniraError.
   * Thread: [thread-safe]
   */
  anira_capabilities_backends(
    capabilities: number,
    element_size: number,
    count: number,
    out: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_capabilities_backends(capabilities, element_size, count, out),
      'anira_capabilities_backends'
    )
  }

  /**
   * The memory domains a tensor may live in here; ANIRA_DOMAIN_HOST alone in this
   * pre-release.
   *
   * @param capabilities The capabilities.
   * @param count In: the capacity of out; out: the number of domains.
   * @param out Receives the domains, or NULL to ask for the count only.
   * @returns ANIRA_OK, ANIRA_INCOMPLETE for a short buffer, or
   *   ANIRA_ERROR_INVALID_ARGUMENT for NULL capabilities or count. A failed status throws
   *   an AniraError.
   * Thread: [thread-safe]
   */
  anira_capabilities_domains(capabilities: number, count: number, out: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_capabilities_domains(capabilities, count, out),
      'anira_capabilities_domains'
    )
  }

  /**
   * The extension kinds this build understands, beside the probed edges and the enabled
   * backends; the same list as anira_registered_ext_kinds.
   *
   * @param capabilities The capabilities.
   * @param count In: the capacity of out; out: the number of kinds.
   * @param out Receives the kind names (static storage), or NULL to ask for the count
   *   only.
   * @returns ANIRA_OK, ANIRA_INCOMPLETE for a short buffer, or
   *   ANIRA_ERROR_INVALID_ARGUMENT for NULL capabilities or count. A failed status throws
   *   an AniraError.
   * Thread: [thread-safe]
   */
  anira_capabilities_ext_kinds(capabilities: number, count: number, out: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_capabilities_ext_kinds(capabilities, count, out),
      'anira_capabilities_ext_kinds'
    )
  }

  /**
   * Every row of the edge registry, available or not: two rows per backend row of
   * anira_capabilities_backends, in its order, so that rows 2i and 2i + 1 belong to
   * backend i: first the edge from ANIRA_DOMAIN_HOST to the backend (the way an input
   * goes), then the edge from the backend back to ANIRA_DOMAIN_HOST (the way an output
   * goes), each by the provider rule for its direction, with the same class, mover and
   * memory kind in this pre-release and each its direction's reason: zero-copy to and
   * from a provider that runs over host memory; to and from a device provider a move the
   * engine's runtime makes itself, whose class follows the device's memory kind
   * (memory_kind: ANIRA_EDGE_UNIFIED_TRANSFER on unified memory,
   * ANIRA_EDGE_DEDICATED_TRANSFER on dedicated memory, ANIRA_EDGE_UNKNOWN on unknown
   * memory). The first read of a device provider's rows asks its device's API (the
   * unified-memory probe, run lazily, on a thread of its own, waited for 5 s at most per
   * API, never at the context's creation) and the context keeps the answer; this entry
   * finishes every such row before it counts or copies, so a count and the fill after it
   * read the same rows. Stride-explicit enumeration. The strings the rows point to
   * (from_provider_id, to_provider_id, reason) are the context's: the provider ids valid
   * until its next anira_context_probe replaces them, reason until the context is
   * destroyed.
   *
   * @param capabilities The capabilities.
   * @param element_size sizeof(anira_edge_info) of the caller's header, the stride of
   *   out.
   * @param count In: the capacity of out in elements; out: the number of edges.
   * @param out Receives the rows at the caller's stride, or NULL to ask for the count
   *   only.
   * @returns ANIRA_OK, ANIRA_INCOMPLETE for a short buffer, or
   *   ANIRA_ERROR_INVALID_ARGUMENT for NULL capabilities or count or an element_size below
   *   the struct_size slot. A failed status throws an AniraError.
   * Thread: [thread-safe]
   */
  anira_capabilities_edges(
    capabilities: number,
    element_size: number,
    count: number,
    out: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_capabilities_edges(capabilities, element_size, count, out),
      'anira_capabilities_edges'
    )
  }

  /**
   * One row of the edge registry, by its two ends: the caller sets the ends of an
   * anira_edge_info and anira fills in the facts. A domain end (engine ANIRA_ENGINE_NONE)
   * matches a row's end by its domain; a backend end by its engine, its provider and a
   * custom provider's name (provider ANIRA_PROVIDER_CUSTOM beside its provider id), its
   * domain field not read. A custom engine (ANIRA_ENGINE_CUSTOM beside an engine id) has
   * no row here: its rows are its pipeline's (anira_pipeline_capabilities_edge). On a
   * match the backend's rows are finished (a device provider's memory kind, asked as
   * anira_capabilities_edges asks it, for this backend alone) and the row is copied into
   * *edge, min(edge->struct_size, the library's record size) bytes, as the enumerators
   * write a row. The baseline record ends with to_provider_id: a struct_size below it is
   * refused, and a newer header's tail fields beyond the library's record stay as the
   * caller set them.
   *
   * @param capabilities The capabilities.
   * @param edge In: the two ends of the edge asked for (ANIRA_EDGE_INFO_INIT, then the
   *   from_* and to_* fields of each end); out: the row, written within the caller's
   *   struct_size.
   * @returns ANIRA_OK with the row; ANIRA_ERROR_EDGE_UNREACHABLE when the registry has no
   *   row with those ends (*edge untouched: two domain ends, two backend ends, a backend
   *   the capabilities do not list, a domain other than the host's);
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL argument or a struct_size below the baseline
   *   record. A failed status throws an AniraError.
   * Thread: [thread-safe]
   */
  anira_capabilities_edge(capabilities: number, edge: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_capabilities_edge(capabilities, edge),
      'anira_capabilities_edge'
    )
  }

  /**
   * What this build compiled in, without a context: every engine with an adapter, on
   * ANIRA_PROVIDER_CPU, in anira_engine order. Whether a backend is usable here is
   * anira_capabilities_backends on a probed context.
   *
   * @param element_size sizeof(anira_backend_id) of the caller's header, the stride of
   *   out.
   * @param count In: the capacity of out in elements; out: the number of backends.
   * @param out Receives the rows at the caller's stride, or NULL to ask for the count
   *   only.
   * @returns ANIRA_OK, ANIRA_INCOMPLETE for a short buffer, or
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL count or an element_size below the
   *   struct_size slot. A failed status throws an AniraError.
   * Thread: [thread-safe]
   */
  anira_enabled_engines(element_size: number, count: number, out: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_enabled_engines(element_size, count, out),
      'anira_enabled_engines'
    )
  }

  /**
   * The size in bytes of a tensor's byte image under the edges this context probed
   * (section 7): the dense encoding, num_elements times the element size, in this
   * pre-release.
   *
   * @param context The handle.
   * @param num_elements Elements of the tensor.
   * @param dtype The element type.
   * @returns The byte count, 0 for a NULL context or a dtype without a size.
   * Thread: [thread-safe]
   */
  anira_context_byte_image_bytes(
    context: number,
    num_elements: bigint,
    dtype: number
  ): bigint {
    const m = this.module
    const raw =
      m._anira_context_byte_image_bytes(context, num_elements, dtype)
    return BigInt.asUintN(64, raw)
  }

  /**
   * The steady clock in milliseconds, for deadlines and submit timestamps; the same clock
   * as anira_now_ns.
   *
   * @returns Milliseconds since an unspecified steady epoch.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_now_ms(): number {
    const m = this.module
    return m._anira_now_ms()
  }

  /**
   * The steady clock in nanoseconds; the one allowlisted 64-bit return on an
   * ANIRA_NONBLOCKING declaration.
   *
   * @returns Nanoseconds since an unspecified steady epoch.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_now_ns(): bigint {
    const m = this.module
    return BigInt.asUintN(64, m._anira_now_ns())
  }

  /**
   * Stops and joins the core's inference threads and its log drain thread and flushes the
   * queue, for a static embedding that is about to be unloaded (called from clap_deinit
   * or ExitDll). Idempotent, never creates the core, and effective only when no context
   * and no handler exist in this copy: otherwise nothing happens, so one client of a
   * shared library cannot silence another's sessions. A plugin must destroy its handlers,
   * then its contexts, before its host unloads it (its instance teardown or module-exit
   * entry point), and never from its own static destructors or DllMain, which run inside
   * the unload under the loader lock. On ELF and Mach-O the library-unload hook is the
   * backstop for a host that unloads with a handler alive: it joins an idle pool; with an
   * inference in flight it tells the threads to stop, waits up to two seconds for them to
   * leave their loops and for the inferences, and when one is still running (it can never
   * finish while the unload holds the loader lock) writes 'anira: the library is being
   * unloaded while an inference is still running (N in flight, M inference threads not
   * stopped); ...' to stderr and aborts instead of hanging. At process exit it waits
   * without a bound. Windows has no such hook: destroy the handlers and call this from
   * the module-exit entry point.
   *
   * @returns ANIRA_OK (also without a core); ANIRA_ERROR_INVALID_STATE while a context or
   *   a handler lives. A failed status throws an AniraError.
   * Thread: [main-thread & !loader-lock]
   */
  anira_shutdown(): number {
    const m = this.module
    return checkStatus(m, m._anira_shutdown(), 'anira_shutdown')
  }

  /**
   * Frees the core when nothing uses it: no context, no handler, no thread of anira's
   * thread groups, no user-driven inference thread and, on WebAssembly, no inference loop
   * still running. Never blocks; the unload hook's call, after it stopped the thread
   * groups (see anira_shutdown for an unload with an inference in flight).
   *
   * @returns Nonzero when the core was freed.
   * Thread: [main-thread]
   */
  anira_release_core_if_idle(): boolean {
    const m = this.module
    return m._anira_release_core_if_idle() !== 0
  }

  /**
   * Whether this copy of anira holds a core.
   *
   * @returns Nonzero while the core exists.
   * Thread: [thread-safe]
   */
  anira_has_core(): boolean {
    const m = this.module
    return m._anira_has_core() !== 0
  }

  /**
   * Creates an inference thread bound to the core's run lists, a host thread of the group
   * of its classes, counted among the threads that serve them from its making (the Hard
   * reserve's threads, the route of NORMAL work; a count that leaves the Hard handlers
   * covering every such thread logs the reserve's Warning,
   * anira_contract_async_set_policy) and keeping the core until its destroy: the realtime
   * group's for a thread that serves REALTIME work (alone or with NORMAL), the normal
   * group's for a thread of ANIRA_THREAD_NORMAL alone. It waits for work by the idle wait
   * of the group whose threads run its work, as the core reconciled it (the first
   * user's), and anira_inference_thread_start gives it that group's OS class and its own
   * group's name. That group is its own, or under ANIRA_THREADS_SHARED the other one. The
   * classes are read against the core's groups as they are now. Nothing runs until
   * anira_inference_thread_start or anira_inference_thread_run_loop. Every Hard handler's
   * work is REALTIME; NORMAL work is the Async NORMAL handlers' jobs, which a thread that
   * serves NORMAL alone takes. A thread of both classes takes REALTIME work first, and
   * NORMAL work only while no thread serves NORMAL alone (anira's normal threads, a
   * host's NORMAL thread; under a realtime ANIRA_THREADS_SHARED none does, since such a
   * thread takes the REALTIME work too): then every thread that serves REALTIME work
   * takes NORMAL work behind it, within the Hard reserve
   * (anira_contract_async_set_policy), so that a thread woken for a job always finds one
   * it may run.
   *
   * @param context The context whose core the thread serves.
   * @param classes The work the thread serves: ANIRA_THREAD_REALTIME,
   *   ANIRA_THREAD_NORMAL, or both ORed (REALTIME work first); never implied. The class of
   *   a group set to ANIRA_THREADS_SHARED rides with the other: a NORMAL thread serves
   *   REALTIME work under a realtime SHARED, a REALTIME thread NORMAL work under a normal
   *   SHARED.
   * @returns What the entry writes to out. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_inference_thread_create(context: number, classes: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_inference_thread_create(context, classes, out_, err),
        'anira_inference_thread_create',
        err
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Runs the inference loop on the calling thread until anira_inference_thread_stop; sets
   * has_exited on return. The caller's thread is an inference thread while it is inside.
   *
   * @param thread The object.
   * Thread: [inference-thread]
   */
  anira_inference_thread_run_loop(thread: number): void {
    const m = this.module
    m._anira_inference_thread_run_loop(thread)
  }

  /**
   * One step of the loop: takes one chunk from the run list and runs it, if one may start
   * now. One object serves one caller at a time: a call on an object whose own loop runs
   * (anira_inference_thread_start, _run_loop), or from a second thread while the first is
   * inside its pick, takes nothing and returns 0. The pick is allocation-free; the engine
   * call and host callbacks may allocate and block. A thread's first call may allocate
   * what its platform allocates at a thread's first access to the library's thread-local
   * storage (an Apple dynamic library, a dlopen'ed library on glibc); later calls do not,
   * but on glibc one may once after the process loaded or unloaded another library with
   * thread-local storage.
   *
   * @param thread The object.
   * @returns Nonzero when a chunk was run; 0 when none may start now (a hybrid offer the
   *   driver thread claimed first included), beside the object's own loop, and for a second
   *   caller of the object at once.
   * Thread: [inference-thread]
   */
  anira_inference_thread_execute(thread: number): boolean {
    const m = this.module
    return m._anira_inference_thread_execute(thread) !== 0
  }

  /**
   * Spawns a thread that runs the loop: natively an OS thread of its group (the classes
   * it serves, anira_inference_thread_create), named and scheduled as the group's own
   * threads: "anira-realtime" at the real-time OS class (where granted) for a thread that
   * serves REALTIME work, "anira-normal" at the normal class for one that serves NORMAL
   * work alone; a loop on the host's own thread (anira_inference_thread_run_loop,
   * anira_inference_thread_execute) keeps the host's. This call waits for the thread
   * until it is inside the loop, so a prepare that warms up (its pass needs a thread in
   * its loop) finds it serving; on WebAssembly a Wasm Worker on the module's memory,
   * which imports the context's worker module (anira_em_context_config_set_worker_module)
   * first and enters the loop after this call returned. A second start while the loop
   * runs, and an operating system or browser that refuses the thread, are returned, never
   * silent: is_running stays 0 then.
   *
   * @param thread The object.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL thread;
   *   ANIRA_ERROR_INVALID_STATE when it is already running; ANIRA_ERROR_OUT_OF_MEMORY when
   *   the operating system refused to create the thread (a thread limit or its stack). A
   *   failed status throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_inference_thread_start(thread: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_inference_thread_start(thread, err),
        'anira_inference_thread_start',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Requests the loop to exit and joins the thread anira_inference_thread_start started
   * (WebAssembly: waits up to 5 s for its Wasm Worker to leave the loop, then terminates
   * it, inside its loop if it has not left: an engine call that does not return; the
   * thread then counts as out of its loop for every wait and warm-up, and
   * anira_inference_thread_has_exited answers nonzero; a Worker still booting, its
   * module's import or its engines' init in flight, is never terminated there: the stop
   * cancels its boot and returns, the Worker finishes the boot without entering the loop,
   * and a main-thread timer frees its region once it is done, terminating one that has
   * not finished within 10 s and leaving its region allocated). A loop the host runs
   * itself (anira_inference_thread_run_loop) is asked to return only; poll
   * anira_inference_thread_has_exited.
   *
   * @param thread The object.
   * Thread: [main-thread]
   */
  anira_inference_thread_stop(thread: number): void {
    const m = this.module
    m._anira_inference_thread_stop(thread)
  }

  /**
   * Nonzero once a run of the loop returned, or (WebAssembly) once
   * anira_inference_thread_stop terminated its Worker inside the loop (a shared-memory
   * atomic, readable from every WebAssembly instance); required before
   * anira_inference_thread_destroy on WebAssembly.
   *
   * @param thread The object.
   * @returns Nonzero after the loop returned, or after anira_inference_thread_stop
   *   terminated its Worker inside the loop; 0 before it ran and while it runs.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_inference_thread_has_exited(thread: number): boolean {
    const m = this.module
    return m._anira_inference_thread_has_exited(thread) !== 0
  }

  /**
   * Nonzero once a stop was requested.
   *
   * @param thread The object.
   * @returns The stop flag.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_inference_thread_should_exit(thread: number): boolean {
    const m = this.module
    return m._anira_inference_thread_should_exit(thread) !== 0
  }

  /**
   * Nonzero while the loop is running (native: the OS thread exists and has not returned;
   * WebAssembly: between start and stop, the Wasm Worker's import included).
   *
   * @param thread The object.
   * @returns The running flag.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_inference_thread_is_running(thread: number): boolean {
    const m = this.module
    return m._anira_inference_thread_is_running(thread) !== 0
  }

  /**
   * Destroys a stopped object. Native: stops and joins first if the caller did not.
   * WebAssembly: refused with one Error record unless has_exited (the Worker may still be
   * inside the loop). It no longer counts among the threads that serve its classes: a
   * thread that served REALTIME work may leave the Hard handlers covering every such
   * thread, which logs the reserve's Warning (anira_contract_async_set_policy). A destroy
   * that fails (natively, at the join) leaves the object as it was: destroy it again.
   *
   * @param thread The object; NULL is a no-op.
   * Thread: [main-thread]
   */
  anira_inference_thread_destroy(thread: number): void {
    const m = this.module
    m._anira_inference_thread_destroy(thread)
  }

  /**
   * The realtime threads anira runs in this copy now: a group's threads exist while a
   * session that runs on them does, so 0 before the first prepare of a handler whose work
   * they run, and under a count of 0 or ANIRA_THREADS_SHARED (on WebAssembly a group with
   * threads of its own starts with the first context that asks for them). Host threads
   * (anira_inference_thread_create) are not counted.
   *
   * @returns The realtime threads' count.
   * Thread: [thread-safe]
   */
  anira_num_realtime_threads(): number {
    const m = this.module
    return m._anira_num_realtime_threads() >>> 0
  }

  /**
   * The normal threads anira runs in this copy now: 0 before the first prepare of a
   * handler whose work they run (NORMAL work, or REALTIME work under a realtime
   * ANIRA_THREADS_SHARED, so a host of Hard handlers alone has none; on WebAssembly a
   * group of their own starts with the first context that asks for them, its Workers
   * booting from then on), and under a count of 0 or ANIRA_THREADS_SHARED. Host threads
   * (anira_inference_thread_create) are not counted.
   *
   * @returns The normal threads' count.
   * Thread: [thread-safe]
   */
  anira_num_normal_threads(): number {
    const m = this.module
    return m._anira_num_normal_threads() >>> 0
  }

  /**
   * The element type the ring stores: the ring dtype the host declared for the slot on
   * the Hard contract (anira_contract_hard_set_ring_dtype), the spec's dtype when nothing
   * was declared. The two differ only where the contract names another dtype, which a
   * processor that converts goes with; every data accessor states the dtype it believes
   * it is reading or writing.
   *
   * @param ring A ring of the processor context, or NULL.
   * @returns The ring's dtype; 0, which is no dtype, for a NULL ring.
   * Thread: [driver-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_ring_dtype(ring: number): number {
    const m = this.module
    return m._anira_ring_dtype(ring) >>> 0
  }

  /**
   * The channel count of the ring: the extent of the Channel axis of its Streamed tensor
   * spec, 1 without one.
   *
   * @param ring A ring of the processor context, or NULL.
   * @returns The number of channels; 0 for a NULL ring.
   * Thread: [driver-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_ring_num_channels(ring: number): number {
    const m = this.module
    return m._anira_ring_num_channels(ring) >>> 0
  }

  /**
   * The unread elements of one channel.
   *
   * @param ring A ring of the processor context, or NULL.
   * @param channel The channel, below anira_ring_num_channels.
   * @returns The count; 0 for a NULL ring, and 0 with ANIRA_ERROR_INVALID_ARGUMENT
   *   recorded in anira_handler_rt_error for a channel out of range.
   * Thread: [driver-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_ring_available(ring: number, channel: number): number {
    const m = this.module
    return m._anira_ring_available(ring, channel) >>> 0
  }

  /**
   * The consumed elements of one channel the ring still retains as history: what
   * anira_ring_peek_past_block can address. 0 right after prepare or reset, growing as
   * elements are popped, bounded by the ring's capacity.
   *
   * @param ring A ring of the processor context, or NULL.
   * @param channel The channel, below anira_ring_num_channels.
   * @returns The count; 0 for a NULL ring, and 0 with ANIRA_ERROR_INVALID_ARGUMENT
   *   recorded in anira_handler_rt_error for a channel out of range.
   * Thread: [driver-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_ring_available_past(ring: number, channel: number): number {
    const m = this.module
    return m._anira_ring_available_past(ring, channel) >>> 0
  }

  /**
   * Pops count elements of one channel into out, oldest first. Exactly count elements are
   * written: those beyond the available ones are value-initialised (zero).
   *
   * @param ring An input ring of the processor context, or NULL.
   * @param channel The channel, below anira_ring_num_channels.
   * @param out Room for count elements of dtype, packed.
   * @param dtype The dtype of the memory at out; it must be anira_ring_dtype(ring).
   * @param count Elements to pop.
   * @returns count; 0 with nothing popped and nothing written for a NULL ring, a NULL out
   *   with a count above 0 (ANIRA_ERROR_INVALID_ARGUMENT recorded), a channel out of range
   *   (ANIRA_ERROR_INVALID_ARGUMENT recorded) or a dtype that is not the ring's
   *   (ANIRA_ERROR_CONFIG recorded in anira_handler_rt_error with one latched record;
   *   nothing converts).
   * Thread: [driver-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_ring_pop_block(
    ring: number,
    channel: number,
    out: number,
    dtype: number,
    count: number
  ): number {
    const m = this.module
    return m._anira_ring_pop_block(ring, channel, out, dtype, count) >>> 0
  }

  /**
   * Copies the count most recently consumed elements of one channel into out without
   * popping, oldest first, so that out[count - 1] is the element popped last: the
   * receptive field of a model whose window is longer than its hop. The range is not
   * checked against anira_ring_available_past: history the ring never held reads as zero
   * after prepare or reset.
   *
   * @param ring An input ring of the processor context, or NULL.
   * @param channel The channel, below anira_ring_num_channels.
   * @param out Room for count elements of dtype, packed.
   * @param dtype The dtype of the memory at out; it must be anira_ring_dtype(ring).
   * @param count Elements of history to copy.
   * @returns count; 0 with nothing written under the refusals of anira_ring_pop_block.
   * Thread: [driver-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_ring_peek_past_block(
    ring: number,
    channel: number,
    out: number,
    dtype: number,
    count: number
  ): number {
    const m = this.module
    return m._anira_ring_peek_past_block(ring, channel, out, dtype, count) >>> 0
  }

  /**
   * Pushes count elements into one channel. A full ring overwrites its oldest elements;
   * anira sizes an output ring so that the hop of every submitted chunk always fits.
   *
   * @param ring An output ring of the processor context, or NULL.
   * @param channel The channel, below anira_ring_num_channels.
   * @param in_ count elements of dtype, packed.
   * @param dtype The dtype of the memory at in; it must be anira_ring_dtype(ring).
   * @param count Elements to push.
   * @returns count; 0 with nothing pushed for a NULL ring, a NULL in with a count above 0
   *   (ANIRA_ERROR_INVALID_ARGUMENT recorded), a channel out of range
   *   (ANIRA_ERROR_INVALID_ARGUMENT recorded) or a dtype that is not the ring's
   *   (ANIRA_ERROR_CONFIG recorded in anira_handler_rt_error with one latched record;
   *   nothing converts).
   * Thread: [driver-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_ring_push_block(
    ring: number,
    channel: number,
    in_: number,
    dtype: number,
    count: number
  ): number {
    const m = this.module
    return m._anira_ring_push_block(ring, channel, in_, dtype, count) >>> 0
  }

  /**
   * Pushes count copies of one element into one channel.
   *
   * @param ring An output ring of the processor context, or NULL.
   * @param channel The channel, below anira_ring_num_channels.
   * @param value One element of dtype.
   * @param dtype The dtype of the element at value; it must be anira_ring_dtype(ring).
   * @param count Copies to push.
   * @returns count; 0 with nothing pushed under the refusals of anira_ring_push_block (a
   *   NULL value is the NULL in).
   * Thread: [driver-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_ring_push_fill(
    ring: number,
    channel: number,
    value: number,
    dtype: number,
    count: number
  ): number {
    const m = this.module
    return m._anira_ring_push_fill(ring, channel, value, dtype, count) >>> 0
  }

  /**
   * Drops up to count unread elements of one channel; they become history like popped
   * ones. No element crosses the call, so it takes no dtype and has no dtype refusal.
   *
   * @param ring An input ring of the processor context, or NULL.
   * @param channel The channel, below anira_ring_num_channels.
   * @param count Unread elements to drop.
   * @returns The elements dropped, at most the available ones; 0 for a NULL ring, and 0
   *   with ANIRA_ERROR_INVALID_ARGUMENT recorded in anira_handler_rt_error for a channel
   *   out of range.
   * Thread: [driver-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_ring_discard(ring: number, channel: number, count: number): number {
    const m = this.module
    return m._anira_ring_discard(ring, channel, count) >>> 0
  }

  /**
   * Pops num_batches overlapping windows of one channel: window b lands at out + offset +
   * b * (num_new + num_old) and holds the num_old most recently consumed elements
   * followed by num_new freshly popped ones, the batched sliding-window layout a model
   * with an input shape [num_batches, ..., num_new + num_old] expects. It pops
   * num_batches * num_new elements in all; with num_batches 1 and offset 0 it is
   * anira_ring_peek_past_block followed by anira_ring_pop_block.
   *
   * @param ring An input ring of the processor context, or NULL.
   * @param channel The channel, below anira_ring_num_channels.
   * @param out The base of the destination, in elements of dtype: room for offset +
   *   num_batches * (num_new + num_old) elements.
   * @param dtype The dtype of the memory at out; it must be anira_ring_dtype(ring).
   * @param num_new Freshly popped elements per window.
   * @param num_old Elements of history ahead of them per window.
   * @param offset Elements to skip at out before the first window.
   * @param num_batches The number of windows.
   * @returns The elements written, num_batches * (num_new + num_old); 0 with nothing
   *   popped and nothing written under the refusals of anira_ring_pop_block.
   * Thread: [driver-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_ring_pop_windows(
    ring: number,
    channel: number,
    out: number,
    dtype: number,
    num_new: number,
    num_old: number,
    offset: number,
    num_batches: number
  ): number {
    const m = this.module
    const raw =
      m._anira_ring_pop_windows(
        ring,
        channel,
        out,
        dtype,
        num_new,
        num_old,
        offset,
        num_batches
      )
    return raw >>> 0
  }

  /**
   * Fills out with what the tensor of an input slot is: the anira_role of its spec, the
   * same answer in all four phases. It is the first question of a processor about a slot
   * it does not know from its model config: a Streamed tensor has a ring in pre_process
   * (anira_processor_input_ring) and a model end, a Static and a State tensor have their
   * model end only (anira_processor_input_tensor). Every context accessor answers the
   * same way: a status, an out-parameter filled on ANIRA_OK and reset on anything else,
   * and every status but ANIRA_OK recorded in anira_handler_rt_error with one latched
   * record per kind naming the entry, the slot and the phase, since asking for what a
   * slot does not have is the processor's bug and not an answer. A NULL ctx and a ctx
   * without a frame name no handler to record into.
   *
   * @param ctx The context the phase callback received.
   * @param slot The tensor's position in the model config's input list, below num_inputs.
   * @returns What the entry writes to out. A failed status throws an AniraError.
   * Thread: [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_processor_input_role(ctx: number, slot: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_processor_input_role(ctx, slot, out_),
        'anira_processor_input_role'
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Fills out with what the tensor of an output slot is: the anira_role of its spec, the
   * same answer in all four phases. A Streamed tensor has a ring in post_process
   * (anira_processor_output_ring) and a model end, a Static and a State tensor have their
   * model end only (anira_processor_output_tensor).
   *
   * @param ctx The context the phase callback received.
   * @param slot The tensor's position in the model config's output list, below
   *   num_outputs.
   * @returns What the entry writes to out. A failed status throws an AniraError.
   * Thread: [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_processor_output_role(ctx: number, slot: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_processor_output_role(ctx, slot, out_),
        'anira_processor_output_role'
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Fills out with the ring of an input slot: the ring of a Streamed tensor in
   * ANIRA_PHASE_PRE_PROCESS, the one phase that moves the input rings. The pointer is
   * valid until the callback returns, and the processor advances the ring through the
   * anira_ring accessors. In every other case the slot has no ring here, and asking for
   * one is the processor's bug: a tensor of another role has none (ask
   * anira_processor_input_role first, or know the slot from the model config), no input
   * ring is handed out in another phase than pre_process, and an Async job's window has
   * none (its host end is a view: anira_processor_input_view).
   *
   * @param ctx The context the phase callback received.
   * @param slot The tensor's position in the model config's input list, below num_inputs.
   * @returns What the entry writes to out. A failed status throws an AniraError.
   * Thread: [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_processor_input_ring(ctx: number, slot: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_processor_input_ring(ctx, slot, out_),
        'anira_processor_input_ring'
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Fills out with the ring of an output slot: the ring of a Streamed tensor in
   * ANIRA_PHASE_POST_PROCESS, the one phase that moves the output rings; valid until the
   * callback returns. A tensor of another role has no ring, no output ring is handed out
   * in another phase, and an Async job's window has none (anira_processor_output_view):
   * asking is the processor's bug, as for anira_processor_input_ring.
   *
   * @param ctx The context the phase callback received.
   * @param slot The tensor's position in the model config's output list, below
   *   num_outputs.
   * @returns What the entry writes to out. A failed status throws an AniraError.
   * Thread: [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_processor_output_ring(ctx: number, slot: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_processor_output_ring(ctx, slot, out_),
        'anira_processor_output_ring'
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Fills out with the model end of an input slot: the tensor the engine binds, in the
   * spec's shape, memory owned by anira in the slot's host domain (readable from the
   * descriptor's domain field), for the processor to write. Available in
   * ANIRA_PHASE_PRE_PROCESS for a Streamed and a Static input (every Static input is
   * already materialised there; a State input has no host end and is fed after
   * pre_process, so there is no model end to hand out), and in
   * ANIRA_PHASE_BEFORE_INFERENCE for a tensor of every role, State included: there every
   * State input is already fed from the handler's state value, a processor may read or
   * alter it, and what it leaves is what the engine gets. Asking in after_inference or
   * post_process, which expose the model's outputs, or for a State input in pre_process,
   * is the processor's bug. The descriptor is built by this call over the memory the
   * tensor has right now; an engine may swap that memory between two inferences, so a
   * processor asks again in every callback and keeps neither the descriptor nor its data
   * pointer across calls.
   *
   * @param ctx The context the phase callback received.
   * @param slot The tensor's position in the model config's input list, below num_inputs.
   * @param out The caller's record, filled with a borrowed descriptor (release NULL); an
   *   all-zero record, which reads as dtype 0, whenever the status is not ANIRA_OK.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_STATE, recorded in anira_handler_rt_error with
   *   one latched record naming the entry, the slot and the phase, in a phase that does not
   *   expose the model's inputs (after_inference, post_process, reset) and for a State
   *   input in pre_process. ANIRA_ERROR_INVALID_ARGUMENT for a NULL ctx, a ctx without a
   *   frame, a NULL out, or a slot at or beyond num_inputs; the NULL out and the slot out
   *   of range are recorded too. A failed status throws an AniraError.
   * Thread: [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_processor_input_tensor(ctx: number, slot: number, out: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_processor_input_tensor(ctx, slot, out),
      'anira_processor_input_tensor'
    )
  }

  /**
   * Fills out with the model end of an output slot: the tensor the engine wrote, in the
   * spec's shape, memory owned by anira in the slot's host domain. Available in
   * ANIRA_PHASE_AFTER_INFERENCE for a tensor of every role, State included (there a State
   * output is not yet captured: what the processor leaves in it is what the next
   * inference is fed), and in ANIRA_PHASE_POST_PROCESS for a Streamed and a Static output
   * (a State output was captured ahead of post_process and has no host end). Asking in
   * pre_process or before_inference, or for a State output in post_process, is the
   * processor's bug. A chunk that completed without an inference (dropped, failed) reads
   * as zeros. The descriptor is built by this call and is not kept across calls, as for
   * anira_processor_input_tensor.
   *
   * @param ctx The context the phase callback received.
   * @param slot The tensor's position in the model config's output list, below
   *   num_outputs.
   * @param out The caller's record, filled with a borrowed descriptor (release NULL); an
   *   all-zero record, which reads as dtype 0, whenever the status is not ANIRA_OK.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_STATE, recorded, in a phase that does not
   *   expose the model's outputs (pre_process, before_inference, reset) and for a State
   *   output in post_process; ANIRA_ERROR_INVALID_ARGUMENT under the refusals of
   *   anira_processor_input_tensor, against num_outputs. A failed status throws an
   *   AniraError.
   * Thread: [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_processor_output_tensor(ctx: number, slot: number, out: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_processor_output_tensor(ctx, slot, out),
      'anira_processor_output_tensor'
    )
  }

  /**
   * Fills out with the view of an input slot under an Async contract: the host end a
   * processor's pre_process reads, the part of the job's tensor the chunk's window reads,
   * in ANIRA_PHASE_PRE_PROCESS. A Streamed input's view is the window's span of the
   * slot's stream (its overlap ahead of its hop) clipped to the job: a window that starts
   * ahead of the job's first element (the zero history of a job's first window) has a
   * view shorter than its model end, at offset above 0, and a window past the job's end
   * (a tail flush) a view of a Time extent 0; a continued job's
   * (ANIRA_JOB_STREAM_CONTINUE) is the window's span of its stream's ring (anira's
   * memory, time-major), clipped to the stream likewise, which the windows of other jobs
   * read too: the processor reads an input's view and never writes it. A Buffer input's
   * view, in a model without a Streamed tensor (one inference per job), is the job's
   * whole tensor at offset 0 (shorter than its model end where ANIRA_PAD_ZEROS padded the
   * job). The model end (anira_processor_input_tensor) is zeros outside the part the view
   * fills when pre_process starts; the processor writes that part, in the spec's dtype,
   * converting from the view's (anira_handler_submit takes a tensor of another dtype than
   * the spec's for a slot with a view when the processor fills pre_process; anira never
   * converts), and anira_processor_default_pre_process copies a view of the spec's dtype.
   * A filled pre_process owns every slot with a view: none is bound in place, every one
   * staged (anira_ticket_info.input_copies). A Static input, a State input and a Buffer
   * input beside a Streamed tensor have no view: anira materialises them into every
   * window ahead of pre_process. The descriptor is built by this call over the job's
   * memory and is the processor's to read until the callback returns, never to write.
   *
   * @param ctx The context the phase callback received.
   * @param slot The tensor's position in the model config's input list, below num_inputs.
   * @param out The caller's record, filled with a borrowed descriptor of the job's memory
   *   (release NULL): the host's dtype, its planes or its memory with the byte offset moved
   *   to the view's first element, its strides written out, the Time extent the window
   *   reads; an all-zero record whenever the status is not ANIRA_OK.
   * @returns What the entry writes to offset. A failed status throws an AniraError.
   * Thread: [inference-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_processor_input_view(ctx: number, slot: number, out: number): bigint {
    const m = this.module
    const sp = m.stackSave()
    try {
      const offset_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_processor_input_view(ctx, slot, out, offset_),
        'anira_processor_input_view'
      )
      return heap(m).HEAP64[offset_ >>> 3]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Fills out with the view of an output slot under an Async contract: the host end a
   * processor's post_process writes, the part of the job's destination the chunk's window
   * writes, in ANIRA_PHASE_POST_PROCESS. A Streamed output's view is the newest hop of
   * its model end at the window's stream position, from the job's head trim on
   * (anira_job_options_set_head_trim) and inside the destination: a window whose hop lies
   * ahead of the trim or past the destination has a view of a Time extent 0, and the
   * job's empty tensor is the view of an output it discards. A Buffer output's view, in a
   * model without a Streamed tensor, is the whole destination at offset 0 (the model
   * end's Time extent above it where ANIRA_PAD_ZEROS padded the job: the outputs trimmed
   * back). The processor fills the view from the model end
   * (anira_processor_output_tensor), converting to the view's dtype where it is not the
   * spec's, and anira_processor_default_post_process copies a view of the spec's dtype. A
   * filled post_process owns every slot with a view: none is bound in place. A Static
   * output, a State output and a Buffer output beside a Streamed tensor have no view:
   * anira captures them from the job's last window behind post_process.
   *
   * @param ctx The context the phase callback received.
   * @param slot The tensor's position in the model config's output list, below
   *   num_outputs.
   * @param out The caller's record, filled with a borrowed descriptor of the job's
   *   destination (release NULL), as anira_processor_input_view fills one; an all-zero
   *   record whenever the status is not ANIRA_OK.
   * @returns What the entry writes to offset. A failed status throws an AniraError.
   * Thread: [inference-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_processor_output_view(ctx: number, slot: number, out: number): bigint {
    const m = this.module
    const sp = m.stackSave()
    try {
      const offset_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_processor_output_view(ctx, slot, out, offset_),
        'anira_processor_output_view'
      )
      return heap(m).HEAP64[offset_ >>> 3]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Fills the chunk's continuity (D32), what its engine call carries too: its index in
   * its stream (a Hard session's chunks since its prepare or its last reset; an Async
   * job's window in its stream) and whether a break comes ahead of it (hops a Hard
   * session dropped under overload (no free chunk), or a chunk of it that found no room
   * on the run list, failed its pre_process or found no room in its call's batch (those
   * complete as zeros); a chunk that skips its inference after it was formed (a failed
   * before_inference, a stop) is no break the next chunk carries, and one that carried
   * the bit takes it along: no engine call sees that break, only this chunk's phases that
   * ran; the first window of the continued job that reports a loss of its stream
   * (anira_ticket_info.discontinuity: the first window behind a continued job of the
   * stream that ended cancelled or failed, the stream going on)). A processor that keeps
   * state of its own across chunks starts it over at a break, if it wants to; the
   * declared state carries on as the windows that ran left it. In every phase of a chunk;
   * a reset call, which runs on no chunk, answers 0 and 0.
   *
   * @param ctx The context the phase callback received.
   * @returns What the entry writes to sequence, discontinuity. A failed status throws an
   *   AniraError.
   * Thread: [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_processor_continuity(ctx: number): { sequence: number; discontinuity: boolean } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const sequence_ = stackSlot(m)
      const discontinuity_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_processor_continuity(ctx, sequence_, discontinuity_),
        'anira_processor_continuity'
      )
      return {
        sequence: heap(m).HEAPU32[sequence_ >>> 2],
        discontinuity: heap(m).HEAPU32[discontinuity_ >>> 2] !== 0,
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Fills the pair of the engine of the plan the chunk was submitted under
   * (anira_engine's pair rule): the value anira_processor_ctx.engine carries, and the id
   * anira_plan_info.engine_id carries for that plan, the reverse-URI id of a custom
   * engine beside ANIRA_ENGINE_CUSTOM, NULL for a built-in engine. The id out-parameter
   * may be NULL when the caller wants the value alone. The same answer in every phase of
   * a chunk. The string is anira's, valid for the duration of the callback.
   *
   * @param ctx The context the phase callback received.
   * @returns What the entry writes to engine, engine_id. A failed status throws an
   *   AniraError.
   * Thread: [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_processor_engine(ctx: number): { engine: number; engine_id: string | null } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const engine_ = stackSlot(m)
      const engine_id_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_processor_engine(ctx, engine_, engine_id_),
        'anira_processor_engine'
      )
      return {
        engine: heap(m).HEAPU32[engine_ >>> 2],
        engine_id: readCString(m, heap(m).HEAPU32[engine_id_ >>> 2]),
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The provider twin of anira_processor_engine: the pair of the provider of the plan the
   * chunk was submitted under (anira_plan_info.provider and provider_id), the name of a
   * custom provider beside ANIRA_PROVIDER_CUSTOM, NULL for a provider of the enum.
   *
   * @param ctx The context the phase callback received.
   * @returns What the entry writes to provider, provider_id. A failed status throws an
   *   AniraError.
   * Thread: [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_processor_provider(
    ctx: number
  ): { provider: number; provider_id: string | null } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const provider_ = stackSlot(m)
      const provider_id_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_processor_provider(ctx, provider_, provider_id_),
        'anira_processor_provider'
      )
      return {
        provider: heap(m).HEAPU32[provider_ >>> 2],
        provider_id: readCString(m, heap(m).HEAPU32[provider_id_ >>> 2]),
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The default pre_process, for a processor that wants it ("call super"): for every
   * Streamed input it pops one hop per channel from the ring into the model tensor, which
   * it reads as packed row-major memory: channel c of a tensor of n elements per channel
   * starts at element c * n. Where n is the hop (the chunk's: a flexible window's varies
   * per chunk), that is the plain pop. Where n is above the hop, the receptive field of a
   * sliding-window model, the n minus hop elements at the head of the channel are the
   * ring's history (anira_ring_peek_past_block) and the hop is popped behind them. It
   * never touches a tensor of another role. Under an Async contract a job's window has
   * views instead of rings: the default copies every input's view
   * (anira_processor_input_view) into its model end at the view's offset, a view the
   * engine reads in place excepted, the model end's elements outside it being zeros
   * already. Real-time by construction: no allocation, no lock, no system call. anira
   * runs it itself, once per chunk, when the processor's pre_process slot is NULL (or the
   * pipeline has no processor).
   *
   * @param ctx The context the processor's pre_process received.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL ctx or a ctx of another
   *   phase than ANIRA_PHASE_PRE_PROCESS; ANIRA_ERROR_CONFIG when the ring dtype of a
   *   Streamed input is not its tensor's dtype (under an Async contract, a view's dtype),
   *   with that tensor untouched and the others filled (nothing converts: a processor that
   *   declared another ring dtype pops that ring itself, one handed a job's tensor of
   *   another dtype converts its view). The status is returned, never recorded by the
   *   default itself: a processor that returns it fails the chunk with it. A failed status
   *   throws an AniraError.
   * Thread: [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_processor_default_pre_process(ctx: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_processor_default_pre_process(ctx),
      'anira_processor_default_pre_process'
    )
  }

  /**
   * The default post_process, for a processor that wants it ("call super"): for every
   * Streamed output it pushes one hop per channel from the model tensor, read as packed
   * row-major memory, into the ring, in the layout anira_processor_default_pre_process
   * gives an input: channel c's window starts at element c * window (the tensor's
   * elements per channel) and its newest hop is the window's tail, so the last hop of
   * each channel's window is pushed. An output without an overlap is a window of one hop,
   * pushed whole; with an overlap the head of the window answers older positions of the
   * stream and is not pushed. It never touches a tensor of another role. Under an Async
   * contract the default copies every output's model end, from the view's offset, into
   * its view (anira_processor_output_view), a view the engine wrote in place excepted.
   * Real-time by construction. anira runs it itself, once per chunk, when the processor's
   * post_process slot is NULL (or the pipeline has no processor).
   *
   * @param ctx The context the processor's post_process received.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL ctx or a ctx of another
   *   phase than ANIRA_PHASE_POST_PROCESS; ANIRA_ERROR_CONFIG when the ring dtype of a
   *   Streamed output is not its tensor's dtype (under an Async contract, a view's dtype),
   *   with that ring untouched and the others pushed. The status is returned, never
   *   recorded by the default itself: a processor that returns it fails the chunk with it.
   *   A failed status throws an AniraError.
   * Thread: [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_processor_default_post_process(ctx: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_processor_default_post_process(ctx),
      'anira_processor_default_post_process'
    )
  }

  /**
   * Creates an empty pipeline. A pipeline holds exactly one inference stage
   * (anira_pipeline_add_inference) and at most one processor, the custom pre- and
   * post-processing (anira_pipeline_add_processor). Value-like: copied by
   * anira_handler_create, destroyable right after; the copy shares the carrier of the
   * processor and the custom engines added to it.
   *
   * @returns What the entry writes to out. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_pipeline_create(): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(m, m._anira_pipeline_create(out_, err), 'anira_pipeline_create', err)
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Adds the inference stage: the variants and the candidate backends. A variant is a
   * model of the stage's one form: the variants differ in what they compute (other
   * weights, another training of one architecture) and in nothing the stream can see, so
   * one handler loads and measures them together, runs them in one stream and switches
   * between them while audio runs, as it switches backends (anira_handler_set_plan). The
   * form rule, checked at anira_handler_create on the configurations alone and at
   * anira_handler_prepare under the contract (ANIRA_ERROR_CONFIG naming the variant, the
   * property and both values, and for a tensor's property the side, the slot and the
   * tensor's canonical name): every variant has the first one's number of tensors per
   * side and, at every position, its role, canonical name, dtype, resolved extents,
   * channel count, window in effect (minimum, maximum, overlap and the window it runs
   * at), hop and Time axis; its anchor and the range of anchor hops a call may run; its
   * State pairs; whether its handler is exclusive (a stateful model or a declared State
   * pair); and, unless the handler is exclusive, its max_instances. The comparison is on
   * the resolved quantities, so two files that spell one window differently are variants;
   * max_instances alone is compared as declared, before the pool resolves it
   * (ANIRA_INSTANCES_AUTO matches ANIRA_INSTANCES_AUTO alone): the latency is computed
   * for one instance count, and a variant with fewer instances would run below it. An
   * exclusive handler runs one inference at a time whatever its variants declare, so the
   * value is not compared there. Free per variant: its model entries (engines, providers,
   * files or bytes), their layouts and tensor binding names, its extensions,
   * default_engine and default_provider and the internal latency. A model of another form
   * is another handler. One difference only warns: the handler reports the largest
   * internal latency per output over the variants, and a variant with less plays that
   * many samples early (one Warning at prepare naming the variants and the figures). One
   * plan is compiled per variant, model entry of that variant and candidate that names
   * its engine and a provider it accepts (anira_handler_prepare; the plan table is in
   * variant order, then entry order and, within an entry, candidate order, an equal
   * provider once), so one entry under two providers of its engine is two plans, and two
   * variants on one backend are two plans, which anira_handler_set_plan switches between;
   * a candidate without an entry is not a plan and not an error; a variant whose entries
   * match no candidate is ANIRA_ERROR_CONFIG at anira_handler_create, naming the variant.
   * Every variant stays loaded for as long as the handler is prepared. The structure of
   * every variant (axes, roles, windows, layouts, the engines of the named candidates
   * against this build, the extensions on the model and its specs) is checked at
   * anira_handler_create; the contract rules at prepare. A custom engine is part of this
   * inference stage and never a processor of its own: it is one more implementation a
   * candidate's engine_id resolves to, added to the pipeline with
   * anira_pipeline_add_engine (before or after this call), and its call runs in
   * ANIRA_PHASE_INFERENCE like a built-in engine's; an entry whose id no engine of the
   * pipeline serves is ANIRA_ERROR_NOT_SUPPORTED at anira_handler_create: every custom
   * id, anira.v2.custom included, needs an engine on the pipeline.
   *
   * @param pipeline The pipeline.
   * @param variants The model configurations the stage may run, copied, in the order that
   *   numbers them (anira_plan_info.variant): one, or several models of one form.
   * @param num_variants The number of variants, at least 1.
   * @param candidates The candidate backends, copied, or NULL (with num_candidates 0) for
   *   the default set: every engine this build carries on ANIRA_PROVIDER_CPU, every custom
   *   engine an entry names (ANIRA_ENGINE_CUSTOM with its id), and every provider a model
   *   entry is pinned to, on that entry's engine, over the entries of every variant. Under
   *   it every entry is one plan: a pinned entry on its pin, a neutral one on its engine's
   *   home provider, ANIRA_PROVIDER_CPU for a built-in engine and for a custom engine that
   *   serves it (no providers list, or "cpu" in it), else the custom engine's first listed
   *   provider. Under the default set a model entry for an engine this build lacks is
   *   skipped, not refused, and a plan whose provider its engine cannot use here (a
   *   built-in engine's provider the context's capabilities lack, a custom engine's
   *   declared provider its query cleared) is dropped at anira_handler_create and
   *   anira_handler_prepare, with its entry when no plan of the entry is left; a variant
   *   left with no plan is ANIRA_ERROR_CONFIG. Name a candidate to have it checked: a named
   *   candidate the engine cannot serve here is refused. A candidate names a built-in
   *   engine by its value or a custom engine as ANIRA_ENGINE_CUSTOM with its id;
   *   ANIRA_ENGINE_NONE names no engine. A candidate's provider (a value of the enum, or
   *   ANIRA_PROVIDER_CUSTOM with a provider_id for a custom one; never ANIRA_PROVIDER_NONE)
   *   is what its plans run on: a model entry without a pin runs on it, a pinned entry on
   *   its pin alone (a candidate naming another provider skips it); its syntax is checked
   *   here (a known value on both axes and the pair rule of anira_engine and
   *   anira_provider), whether the engine serves it at anira_handler_create.
   * @param num_candidates The number of candidates; 0 with a NULL list.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL pipeline, a NULL or empty
   *   variant list, a NULL entry in it, a NULL candidates with num_candidates above 0, a
   *   candidate whose struct_size is below the record's head or unlike the first
   *   candidate's (the array's one stride), or a candidate whose engine is neither a
   *   built-in engine nor ANIRA_ENGINE_CUSTOM, whose provider is ANIRA_PROVIDER_NONE or no
   *   value of anira_provider, or whose pair breaks the pair rule of anira_engine and
   *   anira_provider (an id beside a value other than CUSTOM, CUSTOM without an id, an
   *   empty provider_id, a custom engine id without a '.'); ANIRA_ERROR_CONFIG for a second
   *   inference stage. A failed status throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_pipeline_add_inference(
    pipeline: number,
    variants: number,
    num_variants: number,
    candidates: number,
    num_candidates: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_pipeline_add_inference(
          pipeline,
          variants,
          num_variants,
          candidates,
          num_candidates,
          err
        ),
        'anira_pipeline_add_inference',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Sets the pipeline's one processor: the descriptor is copied into a refcounted
   * carrier, which the pipeline and every handler created from it share, and release
   * fires exactly once, when the last of them is destroyed, after every unprepare. One
   * registration, prepared per handler: every anira_handler_prepare calls the processor's
   * prepare with an anira_prepare_info and keeps the prepared pointer it hands back for
   * that handler, which its phase calls, its reset and its unprepare receive beside
   * user_data (two handlers of one pipeline never share a prepared pointer; user_data
   * they do). A pipeline holds at most one processor, and the processor owns every phase
   * it fills for every slot (it composes what it does not handle itself by calling the
   * default bodies); a second call is refused. The order relative to
   * anira_pipeline_add_inference means nothing. A refused call creates no carrier and
   * never calls release. The descriptor is 104 bytes on LP64 and 60 on ILP32 without
   * implicit padding; its slots, from the innermost level out: the four phases, reset,
   * prepare, unprepare, init, release; init runs once per registration, at the first
   * anira_handler_prepare of a handler of the pipeline, with an anira_init_info.
   *
   * @param pipeline The pipeline.
   * @param desc The processor; min(struct_size, sizeof(anira_processor_desc)) bytes are
   *   copied, with the consumed kinds, so the record and its strings may die when the call
   *   returns. The slots a shorter struct_size does not cover read as in
   *   ANIRA_PROCESSOR_DESC_INIT.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_STATE when the pipeline already has a
   *   processor; ANIRA_ERROR_INVALID_ARGUMENT for a NULL pipeline or desc, a struct_size
   *   below the three leading slots {struct_size, abi_version, user_data}, a flags bit this
   *   header does not define, or a NULL consumed_kinds (or a NULL entry in it) with a count
   *   above 0; ANIRA_ERROR_ABI_VERSION for an abi_version this library does not serve
   *   (anira_check_abi). A failed status throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_pipeline_add_processor(pipeline: number, desc: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_pipeline_add_processor(pipeline, desc, err),
        'anira_pipeline_add_processor',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Creates a custom engine: the id and the descriptor are copied into a refcounted
   * object, which anira_pipeline_add_engine adds to any number of pipelines. The object
   * is the engine's identity and the id its name, both fixed for the object's life:
   * handlers running the same object on an equal model configuration share one loaded
   * model (one load), whichever pipelines they come from; two objects never share one,
   * even under one id over the same callbacks and user_data, though they share the
   * model's figure under it (engine_id). The handle holds one reference and may be
   * destroyed right after the last anira_pipeline_add_engine; release fires exactly once,
   * when the last reference dies (the handle, the pipelines, their handlers, the loaded
   * models), after every unload. A refused call creates nothing and never calls release.
   *
   * @param engine_id The engine's id, copied: the reverse-URI name model entries name the
   *   engine by (anira_model_config_add_model_path with ANIRA_ENGINE_CUSTOM), which
   *   anira_backend_id.engine_id, the plan report and every message about the engine carry;
   *   it must contain a '.', and the prefix "anira." is anira's own, with one exception:
   *   "anira.v2.custom", the id anira/compat/v2.hpp creates a 2.x custom backend under,
   *   legal like any other id (a 2.x model file's "CUSTOM" row names it). The id belongs to
   *   the engine, in every pipeline it is added to, and is unique per pipeline
   *   (anira_pipeline_add_engine), not per process: two engine objects may carry one id in
   *   two pipelines. They share the model's figure, which a prepare's warm-up pass measures
   *   (identical plugins report the same latency), so an id names one implementation;
   *   "anira.v2.custom", which names every 2.x custom backend, is the exception, its
   *   figures kept per engine object.
   * @param desc The engine; min(struct_size, sizeof(anira_engine_desc)) bytes are copied,
   *   with the consumed kinds, so the record and its strings may die when the call returns.
   *   The slots a shorter struct_size does not cover read as in ANIRA_ENGINE_DESC_INIT.
   * @returns What the entry writes to out. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_custom_engine_create(engine_id: string, desc: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const engine_id_ = engine_id === null ? 0 : m.stringToUTF8OnStack(engine_id)
      const out_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_custom_engine_create(engine_id_, desc, out_, err),
        'anira_custom_engine_create',
        err
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Drops the handle's reference (or frees a detached handle). The pipelines the engine
   * was added to and the handlers created from them keep theirs; release fires here when
   * no one holds the engine any more.
   *
   * @param engine The handle; NULL is a no-op.
   * Thread: [main-thread]
   */
  anira_custom_engine_destroy(engine: number): void {
    const m = this.module
    m._anira_custom_engine_destroy(engine)
  }

  /**
   * Detaches the handle from the engine's lifetime: from now on the handle keeps the
   * engine alive no longer and names it for anira_pipeline_add_engine only while a
   * pipeline, a handler created from one or a loaded model holds it; once they are gone
   * the engine is released and the addition is ANIRA_ERROR_INVALID_STATE.
   * anira_custom_engine_destroy still frees the handle. For a caller that keeps a handle
   * to add the engine to pipelines yet to come without keeping it alive itself
   * (anira.hpp's Engine object does, so that one object has one C engine for as long as
   * anything holds it). A handle nothing else holds the engine through is released here.
   *
   * @param engine The handle; NULL, or a handle detached already, is a no-op.
   * Thread: [main-thread]
   */
  anira_custom_engine_detach(engine: number): void {
    const m = this.module
    m._anira_custom_engine_detach(engine)
  }

  /**
   * Adds a custom engine to the pipeline, under the id it was created with
   * (anira_custom_engine_create): the pipeline's model entries name it so. The engines of
   * one pipeline have distinct ids. Legal before or after anira_pipeline_add_inference; a
   * handler copies the pipeline at anira_handler_create, so a later addition does not
   * reach that handler. An added engine no entry names is not a plan and not an error; an
   * entry whose id no engine of the pipeline has is ANIRA_ERROR_NOT_SUPPORTED at
   * anira_handler_create, naming the id.
   *
   * @param pipeline The pipeline.
   * @param engine The engine; the pipeline takes a reference, so the handle may be
   *   destroyed right after.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL pipeline or engine;
   *   ANIRA_ERROR_INVALID_STATE when the pipeline already has an engine with the engine's
   *   id, this engine or another, or when a detached handle's engine was released
   *   (anira_custom_engine_detach). A refused call takes no reference. A failed status
   *   throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_pipeline_add_engine(pipeline: number, engine: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_pipeline_add_engine(pipeline, engine, err),
        'anira_pipeline_add_engine',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The backends usable here for a handler of this pipeline on this context: the
   * context's rows first (anira_capabilities_backends: the built-in engines on the
   * providers their runtimes report, as the last anira_context_probe left them), then,
   * for every custom engine added to the pipeline, in the order they were added, one row
   * per provider usable here: ANIRA_PROVIDER_CPU alone for a descriptor without a
   * providers list, else each provider of the list whose query bit is set
   * (anira_engine_query_fn; every listed provider for an engine without a query), engine
   * ANIRA_ENGINE_CUSTOM with the engine's id in engine_id. Every call runs the custom
   * engines' queries; the built-in rows are refreshed by anira_context_probe alone. The
   * strings point into the pipeline's engines (engine_id, a custom provider's
   * provider_id) and into the context's store (a built-in engine's provider_id): valid
   * until the pipeline is destroyed and until the context's next probe. Stride-explicit
   * enumeration: min(element_size, the library's record size) bytes are written per
   * element.
   *
   * @param pipeline The pipeline whose custom engines are asked.
   * @param context The context whose probed rows lead the list.
   * @param element_size sizeof(anira_backend_id) of the caller's header, the stride of
   *   out.
   * @param count In: the capacity of out in elements; out: the number of backends.
   * @param out Receives the rows at the caller's stride, or NULL to ask for the count
   *   only.
   * @returns ANIRA_OK, ANIRA_INCOMPLETE for a short buffer, ANIRA_ERROR_INVALID_ARGUMENT
   *   for a NULL pipeline, context or count or an element_size below the struct_size slot,
   *   or the status a custom engine's query returned when it failed. A failed status throws
   *   an AniraError.
   * Thread: [main-thread]
   */
  anira_pipeline_capabilities_backends(
    pipeline: number,
    context: number,
    element_size: number,
    count: number,
    out: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_pipeline_capabilities_backends(
        pipeline,
        context,
        element_size,
        count,
        out
      ),
      'anira_pipeline_capabilities_backends'
    )
  }

  /**
   * One row of the edge registry a handler of this pipeline sees on this context, by its
   * two ends: where no end names an engine id, the context's row
   * (anira_capabilities_edge); where one does, the pipeline's rows of its custom engines:
   * for a custom engine added to the pipeline, on a provider usable here (its query runs,
   * as anira_pipeline_capabilities_backends runs it), the edge from ANIRA_DOMAIN_HOST to
   * the engine and the edge from the engine back to ANIRA_DOMAIN_HOST, each by the
   * provider rule for its direction (the same class and mover, each its direction's
   * reason): zero-copy to and from ANIRA_PROVIDER_CPU and XNNPACK, the CPU providers host
   * memory reaches without a copy; to and from every other provider a move the engine
   * makes itself (ANIRA_MOVER_ENGINE) whose class follows the memory kind of the
   * provider's device as the context probes it (memory_kind; ANIRA_EDGE_UNIFIED_TRANSFER
   * on unified memory, ANIRA_EDGE_DEDICATED_TRANSFER on dedicated memory,
   * ANIRA_EDGE_UNKNOWN on unknown memory), the reason saying the engine declared the
   * provider and its query reported it usable, and the memory kind with what the probe
   * saw. Only the row asked is probed. The row is copied as anira_capabilities_edge
   * copies it. The strings' lifetime is anira_pipeline_capabilities_backends's, the
   * reason's the context's.
   *
   * @param pipeline The pipeline whose custom engines are asked.
   * @param context The context whose edge registry answers for a built-in engine.
   * @param edge In: the two ends of the edge asked for, as anira_capabilities_edge takes
   *   them (a custom engine by its engine id beside ANIRA_ENGINE_CUSTOM, a custom provider
   *   by its provider id beside ANIRA_PROVIDER_CUSTOM); out: the row, written within the
   *   caller's struct_size.
   * @returns ANIRA_OK with the row; ANIRA_ERROR_EDGE_UNREACHABLE when neither registry
   *   has a row with those ends (*edge untouched: a custom engine the pipeline does not
   *   add, a provider it does not declare or its query cleared, a domain other than the
   *   host's, two domain ends, two backend ends); ANIRA_ERROR_INVALID_ARGUMENT for a NULL
   *   argument or a struct_size below the baseline record (anira_capabilities_edge); or the
   *   status a custom engine's query returned when it failed. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_pipeline_capabilities_edge(
    pipeline: number,
    context: number,
    edge: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_pipeline_capabilities_edge(pipeline, context, edge),
      'anira_pipeline_capabilities_edge'
    )
  }

  /**
   * Destroys a pipeline; handlers created from it keep their copy. The release function
   * of a processor fires here when no handler shares its carrier any more, and a custom
   * engine's when neither its handle, another pipeline, a handler nor a loaded model
   * holds it any more.
   *
   * @param pipeline The handle; NULL is a no-op.
   * Thread: [main-thread]
   */
  anira_pipeline_destroy(pipeline: number): void {
    const m = this.module
    m._anira_pipeline_destroy(pipeline)
  }

  /**
   * Creates a handler over a context from a pipeline, copying everything: the three
   * handles may be destroyed when the call returns. Validates the structure of every
   * variant and that each has the form of the first (the form rule of
   * anira_pipeline_add_inference, on the configurations alone, the range of anchor hops
   * included, which depends on the model alone; anira_handler_prepare compares again
   * under the contract), walks the extensions on each model and its specs, checks the
   * named candidates against this build (a named candidate whose engine is not in the
   * build is ANIRA_ERROR_NOT_SUPPORTED, and so is an entry whose custom id no engine of
   * the pipeline serves; under the default candidate set an entry for an absent engine is
   * skipped, and a variant left with no entry is ANIRA_ERROR_CONFIG) and checks every
   * plan's provider against what its engine serves: a built-in engine's against this
   * context's capabilities (anira_capabilities_backends, what its runtime reports), a
   * custom engine's against its descriptor's providers list (a descriptor without one
   * serves ANIRA_PROVIDER_CPU alone); a provider the engine does not serve is
   * ANIRA_ERROR_NOT_SUPPORTED naming the entry, the engine, the provider and the served
   * list (the engine's load may still refuse one at prepare, a device missing at run
   * time). Models are loaded at anira_handler_prepare in this pre-release, so a file that
   * will not load is reported there. The handler is unprepared until prepare succeeds:
   * every Hard entry returns 0 with ANIRA_ERROR_NOT_PREPARED in anira_handler_rt_error.
   * The handler counts as a user of the core until destroy.
   *
   * @param context The context the handler runs on; the handler adds a reference and
   *   drops it at destroy.
   * @param pipeline The pipeline, copied.
   * @returns What the entry writes to out. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread]
   */
  anira_handler_create(context: number, pipeline: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_handler_create(context, pipeline, out_, err),
        'anira_handler_create',
        err
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Destroys a handler: releases its session (in-flight inferences are drained, the
   * thread groups join with the last session of this copy, which is why the call must not
   * run under a loader lock), then calls the processor's unprepare for this handler when
   * its prepare succeeded (no phase call runs afterwards), frees the plan report, stops
   * counting as a user of the core, drops the handler's reference on its context and its
   * share of the processor and engine carriers (the release function of a processor or an
   * engine fires here when this handler held the last one). The driver thread must have
   * stopped calling the Hard entries. A control entry of the handler that runs on another
   * thread (anira_handler_prepare, anira_handler_add_variant,
   * anira_handler_remove_variant) is waited for; called from inside a callback of one, on
   * its thread, the destroy does nothing and logs one Error record (the handler stays
   * alive); so it does from inside a driver-thread entry of the handler (a processor's
   * phase or hook, or the miss callback, which that entry runs on the driver thread), and
   * on an inference thread inside a chunk of the handler's session (a processor's
   * inference hook or an engine's process there), whose drain would wait for that chunk.
   * A plugin must destroy its handlers, then its contexts, before its host unloads it
   * (its instance teardown or module-exit entry point), and never from its own static
   * destructors or DllMain, which run inside the unload under the loader lock.
   *
   * @param handler The handle; NULL is a no-op.
   * Thread: [main-thread & !loader-lock]
   */
  anira_handler_destroy(handler: number): void {
    const m = this.module
    m._anira_handler_destroy(handler)
  }

  /**
   * The blocking quiescence point, and the one call no other handler entry may overlap:
   * validates every variant against the contract (the host blocks, the explicit budget,
   * the warm-up mode, the miss policy against the anchor, the ring dtypes by canonical
   * name, the contract's extensions) and compares each with the first under it (the form
   * rule of anira_pipeline_add_inference; ANIRA_ERROR_CONFIG naming the variant and the
   * property), checks every plan's provider against what its engine serves (a built-in
   * engine's runtime as the context reports it now, so a context probed again since the
   * create is seen; a custom engine's query as it answered at anira_handler_create, which
   * prepare never calls again; ANIRA_ERROR_NOT_SUPPORTED as at anira_handler_create),
   * runs the processor's init when it has not run yet (once per registration, before any
   * model loads), loads the model of every candidate with an entry, for every variant (a
   * device provider's with the memory kind of its device, the context's kept answer or
   * its device API's asked now, which its slot classes follow:
   * anira_plan_info.memory_kind; every executor of a built-in engine runs one inference
   * over its own scratch when it is made), drops every plan with a slot whose edge is
   * above the contract's edge cost (anira_contract_set_edge_cost: an ANIRA_EDGE_UNKNOWN
   * edge is above every limit; an Info record per dropped plan names the slots, their
   * class, mover and reason), builds the plan report over every variant, selects the plan
   * of the first variant's default engine when that engine has a plan (else plan 0),
   * sizes the session (its entries, its rings, the latency) for the contract's block
   * range and the budget (an explicit budget's figure; under a MEASURED one first a
   * single clock step), calls every registered engine's prepare and then the processor's
   * prepare function, when the pipeline has a processor with one, with an
   * anira_prepare_info (the handler, the report, the entry count, a template of the model
   * end of every slot and the canonical names) and keeps the prepared pointer it hands
   * back for this handler (a status other than ANIRA_OK fails this call with it, and
   * unprepare is not called for a refused prepare). Then the contract's warm-up pass,
   * unless the warm-up is ANIRA_WARMUP_NONE or FIXED 0: ordinary inferences of every plan
   * of every variant through the session on the inference threads, each timed on its
   * thread (anira_warmup_mode), for a flexible window one pass at each of three lengths
   * per plan (the largest window a call runs, the smallest legal window, the legal window
   * nearest their middle), from which every window's time is estimated
   * (anira_plan_info.measured_low_window and the five fields beside it); under a MEASURED
   * budget each plan's row takes its figure and the session the slowest (where the calls
   * vary in length, an estimate at or above every plan's at each window, each band of the
   * grid's blocks sized for the largest it gives a window the band's calls hold), so a
   * switch to any variant runs within the latency the handler reports. The core keeps
   * what every pass measured as the model's figure (the pooled model, a model given as
   * bytes by a content hash of its bytes whoever owns them, a registered engine's id,
   * anira.v2.custom's engine object, and the processor's inference hooks:
   * anira_processor_desc.id), under either budget kind, for as long as its state lives: a
   * plan whose model has a figure at least as thorough as the contract's warm-up
   * (UNTIL_STABLE answers every warm-up, FIXED n a FIXED m <= n) runs no pass and reports
   * ANIRA_WARMUP_OUTCOME_REUSED with that measurement's counts and times, so identical
   * handlers report identical latency, and a prepare whose every plan reuses its figure
   * sizes the session once and needs no running inference thread; two prepares of one
   * model on two threads measure it once. ANIRA_WARMUP_NONE neither measures nor reads
   * the figure. The warm-up pass also measures the inference time; a measured budget is
   * the maximum of its last four inferences; under an explicit budget the timings are
   * only reported. The session is then sized again for the budget, which drains it,
   * starts the stream over (a new generation: every exclusive engine is reset at the
   * stream's first inference) and zeroes every declared State pair, so nothing of the
   * pass reaches the stream; when that changes the entry count, the registered engines
   * and the processor are unprepared and prepared again with the final record. Each plan
   * row then carries what the pass measured and the plan's real-time factor and verdict
   * (anira_plan_info.warmup_outcome, measured_ms, rt_factor, rt_verdict), and what the
   * processor's two inference hooks took of the inference time, each hook's own call
   * timed inside its inference (before_inference_ms, after_inference_ms, hook_source; a
   * reused figure brings the hook times it was measured with). Last it logs the
   * measurement (one record per plan of the group anira.capi, at Warning for a marginal
   * or not real-time plan, a pass that did not settle and an explicit budget below its
   * measurement, then one record for the session: its budget, the worst verdict, the
   * latency and the entries, at Warning when the inference threads cannot keep up), the
   * report (Info records: the counts and the selected plan, then one record per plan, per
   * slot and per consumed extension) and re-arms the real-time latches, logging the count
   * of failures suppressed since the last prepare or reset. A second prepare replaces the
   * previous session whole: the processor's unprepare of the previous prepare runs once
   * the old session is released, before the new prepare. It builds the variants the
   * handler has then: one anira_handler_add_variant added is among them, one
   * anira_handler_remove_variant took out is not; the remaining variants keep their
   * indices (anira_plan_info.variant), the plans are numbered anew without a removed row,
   * and the first variant the handler has takes the role of the first (the form the
   * others are compared with, the defaults that select the initial plan). A failed
   * prepare leaves the handler unprepared, the previous prepare's unprepare called all
   * the same. A model too slow for the stream is not refused: the session is sized as for
   * an infeasible explicit budget (for one host block's burst), and the plan rows carry
   * what was measured; the one exception is a forced inline execution (or a forced hybrid
   * one that resolves to inline) of a flexible window whose calls cannot fit their period
   * (ANIRA_ERROR_NOT_SUPPORTED naming the block). A prepare that warms up needs an
   * inference thread inside its loop (a context without inference threads of its own
   * needs a host thread in anira_inference_thread_run_loop; on WebAssembly the context's
   * inference Workers must have started) and fails with ANIRA_ERROR_INVALID_STATE without
   * one or when an inference of the pass has not completed within 10 s; an inference of
   * the pass that fails fails it with ANIRA_ERROR_ENGINE naming the plan. Under an Async
   * contract (anira/abi/ticket.h) the prepare validates every variant against its Async
   * half (the effective window, parallel and max_tickets), loads the models of its own (a
   * Hard handler and an Async handler of one model hold two loads, so an offline job
   * never holds an instance a Hard latency was sized for; Async handlers of one model
   * share one), builds the plan report (every row's execution ANIRA_EXECUTION_WORKER),
   * builds the ticket table of max_tickets and the pool of parallel chunks, each with
   * storage for its slots at their effective maximum (none for a slot whose effective
   * maximum is unbounded, for a data-dependent output, for a State slot, and for a Buffer
   * input under the edge cost ANIRA_EDGE_ZERO_COPY, which no job can stage), prepares the
   * registered engines and the processor, and puts the handler's session on the run list
   * by its scheduling class. Under a contract deadline it then warms each fixed-shape
   * plan up on the thread group that runs the handler's class
   * (anira_contract_async_set_deadline: the row's figure and its verdict; never a refusal
   * for slowness, and no time limit on an inference), and fails with
   * ANIRA_ERROR_INVALID_STATE when no thread that takes the handler's class of work is
   * inside its loop (or every one left it while the pass waits), and with
   * ANIRA_ERROR_ENGINE when a warm-up inference fails. It refuses there: beside a
   * Streamed anchor a Buffer tensor with a Time axis the job sets and a data-dependent
   * output (ANIRA_ERROR_NOT_SUPPORTED in this pre-release, naming the tensor: a job of
   * several windows feeds a Buffer input whole to every window and takes a Buffer output
   * from its last), a parallel above 1 for a stateful model (ANIRA_ERROR_NOT_SUPPORTED),
   * a max_tickets above 65536, a window_max below the anchor's window_min (for a Streamed
   * anchor its smallest legal hop plus its overlap), a fixed window without a time ratio
   * beside a Streamed anchor of more than one legal hop (it keeps a hop of its own),
   * under an unbounded effective window a slot that could need staging (a plan whose edge
   * for it is not ANIRA_EDGE_ZERO_COPY, any input when the processor fills
   * before_inference, which stages every input, and a Streamed slot with an overlap, a
   * latency, or a processor that fills its side's pre_process or post_process), a slot
   * whose bytes at the extents every plan loads at (its largest window), or a chunk whose
   * storage, would not fit the address space (ANIRA_ERROR_CONFIG naming the slot and what
   * bounds it: a window_max, the spec's window, or the spec's extents), a follower for
   * which no count of the anchor's range is a multiple of its ratio's denominator, or
   * whose own window and the anchor's range by its time ratio leave it no legal window,
   * and one whose smallest window or, without a window of its own, whose largest window
   * by its time ratio passes int64 (ANIRA_ERROR_CONFIG naming the slot), all ahead of any
   * load, and under the edge cost ANIRA_EDGE_ZERO_COPY what every job would stage
   * (ANIRA_ERROR_CONFIG naming the input: no job could run): a processor that fills
   * before_inference when the model has a Buffer or a Streamed input (every input is
   * staged; a Static input a job leaves empty takes the store), one that fills
   * pre_process when it has an input with a view (a Streamed one, a Buffer one of a model
   * without a Streamed tensor), and a Streamed input with an overlap (every job's first
   * window stages its zero history). Refused in this pre-release: a MEASURED budget whose
   * warm-up runs no inference (ANIRA_WARMUP_NONE, FIXED 0; ANIRA_ERROR_CONFIG naming the
   * warm-up), ANIRA_MISS_BYPASS when the anchor is an output or when a streamed output's
   * channel count or ring dtype differs from the anchored input's, ANIRA_MISS_CALLBACK
   * without a function (anira_contract_hard_set_miss_fn), a ring dtype that names no
   * Streamed tensor, or one that differs from its spec's dtype while the processor does
   * not fill the phase that moves that ring (ANIRA_ERROR_CONFIG naming the field), and a
   * processor with a filled pre_process, post_process or reset whose bit is missing from
   * its realtime_phases, since under a Hard contract those three phases run on the driver
   * thread (ANIRA_ERROR_CONFIG naming the phase and realtime_phases). Under an Async
   * contract with a Streamed input anchor and a bounded effective window, prepare
   * allocates the stream's ring of each Streamed input, which continued jobs feed
   * (anira_handler_submit): 2 * parallel + 3 of the anchor's largest hops, the host's
   * block maximum (anira_contract_async_set_host_block_max) and two overlaps, by the
   * slot's ratio, times its frame; a ring past the address space is ANIRA_ERROR_CONFIG
   * naming window_max, parallel and host_block_max, and so is a block maximum where the
   * handler has no ring.
   *
   * @param handler The handler.
   * @param contract A Hard contract, copied; the handle may be destroyed when the call
   *   returns.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or contract;
   *   ANIRA_ERROR_CONFIG for a rule the configuration breaks, with the offending field
   *   named in the message; ANIRA_ERROR_NOT_SUPPORTED for what this pre-release cannot do,
   *   a Buffer spec under a Hard contract included (a Buffer tensor is a job's, the Async
   *   contract's; the message names the tensor), and under an Async contract a parallel
   *   above 1 for a stateful model and, beside a Streamed anchor, a Buffer tensor with a
   *   Time axis the job sets and a data-dependent output, and on WebAssembly a forced
   *   ANIRA_EXECUTION_HYBRID and a forced ANIRA_EXECUTION_INLINE over a plan on a
   *   JavaScript engine (the message names the plan and the engine); a model of a flexible
   *   window (window_min below window_max on a dynamic Time axis, a Streamed or a Buffer
   *   one) whose plans' engines lack per-call lengths (ANIRA_ERROR_NOT_SUPPORTED naming the
   *   engine and the tensor: ANIRA_ENGINE_FLAG_DYNAMIC_TIME, and under a forced inline or
   *   hybrid execution ANIRA_ENGINE_FLAG_REALTIME_SAFE beside it), and under an inline
   *   execution a flexible window whose calls cannot fit their period (naming the block);
   *   ANIRA_ERROR_EXTENSION_UNKNOWN or ANIRA_ERROR_EXTENSION_UNCONSUMED for an extension on
   *   the contract, the model or a spec that this build does not know or nothing consumes;
   *   ANIRA_ERROR_NO_SUCH_FILE, ANIRA_ERROR_MODEL_LOAD or ANIRA_ERROR_ENGINE when a model
   *   does not load; ANIRA_ERROR_ENGINE when an inference of the warm-up pass fails,
   *   ANIRA_ERROR_INVALID_STATE when a warm-up finds no inference thread inside its loop
   *   that takes the handler's class of work, or (a Hard handler's) an inference of it does
   *   not complete within 10 s (an Async handler's pass has no time limit);
   *   ANIRA_ERROR_EDGE_UNREACHABLE when no plan is within the contract's edge cost, every
   *   dropped plan's slots named in the message; the status a processor's prepare function
   *   returned; ANIRA_ERROR_INVALID_STATE while an audio node streams through the handler
   *   (WebAssembly: its render callback may be inside a process call; re-prepare through
   *   anira_em_audio_node_prepare), and when called from inside a callback of a control
   *   entry of the same handler, or from inside a driver-thread entry of it (a processor's
   *   phase or hook, or the miss callback, which that entry runs on the driver thread: the
   *   call would wait for the entry it runs in, or tear down what that entry runs on), or
   *   on an inference thread inside a chunk of its session (a processor's inference hook or
   *   an engine's process, which run there inside the chunk, a warm-up pass's included: the
   *   call could wait for that chunk) (the handler as that entry leaves it). A failed
   *   status throws an AniraError with the entry's message.
   * Thread: [main-thread & !processing]
   */
  anira_handler_prepare(handler: number, contract: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_handler_prepare(handler, contract, err),
        'anira_handler_prepare',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The handler-owned plan report, walked by anira_plan_report_num_plans / plans / slots
   * / exts: the one of the last successful prepare, or the one a later
   * anira_handler_add_variant or anira_handler_remove_variant published. Every such call
   * makes a new report and leaves the earlier ones as they were, so a pointer taken here
   * stays valid, with the rows it had, until the next prepare or destroy, and a host
   * reads the newest by calling again.
   *
   * @param handler A prepared handler.
   * @returns The newest report, or NULL for a NULL or unprepared handler.
   * Thread: [main-thread & prepared]
   */
  anira_handler_plan_report(handler: number): number {
    const m = this.module
    return m._anira_handler_plan_report(handler) >>> 0
  }

  /**
   * The entries of the prepared handler: the chunks that can be in flight at once, each
   * holding one chunk from its pre_process to its post_process (under an Async contract
   * the pool of parallel chunks, anira_contract_async_set_policy, each holding one job's
   * inference). anira_processor_ctx.entry names one of them, 0 .. num_entries - 1, in
   * every phase callback: the size of a processor's per-chunk scratch, allocated in its
   * prepare function (the handler counts as prepared there, and
   * anira_prepare_info.num_entries carries the same count) and indexed by the entry at
   * run time. Fixed by anira_handler_prepare for the life of the session; the next
   * prepare may change it.
   *
   * @param handler A prepared handler.
   * @returns The count; 0 for a NULL or unprepared handler.
   * Thread: [main-thread & prepared]
   */
  anira_handler_num_entries(handler: number): number {
    const m = this.module
    return m._anira_handler_num_entries(handler) >>> 0
  }

  /**
   * The number of plans; the dense indices 0..num_plans-1 are what anira_handler_set_plan
   * takes.
   *
   * @param report The report.
   * @returns The count; 0 for a NULL report.
   * Thread: [main-thread]
   */
  anira_plan_report_num_plans(report: number): number {
    const m = this.module
    return m._anira_plan_report_num_plans(report) >>> 0
  }

  /**
   * Enumerates the plans in dense-index order; min(element_size, sizeof(anira_plan_info))
   * bytes are written per row.
   *
   * @param report The report.
   * @param element_size sizeof(anira_plan_info) of the caller's header; rows are written
   *   at this stride.
   * @param count In: the capacity of out; out: the number of plans.
   * @param out Receives the rows, or NULL to ask for the count.
   * @returns ANIRA_OK; ANIRA_INCOMPLETE when out is too short (count holds the total);
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL report or count, or an element_size below the
   *   record's fixed head. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_plan_report_plans(
    report: number,
    element_size: number,
    count: number,
    out: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_plan_report_plans(report, element_size, count, out),
      'anira_plan_report_plans'
    )
  }

  /**
   * Enumerates the input or output slots of one plan in tensor order; min(element_size,
   * sizeof(anira_plan_slot)) bytes are written per row.
   *
   * @param report The report.
   * @param plan The dense plan index.
   * @param inputs Nonzero for the input slots, 0 for the output slots.
   * @param element_size sizeof(anira_plan_slot) of the caller's header.
   * @param count In: the capacity of out; out: the number of slots.
   * @param out Receives the rows, or NULL to ask for the count.
   * @returns ANIRA_OK; ANIRA_INCOMPLETE when out is too short;
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL report or count, a plan index out of range,
   *   or an element_size below the record's fixed head. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_plan_report_slots(
    report: number,
    plan: number,
    inputs: boolean,
    element_size: number,
    count: number,
    out: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_plan_report_slots(report, plan, inputs ? 1 : 0, element_size, count, out),
      'anira_plan_report_slots'
    )
  }

  /**
   * Enumerates the extensions one plan consumes; min(element_size,
   * sizeof(anira_plan_ext)) bytes are written per row.
   *
   * @param report The report.
   * @param plan The dense plan index.
   * @param element_size sizeof(anira_plan_ext) of the caller's header.
   * @param count In: the capacity of out; out: the number of rows.
   * @param out Receives the rows, or NULL to ask for the count.
   * @returns ANIRA_OK; ANIRA_INCOMPLETE when out is too short;
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL report or count, a plan index out of range,
   *   or an element_size below the record's fixed head. A failed status throws an
   *   AniraError.
   * Thread: [main-thread]
   */
  anira_plan_report_exts(
    report: number,
    plan: number,
    element_size: number,
    count: number,
    out: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_plan_report_exts(report, plan, element_size, count, out),
      'anira_plan_report_exts'
    )
  }

  /**
   * The first plan, in dense-index order, that has every property the query names: the
   * variant unless ANIRA_VARIANT_ANY, the engine unless ANIRA_ENGINE_NONE (a custom
   * engine by ANIRA_ENGINE_CUSTOM and its engine_id, compared as a string), the provider
   * unless ANIRA_PROVIDER_NONE (a custom provider by ANIRA_PROVIDER_CUSTOM and its
   * provider_id, compared as a string). A row marked ANIRA_PLAN_REMOVED
   * (anira_plan_info.state) is skipped: the plan of a removed variant is never found.
   * What a host looks the plan of a backend choice up with, from the thread that picks
   * it: the index goes to anira_handler_set_plan. Reads the report's rows and nothing
   * else: no allocation, no lock. Callable from any thread while the report is valid
   * (until the handler's next prepare or its destroy).
   *
   * @param report The report.
   * @param query What the plan must have; ANIRA_PLAN_QUERY_INIT matches every plan.
   * @returns What the entry writes to plan. A failed status throws an AniraError.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_plan_report_find(report: number, query: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const plan_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_plan_report_find(report, query, plan_),
        'anira_plan_report_find'
      )
      return heap(m).HEAPU32[plan_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Selects the plan the next submitted chunk runs on: one relaxed store, never planning.
   * The selection is a single atomic value, the dense index itself, so callers on several
   * threads cannot leave anira_handler_get_plan and the running engine in disagreement,
   * and two plans on one engine (two variants, two providers) stay distinct.
   * anira_handler_set_variant and anira_handler_set_backend move one axis of it (the
   * variant, or the backend) and keep the other. A chunk keeps the plan it was submitted
   * under from its pre-processing to its post-processing: one that is queued or in flight
   * when the call lands finishes on the old plan, and exactly one engine runs for it. A
   * plan switch inside one variant keeps the model's state: every plan runs the same
   * declared State pairs, and the next chunk's inference reads the state the last one
   * produced, whichever plan produced it and whether or not that plan's engine keeps its
   * own aliasing (ANIRA_ENGINE_FLAG_STATE_ALIAS). A switch to a plan of another variant
   * follows the contract's variant state (anira_contract_hard_set_variant_state): by
   * default the new variant starts from its initial state (the State pairs at zeros, its
   * engine reset, ahead of the first inference formed on it), under
   * ANIRA_VARIANT_STATE_KEEP it continues from the state the stream holds; either way
   * nothing restarts, and what is in flight is delivered. An index out of range is a
   * no-op recorded as ANIRA_ERROR_CONFIG in anira_handler_rt_error; a call on an
   * unprepared handler is a no-op recorded as ANIRA_ERROR_NOT_PREPARED. Not while
   * anira_handler_prepare runs (prepare is the quiescence point).
   *
   * @param handler The handler.
   * @param plan A dense plan index the report handed out.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler;
   *   ANIRA_ERROR_NOT_PREPARED before a successful prepare; ANIRA_ERROR_CONFIG for an index
   *   out of range; ANIRA_ERROR_NOT_FOUND for the index of a removed plan
   *   (ANIRA_PLAN_REMOVED: the selection unchanged, recorded in anira_handler_rt_error);
   *   ANIRA_ERROR_CONCURRENT_CALL while another call of anira_handler_set_plan,
   *   anira_handler_set_variant or anira_handler_set_backend is inside the handler (the
   *   three read its plan rows through one reader slot): the selection unchanged and
   *   nothing recorded; call again, a real-time caller with its next block. The status is
   *   returned, never thrown.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_handler_set_plan(handler: number, plan: number): number {
    const m = this.module
    return m._anira_handler_set_plan(handler, plan)
  }

  /**
   * The plan selected last: the one the next submitted chunk runs on (one relaxed load of
   * the value anira_handler_set_plan stores). Not while anira_handler_prepare runs.
   *
   * @param handler The handler.
   * @returns The dense plan index; 0 for a NULL or unprepared handler.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_handler_get_plan(handler: number): number {
    const m = this.module
    return m._anira_handler_get_plan(handler) >>> 0
  }

  /**
   * The driver ratio the last prepare resolved from its contract
   * (anira_contract_hard_set_driver_ratio): the value the contract set, or what
   * ANIRA_DRIVER_RATIO_AUTO resolved to, 0 under worker execution. What the latency is
   * sized with and the driver thread's waits follow until the next prepare. One relaxed
   * load. Not while anira_handler_prepare runs.
   *
   * @param handler The handler.
   * @returns The resolved ratio, from 0 to 1; ANIRA_DRIVER_RATIO_AUTO for a NULL or
   *   unprepared handler.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_handler_get_driver_ratio(handler: number): number {
    const m = this.module
    return m._anira_handler_get_driver_ratio(handler)
  }

  /**
   * Where the last prepare runs the handler's inferences
   * (anira_contract_hard_set_execution): ANIRA_EXECUTION_WORKER on the inference threads,
   * ANIRA_EXECUTION_INLINE on the driver thread, ANIRA_EXECUTION_HYBRID on the driver
   * thread and the inference threads, never ANIRA_EXECUTION_AUTO once prepared, which the
   * prepare resolved to worker or inline; what every row of the plan report says
   * (anira_plan_info.execution) until the next prepare. One relaxed load. Not while
   * anira_handler_prepare runs.
   *
   * @param handler The handler.
   * @returns The resolved execution; ANIRA_EXECUTION_AUTO, nothing resolved, for a NULL
   *   or unprepared handler.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_handler_get_execution(handler: number): number {
    const m = this.module
    return m._anira_handler_get_execution(handler) >>> 0
  }

  /**
   * The scheduling class and value the last prepare resolved from its contract
   * (anira_contract_set_scheduling): the pair the contract set, or what
   * ANIRA_SCHEDULING_AUTO resolved to (a Hard handler: ANIRA_SCHEDULING_REALTIME,
   * priority 80), never AUTO once prepared; the pair the prepare's Info record names.
   * ANIRA_SCHEDULING_AUTO and 0, nothing resolved, while the handler is unprepared or
   * NULL, as anira_handler_get_execution answers ANIRA_EXECUTION_AUTO. One relaxed load.
   * Not while anira_handler_prepare runs.
   *
   * @param handler The handler.
   * @returns What the entry writes to policy, value. A failed status throws an
   *   AniraError.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_handler_get_scheduling(handler: number): { policy: number; value: number } {
    const m = this.module
    const sp = m.stackSave()
    try {
      const policy_ = stackSlot(m)
      const value_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_handler_get_scheduling(handler, policy_, value_),
        'anira_handler_get_scheduling'
      )
      return {
        policy: heap(m).HEAPU32[policy_ >>> 2],
        value: heap(m).HEAP32[value_ >>> 2],
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Selects the variant the next submitted chunk runs, on the backend that runs now: the
   * plan of that variant on the engine and the provider of the selected plan. One axis of
   * the selection moves, the other stays; anira_handler_set_backend moves the other one,
   * and anira_handler_set_plan sets both by a plan's index. A compare-and-swap on the
   * selection (the one atomic value anira_handler_get_plan reads): the plan is resolved
   * against the plan selected at that moment and stored only while that plan is still
   * selected, so a set_variant and a set_backend from two threads both land, in either
   * order, and a call never undoes the other's axis; one that finds the other inside the
   * handler returns ANIRA_ERROR_CONCURRENT_CALL and lands when it is called again. What a
   * switch between variants does to the model's state is the contract's
   * (anira_contract_hard_set_variant_state); a chunk queued or in flight finishes on its
   * plan, and nothing restarts. When the variant has no plan on that backend (its entries
   * run on other engines or providers, the index names no variant, or the variant was
   * removed: a row marked ANIRA_PLAN_REMOVED is no plan) the selection stays as it is: a
   * no-op recorded as ANIRA_ERROR_NOT_FOUND in anira_handler_rt_error. A call on an
   * unprepared handler is a no-op recorded as ANIRA_ERROR_NOT_PREPARED. No allocation, no
   * lock. Not while anira_handler_prepare runs (prepare is the quiescence point).
   *
   * @param handler The handler.
   * @param variant The variant to run: its index in the inference stage's list
   *   (anira_plan_info.variant).
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler;
   *   ANIRA_ERROR_NOT_PREPARED before a successful prepare; ANIRA_ERROR_NOT_FOUND when the
   *   variant has no plan on the selected plan's backend (the selection unchanged);
   *   ANIRA_ERROR_CONCURRENT_CALL as anira_handler_set_plan, and when a control entry
   *   replaced the handler's plan rows under every read of them (the selection unchanged,
   *   nothing recorded; call again). The status is returned, never thrown.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_handler_set_variant(handler: number, variant: number): number {
    const m = this.module
    return m._anira_handler_set_variant(handler, variant)
  }

  /**
   * Selects the backend the next submitted chunk runs on, for the variant that runs now:
   * the first plan, in dense-index order, of the selected plan's variant that has every
   * property the backend names (a row marked ANIRA_PLAN_REMOVED is skipped). The twin of
   * anira_handler_set_variant on the other axis, with the same compare-and-swap on the
   * selection, so the two never undo each other. A backend switch inside one variant
   * keeps the model's state. When the variant has no plan on that backend the selection
   * stays as it is: a no-op recorded as ANIRA_ERROR_NOT_FOUND in anira_handler_rt_error.
   * A NULL backend, one whose struct_size is below its head (struct_size, engine,
   * provider) or one that breaks the pair rule is a no-op recorded as
   * ANIRA_ERROR_INVALID_ARGUMENT; a call on an unprepared handler one recorded as
   * ANIRA_ERROR_NOT_PREPARED. No allocation, no lock. Not while anira_handler_prepare
   * runs.
   *
   * @param handler The handler.
   * @param backend The backend to run on, read as the backend of an anira_plan_query
   *   within its struct_size: the engine (ANIRA_ENGINE_NONE: any engine;
   *   ANIRA_ENGINE_CUSTOM with engine_id: the custom engine of that id) and the provider
   *   (ANIRA_PROVIDER_NONE: any provider; ANIRA_PROVIDER_CUSTOM with provider_id: the
   *   custom provider of that name), each axis under the pair rule of anira_engine and
   *   anira_provider. Read during the call, never kept.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler, a NULL backend, a
   *   backend whose struct_size is below its head, or one that breaks the pair rule
   *   (ANIRA_ENGINE_CUSTOM without an engine_id or an engine_id beside another engine;
   *   ANIRA_PROVIDER_CUSTOM without a provider_id or a provider_id beside another
   *   provider); ANIRA_ERROR_NOT_PREPARED before a successful prepare;
   *   ANIRA_ERROR_NOT_FOUND when the selected plan's variant has no plan on that backend
   *   (the selection unchanged); ANIRA_ERROR_CONCURRENT_CALL as anira_handler_set_variant.
   *   The status is returned, never thrown.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_handler_set_backend(handler: number, backend: number): number {
    const m = this.module
    return m._anira_handler_set_backend(handler, backend)
  }

  /**
   * Adds a variant to the handler's inference stage. A control entry: it blocks its
   * caller, and on a prepared handler it is legal while the driver thread and the
   * inference threads run, and the stream keeps playing. On an unprepared handler it
   * validates the model as anira_handler_create does (its structure, its form against the
   * handler's variants, its plans' providers) and appends it to the handler's copy of the
   * pipeline; the next anira_handler_prepare builds it. On a prepared handler it
   * validates the model under the contract of the last prepare and against the form of
   * the handler's variants (the form rule of anira_pipeline_add_inference;
   * ANIRA_ERROR_CONFIG naming the property), derives its plans from the handler's
   * candidates (under the default candidate set the set grows by the new variant's
   * entries, as if the variant had been in the list anira_pipeline_add_inference took; a
   * variant left without a plan is ANIRA_ERROR_CONFIG), and builds and measures them
   * beside the stream, never in it: the models load, the engines' handles are prepared
   * for the entry count of the playing stream (a registered engine's prepare receives an
   * anira_prepare_info with ANIRA_PREPARE_LIVE), a plan above the contract's edge cost is
   * dropped as at prepare, and the contract's warm-up pass runs for every new plan whose
   * model has no stored figure (anira_handler_prepare; for a flexible window one pass at
   * each of three lengths, each beside the playing stream), in a session of its own with
   * its own chunks and its own State buffers, which is dropped afterwards. Nothing of the
   * playing stream is touched: not its chunks, not its rings, not its declared state. The
   * processor is not called: it is not prepared again (every variant has the same shapes)
   * and no phase of it runs for the build, whose inferences would call its hooks beside
   * the playing stream's own, on the handler's one prepared pointer. The pass of an added
   * plan therefore measures the engine alone, and the plan's figure is that time plus the
   * hooks' times of the last prepare: per hook the largest time the handler's ready plans
   * report (anira_plan_info.before_inference_ms, after_inference_ms: measured or reused
   * at the last prepare, or estimated from it by an earlier add), added to measured_ms
   * and median_ms and reported in the row's own two hook fields with hook_source
   * ANIRA_HOOK_SOURCE_ESTIMATED; under a MEASURED budget the row's budget_ms, and under
   * either its real-time factor and verdict, follow that sum. Every variant runs the same
   * hooks, so the estimate is exact where a hook takes the same time for every variant
   * and backend; a hook that branches on the variant or the backend of its context, or
   * whose time depends on the tensors' values, can take longer on the added plan than the
   * estimate says, until the next anira_handler_prepare measures the whole. Nothing is
   * estimated where there is nothing to take: a contract without a warm-up (the row is
   * unmeasured), a processor that fills neither inference hook (ANIRA_HOOK_SOURCE_NONE),
   * and a plan whose model has a figure an earlier prepare measured with the same hooks,
   * which is reused as it is (ANIRA_HOOK_SOURCE_REUSED). The figure the core keeps for
   * the added plan's model is the engine's alone, never the estimate. The new plans are
   * then appended to the plan table behind the existing ones, whose indices do not move,
   * each row with its figure and verdict, and a new plan report is published:
   * anira_handler_plan_report returns it from then on, and a report pointer taken earlier
   * stays valid, with the rows it had, until the next prepare. The selection, the
   * latency, the entry count and the processor's prepared pointer do not change;
   * anira_handler_set_variant or anira_handler_set_plan selects the new variant, and what
   * the switch does to the model's state is the contract's
   * (anira_contract_hard_set_variant_state). The new plans run in the handler's execution
   * (anira_handler_get_execution), which the call never resolves again; only a prepare
   * does. Beside an inline stream (ANIRA_EXECUTION_INLINE) each model loads without a
   * shared slot (anira_engine_load_info.instances 0), each plan's engine builds an
   * executor of its own (ANIRA_PREPARE_OWN_EXECUTOR at its prepare), and the warm-up pass
   * runs on the calling thread, on that executor, one inference at a time: it needs no
   * inference thread and shares nothing with the stream, whose inferences go on running
   * on the driver thread inside its calls. The new rows say execution
   * ANIRA_EXECUTION_INLINE and rt_parallel 1, and their verdict reads the inline load of
   * the figure, the hooks' estimate included, against the resolved driver ratio.
   * Differences that only warn (one Warning record each, group anira.capi): an internal
   * latency other than the one the handler reports (the added variant plays that many
   * samples early or late against the reported latency, which a prepare computes again);
   * beside a worker stream, a measured inference time above the budget the stream is
   * sized for (expect misses on that plan until the next prepare); beside an inline
   * stream, the plans on engines without ANIRA_ENGINE_FLAG_REALTIME_SAFE, whose reset and
   * process run on the driver thread outside RealtimeSanitizer's scope (the Warning a
   * forced inline prepare writes for them); and beside an inline stream that
   * ANIRA_EXECUTION_AUTO chose, the plans auto would not have chosen inline for, each
   * named with what it lacks of auto's own rule: its engine's
   * ANIRA_ENGINE_FLAG_REALTIME_SAFE, and an inline load below the driver ratio. A variant
   * with a plan on a JavaScript engine (WebAssembly), which never runs on the driver
   * thread, is no such plan: beside an inline stream, forced or chosen by auto, the add
   * is refused with ANIRA_ERROR_NOT_SUPPORTED before anything is built. Those plans run
   * inline all the same (a flexible window's excepted: a plan that lacks
   * ANIRA_ENGINE_FLAG_DYNAMIC_TIME or ANIRA_ENGINE_FLAG_REALTIME_SAFE is dropped or
   * refused, and one whose calls cannot fit their period refused,
   * ANIRA_ERROR_NOT_SUPPORTED) until the next prepare, which resolves the execution again
   * over every variant; under a forced inline nothing would resolve otherwise, and that
   * last record is not written. A first inference of an added plan in the stream may make
   * its engine bind memory: the pass reached one chunk of the build's own, and a built-in
   * engine binds a chunk's buffers at its first inference on each (LiteRT keeps a buffer
   * per chunk memory); no built-in engine promises real-time safety, so that runs outside
   * RealtimeSanitizer's scope. A plan whose engine binds a chunk's buffers on a coarser
   * boundary than the chunks of the playing stream start on is refused
   * (ANIRA_ERROR_CONFIG naming both figures): only a prepare builds the chunks. On a
   * handler prepared under an Async contract (anira/abi/ticket.h) the call builds the new
   * plans as that prepare builds the handler's, beside the jobs in flight, which it does
   * not wait for and which run on: the models load as the handler's own loads (an Async
   * handler's, sized for its instances), a plan above the contract's edge cost is
   * dropped, each plan's binding of the jobs' slots is decided and checked as at prepare
   * (under an unbounded effective window a slot the plan would stage, ANIRA_ERROR_CONFIG;
   * a flexible Buffer window on an engine without per-call lengths,
   * ANIRA_ERROR_NOT_SUPPORTED), a plan whose engine binds on a coarser boundary than the
   * handler's chunks is refused as above, and the registered engines' prepares receive
   * ANIRA_PREPARE_LIVE. Under a contract deadline (anira_contract_async_set_deadline) the
   * new plans of a fixed-shape form are warmed up as the Async prepare warms the
   * handler's up: ordinary inferences over zeros on the thread group that runs the
   * handler's class, under ANIRA_WARMUP_UNTIL_STABLE, through a session of the call's own
   * (its State pairs its own, so the playing stream's declared state does not move)
   * without the processor's inference hooks, whose times at the prepare the figure takes
   * on (the row's hook times ANIRA_HOOK_SOURCE_ESTIMATED, as a Hard add's; a figure a
   * prepare measured with the same processor's hooks is taken first,
   * ANIRA_HOOK_SOURCE_REUSED), or the model's figure the core already has
   * (ANIRA_WARMUP_OUTCOME_REUSED); each new row reports the figure, rt_factor and
   * rt_verdict as a prepared row does, and admission reads the figure for the jobs that
   * choose the variant. The pass's inferences, one at a time, go ahead of the playing
   * jobs queued for the class's threads (under REALTIME of those not due yet, each
   * inference due at once; under NORMAL of the handler's, the fair share never charging
   * the pass) and behind the inferences those threads run, with no time limit; it fails
   * the call, the handler as it was, with ANIRA_ERROR_INVALID_STATE when no thread that
   * takes the handler's class of work is inside its loop and with ANIRA_ERROR_ENGINE when
   * a warm-up inference fails. Without a contract deadline, and for a dynamic form, each
   * new row says ANIRA_RT_UNMEASURED, with the handler's parallel (rt_parallel) on
   * ANIRA_EXECUTION_WORKER. A job whose options choose the new variant
   * (anira_ext_job_variant, anira_ext_job_backend) may be submitted from the call's
   * return; a job without a choice keeps running the selected plan. On a failure nothing
   * is published and everything the call built is released: the report, the plan count,
   * the latency, the entry count and anira_handler_rt_error are as before the call. So it
   * is when the call runs out of memory (ANIRA_ERROR_OUT_OF_MEMORY): everything it
   * allocates, the tables it publishes included, exists before the first new plan is
   * visible, and nothing behind that can fail. The callbacks of the call (an engine's
   * init, load, prepare, unprepare and unload) run on the calling thread beside the
   * playing stream: from inside one, every control entry of the handler is refused with
   * ANIRA_ERROR_INVALID_STATE; the getters answer and the two Static entries work. Beside
   * a worker stream the load and the warm-up share the inference threads and the core
   * with the playing stream, so misses during the call are possible. A model of another
   * form is another handler.
   *
   * @param handler The handler; prepared or not.
   * @param model The variant: a model of the form the handler's variants have
   *   (anira_pipeline_add_inference). Copied; the handle may be destroyed when the call
   *   returns.
   * @returns What the entry writes to variant. A failed status throws an AniraError with
   *   the entry's message.
   * Thread: [main-thread]
   */
  anira_handler_add_variant(handler: number, model: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const variant_ = stackSlot(m)
      const err = stackError(m)
      checkStatus(
        m,
        m._anira_handler_add_variant(handler, model, variant_, err),
        'anira_handler_add_variant',
        err
      )
      return heap(m).HEAPU32[variant_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Removes a variant from the handler's inference stage and frees what only it held. A
   * control entry: it blocks its caller, and on a prepared handler it is legal while the
   * driver thread and the inference threads run, and the stream keeps playing. Refused:
   * an index that names no variant, or one that was removed (ANIRA_ERROR_NOT_FOUND); the
   * last variant the handler has, and the variant of the selected plan
   * (ANIRA_ERROR_INVALID_STATE: select a plan of another variant first,
   * anira_handler_set_variant). On an unprepared handler the variant leaves the handler's
   * copy of the pipeline. On a prepared handler its plans leave the table: their rows
   * stay at their indices, marked ANIRA_PLAN_REMOVED (anira_plan_info.state) in a new
   * plan report (anira_handler_plan_report returns the newest; a report pointer taken
   * earlier stays valid, with the rows it had, until the next prepare);
   * anira_plan_report_find, anira_handler_set_variant and anira_handler_set_backend skip
   * them, and anira_handler_set_plan on one is ANIRA_ERROR_NOT_FOUND. A selection of such
   * a plan that raced the call is moved to the first ready plan (one Warning record). The
   * call then waits until no entry of the driver thread that could still stamp one of the
   * plans is running (a _wait twin inside its wait is waited for, for its timeout) and
   * until every chunk stamped with one of them has left the inference threads: a running
   * inference of the variant is waited for, without a timeout. Under
   * ANIRA_EXECUTION_HYBRID no offer of the variant is left to wait for: the call that
   * offered it takes back, before it returns, every offer no inference thread claimed.
   * Chunks of the variant that were in flight are delivered normally, and a driver thread
   * that is not running holds nothing back. Beside an inline stream
   * (ANIRA_EXECUTION_INLINE) the entry waited for is the one call that runs, its
   * inferences included, and nothing is in flight behind it. On a handler prepared under
   * an Async contract (anira/abi/ticket.h) the call first waits for the submits that
   * could still stamp a job with one of the plans (each holds its lease for its checks
   * against the plan, its publication and its push, and waits for nothing), then takes
   * every job of the variant off the run list and cuts the windows of it that no
   * inference thread took, a queued job's every one and a Streamed job's rest (a job of
   * several windows stays queued at the head of the run list until a thread takes its
   * last one): the job ends ANIRA_TICKET_CANCELLED with ANIRA_ERROR_NOT_FOUND
   * (anira_handler_ticket_error: the variant was removed), at once when no window of it
   * is in flight, its counts with it (anira_job_counts), else behind the last window in
   * flight; the call waits for the variant's windows in flight alone, one inference each,
   * never for the windows queued: a backlog of the variant ends at once. A job whose end
   * an earlier cause decided keeps that cause, as a job's first cause stands everywhere:
   * one the host cancelled before ends ANIRA_TICKET_CANCELLED with ANIRA_OK
   * ("cancelled"), one with a failure of its own, an extension nothing consumes
   * (ANIRA_ERROR_EXTENSION_UNCONSUMED), a continued job's destination short of its
   * windows (ANIRA_ERROR_CAPACITY) or a window's, ANIRA_TICKET_FAILED with its own error,
   * as its own windows would have ended it. A continued job's input is in its stream's
   * ring already (anira_job_options_set_stream): the stream goes on, and the job's
   * windows are a loss that the stream's next continued job reports
   * (anira_ticket_info.discontinuity); submitting the input again would feed it to the
   * stream twice. A job it ends with no window in flight gets no on_end (the calling
   * thread runs no function of the host's, as at a prepare or a destroy); one with a
   * window in flight gets it behind the last of them, on its inference thread, before the
   * call returns. Its ticket stays open, ended, listed by anira_handler_ended, until the
   * host closes it. The other variants' jobs stay queued in their order and run as
   * before, also while the call waits; a job of the variant a later submit chooses
   * (anira_ext_job_variant, anira_ext_job_backend) is refused at submit with
   * ANIRA_ERROR_NOT_FOUND. Then, on the calling thread, the engines' prepared handles are
   * given back (a registered engine's unprepare) and the loaded models are released: a
   * model that no other plan of any handler runs is unloaded (the engine's unload), one
   * that another handler, or another variant of this one, still runs stays loaded. The
   * call returns when the memory is released. The variant's index is not given out again:
   * anira_handler_add_variant continues behind the highest index the stage has had, and a
   * later anira_handler_prepare keeps the indices of the variants that remain and numbers
   * the plans anew, without the removed rows. The selection (unless it raced), the entry
   * count and the processor's prepared pointer do not change, and neither does the
   * latency: the handler keeps reporting what its last prepare computed, also when the
   * removed variant had the largest internal latency, until a prepare computes it again.
   * The callbacks of the call (an engine's unprepare and unload) run on the calling
   * thread beside the playing stream: from inside one, every control entry of the handler
   * is refused with ANIRA_ERROR_INVALID_STATE; the getters answer and the two Static
   * entries work.
   *
   * @param handler The handler; prepared or not.
   * @param variant The variant to remove: its index in the inference stage
   *   (anira_plan_info.variant).
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler;
   *   ANIRA_ERROR_NOT_FOUND for an index that names no variant of the handler, or one that
   *   was removed; ANIRA_ERROR_INVALID_STATE for the last variant the handler has, for the
   *   variant of the selected plan, and when called from inside a callback of a control
   *   entry of the same handler, or from inside a driver-thread entry of it (a processor's
   *   phase or hook, or the miss callback, which that entry runs on the driver thread: the
   *   call would wait for the entry it runs in, or tear down what that entry runs on), or
   *   on an inference thread inside a chunk of its session (a processor's inference hook or
   *   an engine's process, which run there inside the chunk, a warm-up pass's included: the
   *   call could wait for that chunk). A refused call changes nothing, and neither does one
   *   that runs out of memory (ANIRA_ERROR_OUT_OF_MEMORY): everything the removal allocates
   *   exists before the first row is marked, so the variant is still there and still runs.
   *   A failed status throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_handler_remove_variant(handler: number, variant: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_handler_remove_variant(handler, variant, err),
        'anira_handler_remove_variant',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Pushes one block into the input ring of in_slot, submits whatever inferences are due,
   * collects the completed ones and pops one block from the output ring of out_slot into
   * the memory of out; the two sample counts may differ under a time ratio, and the two
   * slots are independent (a model whose stream is input 1 and output 0 calls
   * anira_handler_process(handler, in, 1, out, 0, delivered)). Accepts a planar tensor
   * (ANIRA_TENSOR_PLANAR) as well as one block read by strides (interleaved is strides
   * {1, channels}) or packed, for any channel count; each side has its own description
   * and its own dtype, which must be its slot's ring dtype (nothing converts). A single
   * form is the form of a Streamed slot: the single form of a Static slot is
   * anira_handler_set_static_input / anira_handler_get_static_output, a State tensor is
   * carried by no Hard entry, and an in_slot or out_slot that names a Static or a State
   * tensor is refused (a generator with Static input 0 calls
   * anira_handler_set_static_input(0) and anira_handler_pop_data(0)). Every tensor is
   * validated before anything is pushed, so a refusal pushes nothing. Each tensor carries
   * one host block of the contract's host_block_max at most, ceil(b) samples of the block
   * b on its slot's stream (the header doc): a larger shape[1] is refused, never cut to
   * its tail. A block whose inference has not completed is an on_miss event: the
   * contract's policy fills out (ANIRA_MISS_ZEROS zeros, ANIRA_MISS_HOLD_LAST the last
   * delivered block, ANIRA_MISS_BYPASS min(shape[1] of in, shape[1] of out) samples per
   * channel of the input block when in_slot is the anchored input's slot and zeros past
   * it; any other slot zeros, ANIRA_MISS_CALLBACK what the contract's anira_miss_fn
   * writes) and the call returns ANIRA_MISSED, a success: the memory is valid and the
   * stream stays time-aligned. A refusal is a failure status (ANIRA_FAILED), recorded in
   * anira_handler_rt_error; a miss is not recorded. One tensor handed over as in and out
   * is in place, and ANIRA_MISS_BYPASS leaves it where it is; input and output memory
   * that overlap under two different descriptions (an interleaved input over planar views
   * of the same bytes) are undefined on an ANIRA_MISS_BYPASS miss. release, manager_ctx
   * and acquire of the tensors are not read: the memory is borrowed until the call
   * returns. A model with several Streamed inputs is driven by one call per host block
   * over all of them (anira_handler_process_multi); separate single-slot calls per stream
   * keep the streams aligned but lose ANIRA_MISS_BYPASS (the call that does not carry the
   * anchored slot fills zeros on a miss) and measure the driver ratio's wait of the other
   * call by the block the last anchored call moved. The submit: a call that hands chunks
   * to the inference threads (worker execution, a hybrid call's offered chunks) pushes
   * them onto the session's ring of the run list, which the inference threads take in the
   * order anira_contract_set_scheduling describes, and wakes the threads asleep on the
   * semaphore of the thread group that runs the handler's work once, for all of them,
   * under ANIRA_WAIT_BLOCKING, the idle wait of the thread group that runs the handler's
   * work (the default natively: anira_context_config_set_realtime_idle_wait;
   * anira_context_config_set_normal_idle_wait under a realtime ANIRA_THREADS_SHARED): a
   * system call on the driver thread while an inference thread sleeps there (on Apple
   * platforms one semaphore_signal per thread woken), made outside RealtimeSanitizer's
   * scope (the wake alone); under ANIRA_WAIT_SPIN_BACKOFF, and while no inference thread
   * sleeps, the submit makes no system call. Such a call reads the monotonic clock once,
   * when it pushes its first chunk (or at its start, when it waits under a finite
   * budget), and its chunks' deadlines count from that read (docs/sphinx/latency.rst, "A
   * chunk's deadline"); a call that hands no chunk to the inference threads reads none
   * for them. The wait: at a resolved driver_ratio of 0
   * (anira_contract_hard_set_driver_ratio; ANIRA_DRIVER_RATIO_AUTO resolves to 0 under
   * worker execution) the call never waits. Above 0, a call that requests a Streamed
   * output (shape[1] of out above 0) waits for its block from the call's start, at most
   * the ratio's share of the call's block's period (shape[1] of the anchored tensor at
   * the contract's host_rate; a call that does not carry the anchored slot takes the
   * block the last call that carried it moved, at most host_block_max), and only until
   * the block is deliverable, as a _wait twin with a finite timeout waits
   * (anira_handler_process_wait), and until the inferences the call submitted are
   * collected where the latency counts on that (a range whose every call's inferences,
   * run from idle inference threads, end inside the call's own wait; that deadline is
   * then no miss); the latency (anira_handler_get_latency) is sized for that wait, so a
   * block the inference completes within it is delivered and not missed. The wait follows
   * the chunks' completion words by the contract's driver_wait
   * (anira_contract_hard_set_driver_wait), runs outside RealtimeSanitizer's scope (the
   * wait alone, and the submit's wake below; the non-real-time mode's wait is not
   * exempt), and is bounded by its deadline whether or not an inference thread is inside
   * its loop: a host thread that lends itself through anira_inference_thread_execute may
   * complete the block meanwhile (on a context that starts no inference threads of its
   * own anira_handler_prepare logs a Warning for a ratio above 0). Each handler's ratio
   * is its own: several handlers on one driver thread may each spend their share of every
   * block. The entry stays ANIRA_NONBLOCKING: a host that sets a ratio above 0 accepts a
   * wait of that share of each block on its thread. An inline handler
   * (ANIRA_EXECUTION_INLINE) never waits: the call runs the inferences it completes on
   * the handler's own executor, after every pre_process of the call and before it
   * collects, so the block it pops is its own inferences' and nothing it does reads a
   * clock on success; it takes their time on the host's thread instead (the plan's
   * verdict, anira_rt_verdict). A hybrid handler (ANIRA_EXECUTION_HYBRID) runs its share
   * the same way and hands a call's other chunks to the inference threads; at a
   * driver_ratio above 0 a call whose block is not deliverable then waits for the chunks
   * it needs (over a range whose calls collect what they submit, for the chunks the
   * inference threads took as well), from its start, at most the ratio's share of its
   * block's period, by the block rule and the contract's driver_wait, outside
   * RealtimeSanitizer's scope, and only where a wait can come (a chunk of an earlier call
   * in flight, or chunks this call shared): a call that runs everything itself reads no
   * clock.
   *
   * @param handler The handler.
   * @param in_ The input block of in_slot: a host tensor of the logical shape [channels,
   *   samples] in the slot's dtype, planar, read by strides or packed; shape[1] is the
   *   number of samples pushed. Never written.
   * @param in_slot The slot of in: the tensor's position in the model config's input
   *   list; a Streamed tensor. A slot is that one number everywhere: every slot, in_slot
   *   and out_slot of this header, the positions of the arrays and delivered counts of the
   *   _multi forms and of anira_miss_fn, the latency vector, the plan report's slot rows
   *   and the slot of a processor's context accessors (anira_processor_input_role and its
   *   siblings) use it, each against the list of its side. The role of the tensor decides
   *   which entries take its slot: a Streamed one the block calls, a Static one
   *   anira_handler_set_static_input / anira_handler_get_static_output or an element of a
   *   _multi form, a State one no Hard entry. A host that does not want to hard-code the
   *   number resolves it by the tensor's canonical name at setup.
   * @param out The output block of out_slot, described the same way; shape[1] is the
   *   number of samples requested. The descriptor is never written, the memory it names is.
   *   The same tensor as in for in place.
   * @param out_slot The slot of out: the tensor's position in the model config's output
   *   list; a Streamed tensor. Independent of in_slot: the two lists are unrelated, and a
   *   model's stream need not stand at the same position on both sides.
   * @returns What the entry writes to delivered. A failed status throws an AniraError.
   * Thread: [driver-thread] ANIRA_NONBLOCKING
   */
  anira_handler_process(
    handler: number,
    in_: number,
    in_slot: number,
    out: number,
    out_slot: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const delivered_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_handler_process(handler, in_, in_slot, out, out_slot, delivered_),
        'anira_handler_process'
      )
      return heap(m).HEAPU32[delivered_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * anira_handler_process over every slot at once, Static slots included. The call IS the
   * sequence it abbreviates, over the same functions: anira_handler_set_static_input for
   * every non-empty Static element of inputs, the streamed call over the Streamed
   * elements, anira_handler_get_static_output for every non-empty Static element of
   * outputs. So a Static input of the call is seen by every inference the call submits,
   * and a Static output holds the value of the latest inference the call or an earlier
   * one collected, whatever the block's status: ANIRA_MISS_ZEROS, ANIRA_MISS_HOLD_LAST
   * and ANIRA_MISS_BYPASS define nothing for a Static output, which is the stored value.
   * Under ANIRA_MISS_CALLBACK a missed block's non-empty Static output elements are
   * filled with the stored value first, then anira_miss_fn is called with these arrays
   * and may overwrite them; the get step is skipped for that block, and what the function
   * wrote never enters the store. The two arrays are handed to the copy path as they are;
   * every element is validated before anything is set or pushed, so one malformed tensor
   * refuses the whole call, no ring is written and no Static value changes. A Static
   * input element whose slot another thread is storing into at that moment
   * (anira_handler_set_static_input on a UI thread) is left out of this call, which waits
   * for no other writer: the block is processed, the slot takes the other store's value
   * as if that store had come a moment later, and nothing is recorded. Accepts planar
   * tensors for the Streamed elements, and each tensor has its own description and dtype;
   * a Static element is one block (ANIRA_TENSOR_PLANAR is refused). On a miss every
   * requested Streamed output holds what the policy says (ANIRA_MISS_BYPASS copies the
   * anchored input's block of this call into every requested streamed output of its
   * dtype). Under a resolved driver_ratio above 0 the call waits for its block as
   * anira_handler_process does when it requests a Streamed output; a call that requests
   * none (every Streamed output element empty, a model without a Streamed output) never
   * waits here, and later calls collect its inferences, the Static outputs they capture
   * with them (only a _wait twin waits for such a call).
   *
   * @param handler The handler.
   * @param inputs One tensor per input slot, in slot order and covering every slot. The
   *   element of a Streamed slot is its host block, an empty tensor (shape[1] == 0) leaves
   *   the slot out. The element of a Static slot is the whole tensor in the spec's shape
   *   and dtype, exactly what anira_handler_set_static_input takes, or an empty tensor. The
   *   element of a State slot must be an empty tensor: anira feeds declared state itself,
   *   and anything else there is ANIRA_ERROR_INVALID_ARGUMENT. Empty is a rank of 1 or more
   *   with an extent of 0 (a spec extent is never 0; a zeroed record has rank 0 and is not
   *   empty); nothing else of it is read. Never written.
   * @param num_inputs The length of inputs; must be the number of tensors of the model
   *   config's input list, State tensors included.
   * @param outputs One tensor per output slot, in slot order and covering every slot;
   *   shape[1] of a Streamed element is the request, a Static element is the whole tensor
   *   in the spec's shape and dtype (what anira_handler_get_static_output takes), an empty
   *   tensor leaves its slot untouched, and the element of a State slot must be an empty
   *   tensor. The descriptors are never written.
   * @param num_outputs The length of outputs; must be the number of tensors of the model
   *   config's output list, State tensors included.
   * @returns What the entry writes to delivered. A failed status throws an AniraError.
   * Thread: [driver-thread] ANIRA_NONBLOCKING
   */
  anira_handler_process_multi(
    handler: number,
    inputs: number,
    num_inputs: number,
    outputs: number,
    num_outputs: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const delivered_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_handler_process_multi(
          handler,
          inputs,
          num_inputs,
          outputs,
          num_outputs,
          delivered_
        ),
        'anira_handler_process_multi'
      )
      return heap(m).HEAPU32[delivered_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Pushes one block into the input ring of the slot and submits the inferences that are
   * due; nothing is popped (anira_handler_pop_data). Never waits, whatever the
   * driver_ratio: a later call collects the inferences. The submit wakes a sleeping
   * inference thread as anira_handler_process's does (a system call under the pool's
   * ANIRA_WAIT_BLOCKING). Accepts a planar tensor. A Static slot is refused (its single
   * form is anira_handler_set_static_input) and so is a State slot, which no Hard entry
   * carries, so a generator (no streamed input) has no slot this entry takes.
   *
   * @param handler The handler.
   * @param in_ The input block of the slot, as in anira_handler_process.
   * @param slot The slot: the tensor's position in the model config's input list; a
   *   Streamed tensor.
   * @returns ANIRA_OK, or a failure as in anira_handler_process (the checks of in),
   *   recorded in anira_handler_rt_error. A failed status throws an AniraError.
   * Thread: [driver-thread] ANIRA_NONBLOCKING
   */
  anira_handler_push_data(handler: number, in_: number, slot: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_handler_push_data(handler, in_, slot),
      'anira_handler_push_data'
    )
  }

  /**
   * anira_handler_push_data over every input slot at once: anira_handler_set_static_input
   * for every non-empty Static element, then the push of the Streamed elements. Never
   * waits. Accepts planar tensors for the Streamed elements.
   *
   * @param handler The handler.
   * @param inputs One tensor per input slot, as in anira_handler_process_multi.
   * @param num_inputs The length of inputs; must be the number of tensors of the model
   *   config's input list, State tensors included.
   * @returns ANIRA_OK, or a failure as in anira_handler_process_multi (the checks of
   *   inputs), recorded in anira_handler_rt_error. A failed status throws an AniraError.
   * Thread: [driver-thread] ANIRA_NONBLOCKING
   */
  anira_handler_push_data_multi(
    handler: number,
    inputs: number,
    num_inputs: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_handler_push_data_multi(handler, inputs, num_inputs),
      'anira_handler_push_data_multi'
    )
  }

  /**
   * Collects the completed inferences and pops one block from the output ring of the
   * slot; on a generator the request also pulls the next inference, whose submit wakes a
   * sleeping inference thread as anira_handler_process's does. At a resolved driver_ratio
   * of 0 it never waits, and it reads the clock only to date the chunks it hands to the
   * inference threads, once, as anira_handler_process does; above 0 a request (shape[1]
   * above 0) waits for its block as anira_handler_process does (over a range whose calls
   * collect what they submit, also for the inferences the push before it submitted), at
   * most the ratio's share of the call's block's period from the call's start: the pop's
   * own request on the anchored output of a generator, else the block the last push or
   * process carried on the anchored input (at most host_block_max). Accepts a planar
   * tensor. A missed block follows the miss policy and returns ANIRA_MISSED, where
   * ANIRA_MISS_BYPASS delivers zeros (a pop has no input block to pass through).
   *
   * @param handler The handler.
   * @param out The output block of the slot, as in anira_handler_process; shape[1] is the
   *   request.
   * @param slot The slot: the tensor's position in the model config's output list; a
   *   Streamed tensor (a Static slot is refused: its single form is
   *   anira_handler_get_static_output; a State slot is refused: no Hard entry carries it).
   * @returns What the entry writes to delivered. A failed status throws an AniraError.
   * Thread: [driver-thread] ANIRA_NONBLOCKING
   */
  anira_handler_pop_data(handler: number, out: number, slot: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const delivered_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_handler_pop_data(handler, out, slot, delivered_),
        'anira_handler_pop_data'
      )
      return heap(m).HEAPU32[delivered_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * anira_handler_pop_data over every output slot at once: the pop of the Streamed
   * elements, then anira_handler_get_static_output for every non-empty Static element
   * (under ANIRA_MISS_CALLBACK as in anira_handler_process_multi); an output whose tensor
   * is empty is left untouched. Under a resolved driver_ratio above 0 it waits as
   * anira_handler_pop_data does when it requests a Streamed output, and never when it
   * requests none. Accepts planar tensors for the Streamed elements.
   *
   * @param handler The handler.
   * @param outputs One tensor per output slot, as in anira_handler_process_multi.
   * @param num_outputs The length of outputs; must be the number of tensors of the model
   *   config's output list, State tensors included.
   * @returns What the entry writes to delivered. A failed status throws an AniraError.
   * Thread: [driver-thread] ANIRA_NONBLOCKING
   */
  anira_handler_pop_data_multi(
    handler: number,
    outputs: number,
    num_outputs: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const delivered_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_handler_pop_data_multi(handler, outputs, num_outputs, delivered_),
        'anira_handler_pop_data_multi'
      )
      return heap(m).HEAPU32[delivered_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Stores the value of a Static input in the handler: the whole tensor, copied into a
   * buffer of the slot that no inference reads and then published as the slot's value
   * with one atomic exchange, so an inference never sees a torn tensor. Every inference
   * submitted after the call sees the new value, materialised into the model's input
   * tensor ahead of the processor's pre_process; a value set between two Hard calls
   * applies from the next submitted inference on. The store is the handler's, zeroed at
   * anira_handler_create, never resized, untouched by anira_handler_prepare and
   * anira_handler_reset: the entry is legal from create on, a value set before prepare
   * survives it, and a callback of any control entry may call it (an engine's or a
   * processor's prepare, of anira_handler_prepare and of anira_handler_add_variant
   * alike). 'Fits' is a check, never a clamp: there is no partial Static tensor and no
   * count. Legal on any thread, beside the playing stream too: a UI thread stores a
   * parameter while the driver thread processes. The driver thread, which takes the value
   * when it submits a chunk, never waits for a store and never retries: a slot holds
   * three buffers, the one the chunks read, the one a store writes and the one that
   * changes hands between them. One store of a slot at a time: a call that meets another
   * thread inside its store of the same slot stores nothing and returns
   * ANIRA_ERROR_CONCURRENT_CALL (call again); of two stores that do not overlap the later
   * one wins. No allocation, no lock, no wait.
   *
   * @param handler The handler; prepared or not.
   * @param slot The slot: the tensor's position in the model config's input list; a
   *   Static tensor. A slot of any other role is refused.
   * @param tensor The whole tensor: a host tensor of exactly the spec's rank, extents and
   *   dtype (any dtype, the spec's; a Channel axis of any extent is one of its axes), over
   *   one block of host memory read by its strides in elements, all-zero strides being
   *   packed row-major. Never written; release, manager_ctx and acquire are not read, the
   *   memory is borrowed until the call returns.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or tensor, a slot
   *   out of range, a Streamed or a State slot, a domain other than ANIRA_DOMAIN_HOST and
   *   ANIRA_DOMAIN_HOST_PINNED, a rank or an extent other than the spec's (an empty tensor
   *   and a zeroed record included), NULL memory, a negative stride, a stride of 0 on an
   *   axis longer than 1 unless every stride is 0, memory that does not start on a multiple
   *   of the element size; ANIRA_ERROR_NOT_SUPPORTED for ANIRA_TENSOR_PLANAR (a Static
   *   tensor is one block) and for a flag bit this library does not know;
   *   ANIRA_ERROR_CONFIG for a dtype other than the spec's (nothing converts). Checked in
   *   the order slot, domain, flags, rank and extents, dtype, memory and strides. Each of
   *   these failures but the NULL handler is recorded in anira_handler_rt_error and logged
   *   once through the real-time queue; a refused call stores nothing.
   *   ANIRA_ERROR_CONCURRENT_CALL, behind every check, while another thread is inside its
   *   store of the same slot (another anira_handler_set_static_input, or a _multi form that
   *   carries the slot): a legal overlap, nothing stored, nothing recorded and nothing
   *   logged; call again. A failed status throws an AniraError.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_handler_set_static_input(handler: number, slot: number, tensor: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_handler_set_static_input(handler, slot, tensor),
      'anira_handler_set_static_input'
    )
  }

  /**
   * Reads the value of a Static output: the whole tensor the latest collected inference
   * produced, never torn. The handler captures it from the model's output tensor behind
   * the last processor's post_process, when a Hard entry collects the inference; after a
   * Hard call it is the value of the latest inference that call or an earlier one
   * collected. All zeros before the first capture. A chunk that completed as zeros
   * (dropped, or failed in a processor or in the engine) captures nothing, and
   * anira_handler_reset and anira_handler_prepare leave the store alone: it holds what
   * the model produced last. The miss policies define nothing for a Static output, and
   * what an anira_miss_fn writes into a caller's tensor never enters the store. Legal
   * from anira_handler_create on, on any thread and from several at once, beside the
   * playing stream too: a UI thread reads a meter while the driver thread processes. The
   * capture on the driver thread never waits for a reader. A read on another thread that
   * overlaps a capture takes its copy again, until one copy lies between two captures: it
   * takes no lock and holds the driver thread up by nothing, and it normally ends with
   * its next copy, but it has no fixed bound (the captures of one block's chunks follow
   * one another closely, and a driver thread that is preempted inside a capture keeps the
   * read going until it runs again). So a reader must not be a thread that keeps the
   * driver thread from running, such as a real-time thread of higher priority on the
   * driver thread's core. A read on the driver thread overlaps no capture. No allocation,
   * no lock.
   *
   * @param handler The handler; prepared or not. Not const: a refusal is recorded in its
   *   rt_error.
   * @param slot The slot: the tensor's position in the model config's output list; a
   *   Static tensor. A slot of any other role is refused.
   * @param out The whole tensor, described as for anira_handler_set_static_input; the
   *   descriptor is never written, the memory it names is, by its strides.
   * @returns ANIRA_OK; the failures of anira_handler_set_static_input but
   *   ANIRA_ERROR_CONCURRENT_CALL (a read meets no other call), and
   *   ANIRA_ERROR_INVALID_ARGUMENT for ANIRA_TENSOR_READ_ONLY on out. Every failure but the
   *   NULL handler is recorded in anira_handler_rt_error; a refused call writes nothing. A
   *   failed status throws an AniraError.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_handler_get_static_output(handler: number, slot: number, out: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_handler_get_static_output(handler, slot, out),
      'anira_handler_get_static_output'
    )
  }

  /**
   * The stream latency of one output in samples of that output, valid from prepare on and
   * not while anira_handler_prepare runs: the 2.x arithmetic including the driver_ratio
   * credit: under a resolved driver_ratio above 0 the ordinary Hard entries wait for
   * their block up to that share of its period, and the latency counts on that wait. A
   * generator counts from its first process or pop after prepare or reset. Where the Hard
   * contract declared a stream latency for the slot (anira_contract_hard_set_latency),
   * that figure replaces the computed one.
   *
   * @param handler A prepared handler.
   * @param slot The slot: the tensor's position in the model config's output list.
   * @returns The latency; 0 for an output that is not Streamed (Static, State), a NULL or
   *   unprepared handler, a handler prepared under an Async contract (no stream) or an
   *   index out of range.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_handler_get_latency(handler: number, slot: number): number {
    const m = this.module
    return m._anira_handler_get_latency(handler, slot) >>> 0
  }

  /**
   * The latency vector, index-aligned with the output list; valid from prepare on and not
   * while anira_handler_prepare runs. A slot the Hard contract declared a stream latency
   * for (anira_contract_hard_set_latency) reports that figure.
   *
   * @param handler A prepared handler.
   * @param count In: the capacity of out; out: the number of output tensors.
   * @param out Receives one latency per output slot, in slot order: one entry per tensor
   *   of the model config's output list, 0 for one that is not Streamed (Static, State) and
   *   for every slot of a handler prepared under an Async contract; or NULL to ask for the
   *   count.
   * @returns ANIRA_OK; ANIRA_INCOMPLETE when out is too short (count holds the total);
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or count; ANIRA_ERROR_NOT_PREPARED
   *   before a successful prepare. A failed status throws an AniraError.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_handler_get_latencies(handler: number, count: number, out: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_handler_get_latencies(handler, count, out),
      'anira_handler_get_latencies'
    )
  }

  /**
   * Collects the completed inferences without waiting (running the post-processing of
   * each) and reports the samples waiting in the output ring of one channel; right after
   * prepare that is the reported latency.
   *
   * @param handler The handler; not const, the call collects completed inferences.
   * @param slot The slot: the tensor's position in the model config's output list.
   * @param channel The channel, below the output's channel count.
   * @returns What the entry writes to out. A failed status throws an AniraError.
   * Thread: [driver-thread] ANIRA_NONBLOCKING
   */
  anira_handler_get_available_samples(
    handler: number,
    slot: number,
    channel: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_handler_get_available_samples(handler, slot, channel, out_),
        'anira_handler_get_available_samples'
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Wait-free stream reset: the rings return to their post-prepare state (the latency
   * zeros re-seeded), in-flight results are discarded when they complete, the held block
   * of ANIRA_MISS_HOLD_LAST is dropped. Declared state (ANIRA_ROLE_STATE) is
   * re-initialised to zeros: not by this call, which stays one generation bump, but on
   * the inference thread at the first inference of the new stream, so an inference still
   * in flight across the reset can never seed the new stream with its state. The state a
   * session-exclusive engine keeps inside itself and the state a processor keeps between
   * chunks are re-initialised through their reset slots (anira_engine_desc.reset on the
   * inference thread, anira_processor_desc.reset on the thread that runs pre_process) at
   * the first chunk of the new stream; without a reset slot they stay untouched. Clears
   * anira_handler_rt_error and re-arms the real-time latches, logging the count of
   * failures suppressed since the last prepare or reset through the real-time queue.
   *
   * @param handler The handler; NULL is a no-op.
   * Thread: [driver-thread] ANIRA_NONBLOCKING
   */
  anira_handler_reset(handler: number): void {
    const m = this.module
    m._anira_handler_reset(handler)
  }

  /**
   * The last real-time failure recorded on the handler: a contract violation of an
   * ANIRA_NONBLOCKING or _wait entry (ANIRA_ERROR_NOT_PREPARED,
   * ANIRA_ERROR_WRONG_CONTRACT, ANIRA_ERROR_CONFIG, ANIRA_ERROR_INVALID_STATE,
   * ANIRA_ERROR_INVALID_ARGUMENT, ANIRA_ERROR_NOT_SUPPORTED for a host tensor with a flag
   * this library does not know, ANIRA_ERROR_NOT_FOUND for an anira_handler_set_variant or
   * anira_handler_set_backend whose pair has no plan, ANIRA_ERROR_CONCURRENT_CALL for a
   * driver-thread entry that overlapped another one) or ANIRA_ERROR_ENGINE after a failed
   * inference (its output is zeros), or ANIRA_ERROR_CAPACITY after a hop the scheduler
   * dropped because no inference slot was free (its output is the miss policy's fill, at
   * its stream position) or because its session's ring of the run list had no room for
   * its chunk (its output is zeros at its stream position; the ring holds the whole chunk
   * pool, so only an anira bug gets there, logged once per prepare). An entry's
   * ANIRA_ERROR_CAPACITY return is back-pressure and never lands here, and neither does
   * the ANIRA_ERROR_CONCURRENT_CALL of a selection entry or of
   * anira_handler_set_static_input, a legal overlap. Last-wins; cleared by prepare and
   * reset. Each kind is logged once per prepare or reset through the real-time queue (a
   * violation flagged ANIRA_LOG_RECORD_CONTRACT_VIOLATION), later occurrences are counted
   * and the drain reports a persisting condition at most every 10 seconds. One relaxed
   * load: readable from any thread, a callback, a crash handler.
   *
   * @param handler The handler.
   * @returns ANIRA_OK when nothing was recorded since the last prepare or reset (or for a
   *   NULL handler); else the status. The status is returned, never thrown.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_handler_rt_error(handler: number): number {
    const m = this.module
    return m._anira_handler_rt_error(handler)
  }

  /**
   * anira_handler_process that waits for the block's inference, by the host's timeout
   * instead of the driver_ratio; an inline handler's (ANIRA_EXECUTION_INLINE) runs the
   * call's inferences itself and waits for nothing, with or without an inference thread,
   * as its ANIRA_NONBLOCKING entry does. A hybrid handler's (ANIRA_EXECUTION_HYBRID) runs
   * its share itself and waits by the timeout, by the rules below, for the chunks the
   * inference threads took; it is not refused for want of an inference thread (its call
   * is inline's work then), only when a chunk an inference thread holds finds none inside
   * its loop. A finite timeout counts from the start of the call and waits only until the
   * call's block is deliverable, at most to the timeout: every requested Streamed
   * output's ring holds the block, and the late samples of a missed block before it,
   * which the call discards first. Later inferences in flight are not waited for: one
   * done by the time the block is ready is collected by this call, one not done yet by a
   * later call, and a Static output it captures arrives with the call that collects it.
   * Over a range whose every call's inferences, run from idle inference threads, end
   * inside the call's own wait, the latency and the inference slots count on each call
   * collecting the inferences it submitted: there a call also waits, at most to the
   * timeout, until they are collected, and that timeout is no miss. A call that requests
   * no Streamed output (a _multi form that pops nothing, a model without a Streamed
   * output) waits until the inferences it submitted itself are collected.
   * ANIRA_WAIT_FOREVER waits for every inference in flight, this call's included. Each
   * inference is waited for on its completion word by the contract's driver_wait
   * (anira_contract_hard_set_driver_wait): the backoff schedule's immediate and paused
   * looks and then asleep on its semaphore under ANIRA_WAIT_BLOCKING, the native default,
   * or polling the word with a backoff whose every sleep ends at the deadline at the
   * latest under ANIRA_WAIT_SPIN_BACKOFF. A block not completed at the timeout is an
   * on_miss event as in the ANIRA_NONBLOCKING entry, ANIRA_MISSED. Without an inference
   * thread inside its loop (anira_inference_thread_run_loop, or the context's thread
   * groups) the call does what the ANIRA_NONBLOCKING entry does, records
   * ANIRA_ERROR_INVALID_STATE in anira_handler_rt_error and returns it at once; a thread
   * leaving during a wait is noticed within 10 ms. A host that pumps
   * anira_inference_thread_execute itself is not counted and uses the ANIRA_NONBLOCKING
   * entries. Accepts a planar tensor. Legal from the driver thread only if the host
   * accepts a wait there; on WebAssembly every wait spins. On an audio thread the wait is
   * a priority inversion by construction: the audio thread waits for an inference only an
   * inference thread, at a lower priority, can complete, and a semaphore or a futex has
   * no owner to inherit the priority, so only the timeout bounds it (the troubleshooting
   * page's ordering rule). Whatever thread calls it is the handler's driver thread for
   * the length of the call, the wait included: a _wait twin never overlaps another
   * driver-thread entry or _wait twin of the same handler (ANIRA_ERROR_CONCURRENT_CALL).
   *
   * @param handler The handler.
   * @param in_ The input block of in_slot, as in anira_handler_process.
   * @param in_slot The slot of in: the tensor's position in the model config's input
   *   list; a Streamed tensor, as in anira_handler_process.
   * @param out The output block of out_slot, as in anira_handler_process; the same tensor
   *   as in for in place.
   * @param out_slot The slot of out: the tensor's position in the model config's output
   *   list; a Streamed tensor, independent of in_slot, as in anira_handler_process.
   * @param timeout_ms How long to wait for the block, counted from the start of the call:
   *   0 or more milliseconds (a value at or above 1e12 is without limit), or
   *   ANIRA_WAIT_FOREVER, without limit and for every inference in flight. Any other
   *   negative value and NaN are ANIRA_ERROR_INVALID_ARGUMENT, recorded (3.0.0-alpha's
   *   ANIRA_WAIT_CONTRACT, -2.0, among them: the ordinary entry waits by the driver_ratio).
   * @returns What the entry writes to delivered. A failed status throws an AniraError.
   * Thread: [any-thread, blocking]
   */
  anira_handler_process_wait(
    handler: number,
    in_: number,
    in_slot: number,
    out: number,
    out_slot: number,
    timeout_ms: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const delivered_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_handler_process_wait(
          handler,
          in_,
          in_slot,
          out,
          out_slot,
          delivered_,
          timeout_ms
        ),
        'anira_handler_process_wait'
      )
      return heap(m).HEAPU32[delivered_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * anira_handler_process_multi that waits for the block's inference, as
   * anira_handler_process_wait does. Accepts planar tensors.
   *
   * @param handler The handler.
   * @param inputs One tensor per input slot, as in anira_handler_process_multi.
   * @param num_inputs The length of inputs; must be the number of tensors of the model
   *   config's input list, State tensors included.
   * @param outputs One tensor per output slot, as in anira_handler_process_multi.
   * @param num_outputs The length of outputs; must be the number of tensors of the model
   *   config's output list, State tensors included.
   * @param timeout_ms As in anira_handler_process_wait.
   * @returns What the entry writes to delivered. A failed status throws an AniraError.
   * Thread: [any-thread, blocking]
   */
  anira_handler_process_multi_wait(
    handler: number,
    inputs: number,
    num_inputs: number,
    outputs: number,
    num_outputs: number,
    timeout_ms: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const delivered_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_handler_process_multi_wait(
          handler,
          inputs,
          num_inputs,
          outputs,
          num_outputs,
          delivered_,
          timeout_ms
        ),
        'anira_handler_process_multi_wait'
      )
      return heap(m).HEAPU32[delivered_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * anira_handler_pop_data that waits for the block's inference, as
   * anira_handler_process_wait does: a finite timeout until the block is deliverable
   * (over a range whose calls collect what they submit, until the inferences in flight
   * are collected too), ANIRA_WAIT_FOREVER for every inference in flight. A block not
   * completed at the timeout is ANIRA_MISSED (ANIRA_MISS_BYPASS delivers zeros, a pop has
   * no input block to pass through). Accepts a planar tensor.
   *
   * @param handler The handler.
   * @param out The output block of the slot, as in anira_handler_process; shape[1] is the
   *   request.
   * @param slot The slot: the tensor's position in the model config's output list.
   * @param timeout_ms As in anira_handler_process_wait.
   * @returns What the entry writes to delivered. A failed status throws an AniraError.
   * Thread: [any-thread, blocking]
   */
  anira_handler_pop_data_wait(
    handler: number,
    out: number,
    slot: number,
    timeout_ms: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const delivered_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_handler_pop_data_wait(handler, out, slot, delivered_, timeout_ms),
        'anira_handler_pop_data_wait'
      )
      return heap(m).HEAPU32[delivered_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * anira_handler_pop_data_multi that waits for the block's inference, as
   * anira_handler_pop_data_wait does. Accepts planar tensors.
   *
   * @param handler The handler.
   * @param outputs One tensor per output slot, as in anira_handler_process_multi.
   * @param num_outputs The length of outputs; must be the number of tensors of the model
   *   config's output list, State tensors included.
   * @param timeout_ms As in anira_handler_pop_data_wait.
   * @returns What the entry writes to delivered. A failed status throws an AniraError.
   * Thread: [any-thread, blocking]
   */
  anira_handler_pop_data_multi_wait(
    handler: number,
    outputs: number,
    num_outputs: number,
    timeout_ms: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const delivered_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_handler_pop_data_multi_wait(
          handler,
          outputs,
          num_outputs,
          delivered_,
          timeout_ms
        ),
        'anira_handler_pop_data_multi_wait'
      )
      return heap(m).HEAPU32[delivered_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The wake of the end of every job submitted with these options (anira_job_end_fn): the
   * pair is copied into the job's record at its submit, so the options may change
   * afterwards. The wake runs behind the job's end, so a host that saw the end by a look
   * or a wait may find it still running: fn and what user_data points to stay valid until
   * the handler's next prepare or its destroy returns, which wait for every running job.
   * A job a prepare or a destroy of the handler cancels with no window of it in flight
   * (queued, or a Streamed job between two of its windows) gets no wake, and its ticket
   * answers ANIRA_ERROR_TICKET_STALE behind that call: a host that waits for a wake per
   * job it submitted stops waiting, once that call returns, for the jobs it has seen no
   * wake of. Nor does a job that anira_handler_remove_variant cancels with no window of
   * it in flight, a job of the removed variant: its ticket stays open, ended
   * ANIRA_TICKET_CANCELLED, so such a host reaps the variant's jobs with
   * anira_handler_ended behind the removal's return; a job of it with a window in flight
   * gets its wake behind the last of them, before the removal returns. Natively only: on
   * WebAssembly no thread of the page may run it (a parked Worker's realm is not the
   * host's), and a host there looks with anira_handler_ended or waits on its own
   * schedule.
   *
   * @param options The options.
   * @param fn The wake, or NULL for none (default).
   * @param user_data Handed to fn as it is; never read by anira.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL options;
   *   ANIRA_ERROR_NOT_SUPPORTED on WebAssembly for a non-NULL fn (NULL clears, and
   *   succeeds). A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_job_options_set_on_end(options: number, fn: number, user_data: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_job_options_set_on_end(options, fn, user_data),
      'anira_job_options_set_on_end'
    )
  }

  /**
   * Submits a job and hands out its ticket, from any thread, a host's audio thread
   * included: the tensors are checked against their slots (domain, rank, extents, dtype,
   * flags, the window), a free ticket is claimed, the descriptors are copied into the
   * job's record with its plan, and the job joins the end of its handler's queue on the
   * run list; one inference thread asleep on the run list is woken, whether the job may
   * start now or not (natively one system call while one sleeps, outside
   * RealtimeSanitizer's scope for that call alone; on WebAssembly the parked Workers look
   * at the run list; a job that may not start yet makes it a spurious wake). Nothing is
   * allocated and no lock is taken. A Buffer input whose Time axis the job sets must hold
   * a legal window: its extent within [window_min, the effective maximum], the effective
   * maximum being the smaller of the spec's window_max and the contract's window_max
   * (counted in the anchor's elements; a tensor that follows the anchor by a time ratio
   * in its own elements by that ratio), on the window quantum's grid; a job below
   * window_min or off the grid is refused (ANIRA_PAD_REJECT, the default) or padded with
   * zeros up to the next legal window and its outputs trimmed back (ANIRA_PAD_ZEROS,
   * staged; ANIRA_ERROR_CONFIG over a data-dependent output with a Time axis the job
   * sets, which the engine writes at the padded window and nothing trims back); a job
   * above the effective maximum is refused: a Buffer is one inference, never cut. Every
   * other Buffer tensor follows the anchor by its time ratio, exactly, or, an input
   * without a ratio, is a legal window of its own; the extent a follower's inference runs
   * at (the anchor's run extent by the ratio, a discarded output's too) must be a legal
   * window of the follower's own spec, else the job is refused. A Streamed tensor is the
   * job's whole stretch (see the header): the anchor's (a Streamed input, or a
   * generator's Streamed output) sets the job's extent, every other Streamed tensor runs
   * that extent by its time ratio, rounded up (one element of an analyser's output per
   * hop the job starts), a Streamed input is never empty (a continued job's aside), and
   * the job is cut into windows (anira_ticket_info.chunks); its pad option decides a job
   * whose extent fits the largest legal anchor hop and is no legal hop (refused, or
   * padded), and a job whose stream (its extent and its tail flush) fits one window runs
   * in one shot at the next legal hop at or above it. Without a tail flush a head trim
   * may not pass the job's stream, and a destination's elements past the stream are
   * zeros. A continued job (ANIRA_JOB_STREAM_CONTINUE) of a model whose Streamed anchor
   * is an input continues the handler's stream instead (see the header): its Streamed
   * inputs are copied into the stream's ring here, nonblocking, and anira reads them no
   * more (the host may reuse the buffers when submit returns; the job's other inputs are
   * borrowed as a NEW job's), possibly empty together (a job that adds nothing, a flush);
   * its extent is any up to 2 * parallel + 1 of the anchor's largest legal hops plus the
   * host's block maximum (anira_contract_async_set_host_block_max), on every Streamed
   * input's time ratio grid, and needs no legal window or pad; its windows are those its
   * stream completes, possibly none (the job then ends DONE without an inference); its
   * Streamed destinations are capacities: a job whose windows write more than one holds
   * is no refusal, it ends ANIRA_TICKET_FAILED (ANIRA_ERROR_CAPACITY, the needed extent
   * in anira_handler_ticket_error) at its start, without an inference, nothing written,
   * its loss reported by the next job of its stream (anira_ticket_info.discontinuity).
   * One continued submit of a handler runs at a time, and a stream has one order: its
   * continued jobs, and the NEW jobs that end it, come from one thread or from threads
   * the host orders (a NEW job submitted at the same time as a continued one may end the
   * stream before it or behind it). A generator's continued job (a Streamed output
   * anchor) is a stretch of its own that carries the declared state; one of a model with
   * a Streamed output anchor and a Streamed input is refused. A tensor that conforms
   * binds in place where the plan binds the slot in place, every other one is staged (see
   * the header); under an unbounded effective maximum anira stages nothing of the job's
   * size, and a tensor that would be staged, or a job off the grid, is refused. A job's
   * plan is the one selected now (anira_handler_set_plan, _set_variant, _set_backend), or
   * the one its options choose: a variant (anira_ext_job_variant) and a backend
   * (anira_ext_job_backend), each moving its axis of the selected plan as
   * anira_handler_set_variant and _set_backend move the selection, both naming the pair;
   * the selection does not move. A pair without a plan refuses the submit with
   * ANIRA_ERROR_NOT_FOUND, and no ticket is made: the one refusal at submit an extension
   * of the job causes, since no job could run on a plan that does not exist. The plan is
   * read from the plan table through one of eight reader slots for the handler's
   * submitters, each claimed by one compare-and-swap for the call; a submit that finds
   * all eight held answers ANIRA_ERROR_CAPACITY, as rare as eight submits on one handler
   * at one instant. A job whose options carry an extension nothing consumes is no
   * refusal: the submit hands out its ticket, and the job ends ANIRA_TICKET_FAILED at its
   * start, without an inference, on the inference thread that would have run it
   * (ANIRA_ERROR_EXTENSION_UNCONSUMED, anira_handler_ticket_error), its wake there too. A
   * refusal returns at once and leaves no ticket; every one but ANIRA_ERROR_CAPACITY is
   * recorded in anira_handler_rt_error and logged once through the real-time queue,
   * naming the slot, while ANIRA_ERROR_CAPACITY is back-pressure, counted as refused
   * (anira_handler_job_counts) and not recorded.
   *
   * @param handler A handler prepared under an Async contract.
   * @param inputs One tensor per slot of the model config's input list (see the header):
   *   a Buffer input's whole tensor, a Static input's value or the empty tensor, the empty
   *   tensor for a State input. Host memory (ANIRA_DOMAIN_HOST or
   *   ANIRA_DOMAIN_HOST_PINNED), the spec's dtype (nothing converts) and rank, every extent
   *   the spec's but a Time axis the job sets; read by its strides in elements (all-zero
   *   strides being packed row-major), or ANIRA_TENSOR_PLANAR (one pointer per index of the
   *   first axis, the strides of the other axes applied inside each). The descriptors are
   *   copied; the memory is borrowed until the job has ended, and so is a planar tensor's
   *   array of plane pointers (anira_tensor_init_host_planar).
   * @param num_inputs The length of inputs: the number of tensors of the model config's
   *   input list, State tensors included.
   * @param outputs One tensor per slot of the output list: a Buffer output's destination,
   *   its Time extent the job's anchor extent by the output's time ratio (1:1 without one),
   *   a data-dependent axis (ANIRA_DATA_DEPENDENT) at the capacity the host gives it; a
   *   Static output's destination; or the empty tensor, which discards the output (not for
   *   a data-dependent output, whose destination is its capacity). Never
   *   ANIRA_TENSOR_READ_ONLY. The descriptors are copied; the memory is borrowed and
   *   written until the job has ended.
   * @param num_outputs The length of outputs: the number of tensors of the model config's
   *   output list, State tensors included.
   * @param options The job's options, or NULL for the defaults (ANIRA_PAD_REJECT, the
   *   selected plan); read during the call. Their job_variant and job_backend extensions
   *   (anira_ext_job_variant, anira_ext_job_backend) choose the job's plan. Any other
   *   extension on them, which nothing consumes, fails the job, never the submit: the
   *   ticket is handed out, and the job ends ANIRA_TICKET_FAILED at its start
   *   (anira_job_options_set_ext).
   * @param deadline_ms The job's absolute deadline in anira_now_ms; negative for the
   *   contract's relative deadline from now (anira_contract_async_set_deadline), or none
   *   without one. It orders the job among its handler's priority's jobs (earliest first)
   *   under REALTIME, and nothing under NORMAL (a handler's jobs start in submit order, the
   *   handlers by their fair share); one past the clock's range (about 292 years) is none;
   *   not finite is refused. Under both classes it judges the job: a job that completes
   *   past it ends ANIRA_TICKET_LATE, and under the contract's ANIRA_LATE_DROP the job's
   *   first chunk boundary past it cancels the job (ANIRA_TICKET_CANCELLED,
   *   ANIRA_ERROR_DEADLINE; anira_contract_async_set_policy), as does admission where the
   *   job's plan has a figure and the job's projected end lies past it.
   * @param job_user_data The host's pointer for the job, read back by
   *   anira_handler_ticket_user_data; never dereferenced.
   * @returns What the entry writes to out. A failed status throws an AniraError.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_handler_submit(
    handler: number,
    inputs: number,
    num_inputs: number,
    outputs: number,
    num_outputs: number,
    options: number,
    deadline_ms: number,
    job_user_data: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_handler_submit(
          handler,
          inputs,
          num_inputs,
          outputs,
          num_outputs,
          options,
          deadline_ms,
          job_user_data,
          out_
        ),
        'anira_handler_submit'
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The status of a ticket's job: ANIRA_TICKET_PENDING until anira ends it, then its
   * final status (DONE, LATE, CANCELLED, FAILED), which stays until the host closes the
   * ticket. One atomic load, no allocation, no lock.
   *
   * @param handler A handler prepared under an Async contract.
   * @param ticket A ticket anira_handler_submit handed out.
   * @returns The status; ANIRA_TICKET_FAILED for a NULL or unprepared handler, a Hard
   *   handler, ANIRA_TICKET_INVALID, and a stale ticket (closed, its slot taken by a later
   *   job).
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_handler_ticket_status(handler: number, ticket: number): number {
    const m = this.module
    return m._anira_handler_ticket_status(handler, ticket) >>> 0
  }

  /**
   * Waits for one job to end and answers its status, as anira_handler_ticket_status does.
   * Natively the wait is the one of ANIRA_WAIT_BLOCKING: a short spin, then a sleep on a
   * semaphore of the waiting thread's own, which every end of the handler's jobs posts
   * while the thread sleeps (up to 64 threads sleep on one handler at once; one beyond
   * them polls). On WebAssembly it polls, as the driver thread's wait does, and a page's
   * main thread must not wait. Any number of threads may wait at once, for one ticket or
   * for several. Refused from inside a chunk of the handler (an on_end wake, an engine's
   * call, a processor's hook, which hold what the job may wait for); never from another
   * callback of anira, from a thread that pumps the inference
   * (anira_inference_thread_execute), which would wait for itself, nor beside a prepare
   * or destroy of the handler, which are control entries. It neither closes nor cancels.
   *
   * @param handler A handler prepared under an Async contract.
   * @param ticket A ticket anira_handler_submit handed out.
   * @param timeout_ms How long to wait for the job's end, counted from the start of the
   *   call: 0 or more milliseconds (0 looks once; a value at or above 1e12 is without
   *   limit), or ANIRA_WAIT_FOREVER, without limit. Any other negative value and NaN answer
   *   ANIRA_TICKET_FAILED.
   * @returns The job's final status once it has ended; ANIRA_TICKET_PENDING at the
   *   timeout; ANIRA_TICKET_FAILED for a NULL or unprepared handler, a Hard handler,
   *   ANIRA_TICKET_INVALID, a stale ticket (closed, its slot taken by a later job), a
   *   timeout the parameter refuses, and a call from inside a chunk of the handler.
   * Thread: [thread-safe]
   */
  anira_handler_ticket_wait(handler: number, ticket: number, timeout_ms: number): number {
    const m = this.module
    return m._anira_handler_ticket_wait(handler, ticket, timeout_ms) >>> 0
  }

  /**
   * What anira_ticket_info reports of a ticket's job, at any point of its life: the
   * status, the plan, the progress, the staged copies and the times. No allocation, no
   * lock.
   *
   * @param handler A handler prepared under an Async contract.
   * @param ticket A ticket anira_handler_submit handed out.
   * @param out The record to fill, its struct_size set (ANIRA_TICKET_INFO_INIT); filled
   *   within that size.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or out, or a
   *   struct_size below the record's head (its first four fields);
   *   ANIRA_ERROR_NOT_PREPARED; ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_TICKET_STALE for
   *   ANIRA_TICKET_INVALID and a stale ticket (nothing written). A failed status throws an
   *   AniraError.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_handler_ticket_info(handler: number, ticket: number, out: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_handler_ticket_info(handler, ticket, out),
      'anira_handler_ticket_info'
    )
  }

  /**
   * Why a ticket's job ended CANCELLED or FAILED. CANCELLED: ANIRA_OK with "cancelled"
   * for the host's anira_handler_ticket_cancel; ANIRA_ERROR_DEADLINE for a job
   * ANIRA_LATE_DROP cancelled at a chunk boundary past its deadline, the message naming
   * how far past the deadline the boundary came, the deadline (anira_now_ms) and the
   * windows that ran of the job's, or at admission, the message naming its windows,
   * parallel, the rounds of the plan's figure they take, the figure, how far past the
   * deadline its projected end lies and the deadline; ANIRA_ERROR_NOT_FOUND for a job
   * whose variant anira_handler_remove_variant removed before all its windows ran (the
   * message names the job's plan; only its done prefix,
   * anira_ticket_info.chunks_in_order, is final: a window taken but not begun at the cut
   * is skipped too; a job the host cancelled before keeps ANIRA_OK, "cancelled", and a
   * job past its deadline that a boundary had cut keeps ANIRA_ERROR_DEADLINE); a job a
   * prepare or a destroy of the handler cancelled goes with the handler's ticket table in
   * this pre-release: its ticket answers ANIRA_ERROR_TICKET_STALE. FAILED: the status of
   * what failed with a message naming it: an engine's status (ANIRA_ERROR_ENGINE and the
   * like, naming the plan), a processor's inference hook's, ANIRA_ERROR_CAPACITY for a
   * data-dependent output the model made past its destination's capacity (the message
   * names the slot, the axis, the capacity and the extent it needs),
   * ANIRA_ERROR_EXTENSION_UNCONSUMED for an extension of the job's options that nothing
   * consumes. The message is composed on the call, into the caller's record: no
   * allocation, no lock.
   *
   * @param handler A handler prepared under an Async contract.
   * @param ticket A ticket anira_handler_submit handed out.
   * @param out Receives why the job ended CANCELLED or FAILED: the status and the
   *   message; ANIRA_OK and an empty message for a job that is pending or ended DONE or
   *   LATE. The record is the result, not a failure of this call.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or out;
   *   ANIRA_ERROR_NOT_PREPARED; ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_TICKET_STALE for
   *   ANIRA_TICKET_INVALID and a stale ticket (out untouched). A failed status throws an
   *   AniraError.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_handler_ticket_error(handler: number, ticket: number, out: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_handler_ticket_error(handler, ticket, out),
      'anira_handler_ticket_error'
    )
  }

  /**
   * The host's pointer of a ticket's job, as anira_handler_submit took it.
   *
   * @param handler A handler prepared under an Async contract.
   * @param ticket A ticket anira_handler_submit handed out.
   * @returns What the entry writes to out. A failed status throws an AniraError.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_handler_ticket_user_data(handler: number, ticket: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const out_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_handler_ticket_user_data(handler, ticket, out_),
        'anira_handler_ticket_user_data'
      )
      return heap(m).HEAPU32[out_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Whether anira reads a job's input no more, before the job ends: a staged input once
   * anira copied it into the chunk's storage, one bound in place once the job's inference
   * returned, an empty one at once, a continued job's Streamed input at once (copied into
   * its stream's ring at submit), every input of an ended job. A host that reuses an
   * input's buffer early asks here.
   *
   * @param handler A handler prepared under an Async contract.
   * @param ticket A ticket anira_handler_submit handed out.
   * @param slot The input slot: the tensor's position in the model config's input list.
   * @param out Receives the token that says when the input's memory is free for its
   *   owner: ANIRA_SYNC_NONE for host memory (free now); written on ANIRA_OK alone.
   * @returns ANIRA_OK and the token once anira reads the input no more; ANIRA_PENDING
   *   before; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or out, or a slot out of
   *   range; ANIRA_ERROR_NOT_PREPARED; ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_TICKET_STALE
   *   for ANIRA_TICKET_INVALID and a stale ticket. A failed status throws an AniraError.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_handler_ticket_input_released(
    handler: number,
    ticket: number,
    slot: number,
    out: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_handler_ticket_input_released(handler, ticket, slot, out),
      'anira_handler_ticket_input_released'
    )
  }

  /**
   * Whether a job's output is written: once the job's inference wrote it into its
   * destination (a staged output once anira copied it back). An output of a job that
   * ended CANCELLED or FAILED is never ready; its destination holds whatever anira wrote
   * before the job ended.
   *
   * @param handler A handler prepared under an Async contract.
   * @param ticket A ticket anira_handler_submit handed out.
   * @param slot The output slot: the tensor's position in the model config's output list.
   * @param out Receives the token that says when the output's bytes are visible to their
   *   consumer: ANIRA_SYNC_NONE for host memory (visible now); written on ANIRA_OK alone.
   * @returns ANIRA_OK and the token once the output is written; ANIRA_PENDING before, and
   *   for an output of a job that ended without writing it; ANIRA_ERROR_INVALID_ARGUMENT
   *   for a NULL handler or out, or a slot out of range; ANIRA_ERROR_NOT_PREPARED;
   *   ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_TICKET_STALE for ANIRA_TICKET_INVALID and a
   *   stale ticket. A failed status throws an AniraError.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_handler_ticket_output_ready(
    handler: number,
    ticket: number,
    slot: number,
    out: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_handler_ticket_output_ready(handler, ticket, slot, out),
      'anira_handler_ticket_output_ready'
    )
  }

  /**
   * How much a job's output holds, once it is written: what a data-dependent output's
   * destination got (the capacity is the destination's extent on that axis; a model that
   * makes more fails the job with ANIRA_ERROR_CAPACITY, nothing truncated), what the
   * windows of a continued job wrote of a Streamed destination (its capacity likewise,
   * from its front; possibly 0), the Time extent of every other output.
   *
   * @param handler A handler prepared under an Async contract.
   * @param ticket A ticket anira_handler_submit handed out.
   * @param slot The output slot: the tensor's position in the model config's output list.
   * @returns What the entry writes to extent. A failed status throws an AniraError.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_handler_ticket_output_extent(
    handler: number,
    ticket: number,
    slot: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const extent_ = stackSlot(m)
      checkStatus(
        m,
        m._anira_handler_ticket_output_extent(handler, ticket, slot, extent_),
        'anira_handler_ticket_output_extent'
      )
      return heap(m).HEAPU32[extent_ >>> 2]
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Stops a job at its next chunk boundary: a job that has not started ends
   * ANIRA_TICKET_CANCELLED (its error ANIRA_OK, "cancelled") when an inference thread
   * reaches it, without an inference; a running inference finishes, and a job whose every
   * inference completed ends ANIRA_TICKET_DONE all the same (ANIRA_TICKET_LATE past its
   * deadline), its outputs written; an ended ticket is untouched. Never waits, and never
   * closes the ticket: the host closes it once it has ended.
   *
   * @param handler A handler prepared under an Async contract.
   * @param ticket A ticket anira_handler_submit handed out.
   * @returns ANIRA_OK (also for an ended ticket); ANIRA_ERROR_INVALID_ARGUMENT for a NULL
   *   handler; ANIRA_ERROR_NOT_PREPARED; ANIRA_ERROR_WRONG_CONTRACT;
   *   ANIRA_ERROR_TICKET_STALE for ANIRA_TICKET_INVALID and a stale ticket. A failed status
   *   throws an AniraError.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_handler_ticket_cancel(handler: number, ticket: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_handler_ticket_cancel(handler, ticket),
      'anira_handler_ticket_cancel'
    )
  }

  /**
   * The host is done with a ticket: from the call on the value names no job for the
   * caller, and the next close of it answers ANIRA_ERROR_TICKET_STALE. Closing never
   * cancels. An ended ticket's slot is free for the next submit at once. A pending ticket
   * whose job still borrows host memory (a non-empty tensor) is not closed: cancel it,
   * then close it once it has ended (a wrapper of a language with references,
   * anira.hpp's, detaches on top of that); a pending job without any tensor of the host's
   * is detached, and its slot frees when the job ends.
   *
   * @param handler A handler prepared under an Async contract.
   * @param ticket A ticket anira_handler_submit handed out.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler;
   *   ANIRA_ERROR_NOT_PREPARED; ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_INVALID_STATE for a
   *   pending ticket whose job borrows host memory (nothing changed);
   *   ANIRA_ERROR_TICKET_STALE for ANIRA_TICKET_INVALID, a stale ticket and one closed
   *   before. A failed status throws an AniraError.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_handler_ticket_close(handler: number, ticket: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_handler_ticket_close(handler, ticket),
      'anira_handler_ticket_close'
    )
  }

  /**
   * The open tickets whose jobs have ended, earliest end first, with the count protocol
   * of anira_handler_get_latencies. A ticket is listed from its job's end until the host
   * closes it (anira_handler_ticket_close): there is no flag of having been reported, so
   * any thread may call this, and two threads calling it at once see the same tickets; a
   * reap loop progresses by closing what it read. A ticket closed while its job was
   * pending is not listed (its slot frees at the job's end). The tickets are read one at
   * a time while jobs end and close: one that ends or is closed during the call may or
   * may not be listed, and a listed one may be closed by another thread before the caller
   * reads it (its accessors then answer ANIRA_ERROR_TICKET_STALE). No allocation, no
   * lock: the call reads every slot of the table once per ticket it lists.
   *
   * @param handler A handler prepared under an Async contract.
   * @param out Receives the tickets, earliest end first; or NULL to ask for the count.
   * @param count In: the capacity of out; out: the number of open tickets that have
   *   ended.
   * @returns ANIRA_OK; ANIRA_INCOMPLETE when out is too short (count holds the number of
   *   ended open tickets, the earliest capacity ones are written);
   *   ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or count; ANIRA_ERROR_NOT_PREPARED;
   *   ANIRA_ERROR_WRONG_CONTRACT. A failed status throws an AniraError.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_handler_ended(handler: number, out: number, count: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_handler_ended(handler, out, count),
      'anira_handler_ended'
    )
  }

  /**
   * Waits until an open ticket of the handler has ended: level-triggered, it returns at
   * once while such a ticket is open (listed by anira_handler_ended), so no end is lost
   * to a waiter that looked late, and a loop of wait_ended, ended and
   * anira_handler_ticket_close progresses by closing. An ANIRA_OK may find the list empty
   * (another thread closed the ticket first, or a close is in flight): the loop waits
   * again. Natively the wait is the one of ANIRA_WAIT_BLOCKING: a short spin, then a
   * sleep on a semaphore of the waiting thread's own, which every end of the handler's
   * jobs posts while the thread sleeps (up to 64 threads sleep on one handler at once;
   * one beyond them polls); on WebAssembly it polls, and a page's main thread must not
   * wait. Any number of threads may wait at once; one end wakes them all. A reaper that
   * must stop while no job is pending waits with a finite timeout and looks at its own
   * stop between two waits: only an end or the timeout ends a wait. Refused from inside a
   * chunk of the handler (an on_end wake, an engine's call, a processor's hook); never
   * from another callback of anira, from a thread that pumps the inference
   * (anira_inference_thread_execute), or beside a prepare or destroy of the handler.
   *
   * @param handler A handler prepared under an Async contract.
   * @param timeout_ms How long to wait for an end, counted from the start of the call: 0
   *   or more milliseconds (0 looks once; a value at or above 1e12 is without limit), or
   *   ANIRA_WAIT_FOREVER, without limit. Any other negative value and NaN are
   *   ANIRA_ERROR_INVALID_ARGUMENT.
   * @returns ANIRA_OK while an ended ticket is open (at once, or when a job ends within
   *   the timeout); ANIRA_TIMEOUT at the timeout; ANIRA_ERROR_INVALID_ARGUMENT for a NULL
   *   handler or a timeout the parameter refuses; ANIRA_ERROR_NOT_PREPARED;
   *   ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_INVALID_STATE from inside a chunk of the
   *   handler. A failed status throws an AniraError.
   * Thread: [thread-safe]
   */
  anira_handler_wait_ended(handler: number, timeout_ms: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_handler_wait_ended(handler, timeout_ms),
      'anira_handler_wait_ended'
    )
  }

  /**
   * The handler's job counts since its prepare (anira_job_counts): each field one relaxed
   * load, so fields read while jobs end may disagree with each other by those jobs.
   *
   * @param handler A handler prepared under an Async contract.
   * @param out The record to fill, its struct_size set (ANIRA_JOB_COUNTS_INIT); filled
   *   within that size.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or out, or a
   *   struct_size below the record's head (struct_size and submitted);
   *   ANIRA_ERROR_NOT_PREPARED; ANIRA_ERROR_WRONG_CONTRACT. A failed status throws an
   *   AniraError.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_handler_job_counts(handler: number, out: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_handler_job_counts(handler, out),
      'anira_handler_job_counts'
    )
  }

  /**
   * A tensor of anira's for one input slot, one that every plan of the handler binds in
   * place where it binds the slot in place: a job that carries it stages nothing of it
   * (unless the processor fills before_inference, which stages every input). The handler
   * keeps it until anira_handler_free_tensor, the next prepare or the handler's destroy,
   * which free what is left (anira never calls a tensor's release: the descriptor's is
   * empty). Only this handler's jobs carry it: its prepare and its destroy free it
   * without waiting for another handler's jobs, which anira_handler_submit does not check
   * (the web package's submit refuses another handler's tensor).
   *
   * @param handler A handler prepared under an Async contract.
   * @param slot The input slot: a Buffer, a Static or a Streamed tensor.
   * @param domain Where the memory lives: ANIRA_DOMAIN_HOST in this pre-release.
   * @param ndim The rank of shape; 0 with a NULL shape.
   * @param shape The extents, or NULL for the spec's own; a slot whose Time axis the job
   *   sets needs one (its Time extent at most the slot's effective maximum, unbounded
   *   taking any; a Streamed slot's any length, its job cut into windows).
   * @param out Receives the tensor: host memory of anira's, zeroed, packed, on the
   *   boundary the handler's chunks start on (the largest buffer alignment of its plans at
   *   the prepare; a plan anira_handler_add_variant adds needs none coarser), the spec's
   *   dtype, the shape; its release, manager_ctx and acquire empty.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or out, a slot out
   *   of range, a NULL shape with ndim above 0; ANIRA_ERROR_NOT_PREPARED;
   *   ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_NOT_SUPPORTED for a domain other than
   *   ANIRA_DOMAIN_HOST; ANIRA_ERROR_CONFIG for a State slot, a rank or an extent the slot
   *   does not take (the message names it), a NULL shape for a slot whose Time axis the job
   *   sets; ANIRA_ERROR_OUT_OF_MEMORY. A failed status throws an AniraError with the
   *   entry's message.
   * Thread: [main-thread & prepared]
   */
  anira_handler_allocate_input(
    handler: number,
    slot: number,
    domain: number,
    ndim: number,
    shape: number,
    out: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_handler_allocate_input(handler, slot, domain, ndim, shape, out, err),
        'anira_handler_allocate_input',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * anira_handler_allocate_input for an output slot: a destination every plan of the
   * handler writes in place where it binds the slot in place.
   *
   * @param handler A handler prepared under an Async contract.
   * @param slot The output slot: a Buffer, a Static or a Streamed tensor.
   * @param domain As in anira_handler_allocate_input.
   * @param ndim As in anira_handler_allocate_input.
   * @param shape As in anira_handler_allocate_input; a data-dependent output
   *   (ANIRA_DATA_DEPENDENT) needs one, its extent on that axis the capacity.
   * @param out As in anira_handler_allocate_input.
   * @returns As anira_handler_allocate_input, and ANIRA_ERROR_CONFIG for a NULL shape of
   *   a data-dependent output. A failed status throws an AniraError with the entry's
   *   message.
   * Thread: [main-thread & prepared]
   */
  anira_handler_allocate_output(
    handler: number,
    slot: number,
    domain: number,
    ndim: number,
    shape: number,
    out: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_handler_allocate_output(handler, slot, domain, ndim, shape, out, err),
        'anira_handler_allocate_output',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Gives back a tensor anira_handler_allocate_input or _output made. The host frees it
   * only once every job that carries it has ended: anira does not check.
   *
   * @param handler The handler whose anira_handler_allocate_input or _output made the
   *   tensor.
   * @param tensor The tensor; zeroed (an empty descriptor) on ANIRA_OK.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or tensor, or a
   *   tensor the handler did not allocate (or freed before); ANIRA_ERROR_NOT_PREPARED;
   *   ANIRA_ERROR_WRONG_CONTRACT. A failed status throws an AniraError.
   * Thread: [main-thread & prepared]
   */
  anira_handler_free_tensor(handler: number, tensor: number): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_handler_free_tensor(handler, tensor),
      'anira_handler_free_tensor'
    )
  }

  /**
   * Fills a tensor over a Metal buffer: domain ANIRA_DOMAIN_METAL_BUFFER, handle.mtl. The
   * token is copied as anira_tensor_init_wgpu_buffer copies its fence. Zero-then-fill and
   * the refusals of anira_tensor_init_host.
   *
   * @param tensor The caller's record; NULL is a no-op.
   * @param buffer id<MTLBuffer>, not retained.
   * @param shared_event Copied into acquire (kind ANIRA_SYNC_MTL_SHARED_EVENT: the
   *   id<MTLSharedEvent> and its value), or NULL: already visible.
   * @param dtype The element type.
   * @param ndim The rank, at most ANIRA_MAX_RANK.
   * @param shape ndim extents, each 0 or more; may be NULL when ndim is 0.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_init_metal(
    tensor: number,
    buffer: number,
    shared_event: number,
    dtype: number,
    ndim: number,
    shape: number
  ): void {
    const m = this.module
    m._anira_tensor_init_metal(tensor, buffer, shared_event, dtype, ndim, shape)
  }

  /**
   * Fills a tensor over an IOSurface whose plane 0 is the byte-image encoding of packed
   * floats: domain ANIRA_DOMAIN_IOSURFACE, handle.iosurface. Allowlisted 64-bit
   * ANIRA_NONBLOCKING declaration: size mirrors the arm. Zero-then-fill and the refusals
   * of anira_tensor_init_host.
   *
   * @param tensor The caller's record; NULL is a no-op.
   * @param surface IOSurfaceRef, not retained; plane 0 holds the byte image.
   * @param size Size of plane 0 in bytes.
   * @param shared_event Copied into acquire (kind ANIRA_SYNC_MTL_SHARED_EVENT), or NULL:
   *   already visible.
   * @param dtype The element type.
   * @param ndim The rank, at most ANIRA_MAX_RANK.
   * @param shape ndim extents, each 0 or more; may be NULL when ndim is 0.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_init_iosurface(
    tensor: number,
    surface: number,
    size: bigint,
    shared_event: number,
    dtype: number,
    ndim: number,
    shape: number
  ): void {
    const m = this.module
    m._anira_tensor_init_iosurface(
      tensor,
      surface,
      size,
      shared_event,
      dtype,
      ndim,
      shape
    )
  }

  /**
   * Fills a tensor over an AHardwareBuffer: domain ANIRA_DOMAIN_AHARDWAREBUFFER,
   * handle.ahb. fence_fd follows the sync_fd rule of anira_tensor_init_dmabuf
   * (ANIRA_SYNC_SYNC_FILE_FD, owned; the caller's again when the call is refused).
   * Zero-then-fill and the refusals of anira_tensor_init_host.
   *
   * @param tensor The caller's record; NULL is a no-op.
   * @param buffer AHardwareBuffer* of format BLOB, not acquired.
   * @param fence_fd A sync_file fd the data is valid after, owned by the tensor's acquire
   *   token from here on; negative: already visible.
   * @param dtype The element type.
   * @param ndim The rank, at most ANIRA_MAX_RANK.
   * @param shape ndim extents, each 0 or more; may be NULL when ndim is 0.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_init_ahardwarebuffer(
    tensor: number,
    buffer: number,
    fence_fd: number,
    dtype: number,
    ndim: number,
    shape: number
  ): void {
    const m = this.module
    m._anira_tensor_init_ahardwarebuffer(tensor, buffer, fence_fd, dtype, ndim, shape)
  }

  /**
   * Fills a tensor over a Direct3D 12 resource: domain ANIRA_DOMAIN_D3D12, handle.d3d12.
   * The token is copied as anira_tensor_init_wgpu_buffer copies its fence. Zero-then-fill
   * and the refusals of anira_tensor_init_host.
   *
   * @param tensor The caller's record; NULL is a no-op.
   * @param resource ID3D12Resource*, no reference taken.
   * @param shared_handle The NT shared handle of the resource, or NULL; not owned.
   * @param fence Copied into acquire (kind ANIRA_SYNC_D3D12_FENCE: the ID3D12Fence* and
   *   its value), or NULL: already visible.
   * @param dtype The element type.
   * @param ndim The rank, at most ANIRA_MAX_RANK.
   * @param shape ndim extents, each 0 or more; may be NULL when ndim is 0.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_tensor_init_d3d12(
    tensor: number,
    resource: number,
    shared_handle: number,
    fence: number,
    dtype: number,
    ndim: number,
    shape: number
  ): void {
    const m = this.module
    m._anira_tensor_init_d3d12(tensor, resource, shared_handle, fence, dtype, ndim, shape)
  }

  /**
   * Fills a processor descriptor whose slots are the trampolines into the scope
   * registry's processor: one per bit of hook_mask, every other slot NULL, the release
   * slot always (it frees the record behind user_data, after the hook's release when
   * ANIRA_EM_PROCESSOR_HOOK_RELEASE is set), and realtime_phases as given. The promise is
   * stated, never derived from the hook bits: under a Hard contract a processor with a
   * pre_process, post_process or reset hook runs it on the driver thread (the audio
   * worklet), and anira_handler_prepare refuses it with ANIRA_ERROR_CONFIG, naming the
   * phase, unless realtime_phases carries that phase's bit. The descriptor is for
   * anira_pipeline_add_processor; one that is never added keeps its record, so
   * anira_em_pipeline_add_js_processor is the call JavaScript makes.
   *
   * @param desc The caller's descriptor, overwritten from ANIRA_PROCESSOR_DESC_INIT.
   * @param js_key The key the hook receives, the processor's entry in the instance's
   *   registry.
   * @param hook_mask An OR of the ANIRA_EM_PROCESSOR_HOOK_* bits: the slots that cross
   *   into the scope registry's processor.
   * @param realtime_phases The descriptor's realtime_phases, the processor's real-time
   *   promise per phase, which JavaScript cannot write into the descriptor itself: an OR of
   *   ANIRA_PHASE_BIT(phase) over the hooks that allocate nothing, lock nothing and block
   *   on nothing (of pre_process, post_process, before_inference, after_inference and
   *   reset), or 0 for no promise. Stored as given: the bit of any other phase is refused
   *   by anira_pipeline_add_processor.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL desc or a bit hook_mask
   *   does not define; ANIRA_ERROR_OUT_OF_MEMORY when the record cannot be allocated. A
   *   failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_em_processor_desc_init(
    desc: number,
    js_key: number,
    hook_mask: number,
    realtime_phases: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_em_processor_desc_init(desc, js_key, hook_mask, realtime_phases),
      'anira_em_processor_desc_init'
    )
  }

  /**
   * anira_em_processor_desc_init followed by anira_pipeline_add_processor: the pipeline's
   * one processor is a JavaScript processor. A refused addition frees the record; the
   * hook's release is not called then, as anira_pipeline_add_processor never calls
   * release on a refusal.
   *
   * @param pipeline The pipeline.
   * @param js_key As in anira_em_processor_desc_init.
   * @param hook_mask As in anira_em_processor_desc_init.
   * @param realtime_phases As in anira_em_processor_desc_init: the processor's real-time
   *   promise per phase.
   * @returns As anira_em_processor_desc_init, then as anira_pipeline_add_processor
   *   (ANIRA_ERROR_INVALID_ARGUMENT for a realtime_phases bit of no per-chunk phase,
   *   ANIRA_ERROR_INVALID_STATE when the pipeline already has a processor). A failed status
   *   throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_em_pipeline_add_js_processor(
    pipeline: number,
    js_key: number,
    hook_mask: number,
    realtime_phases: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_em_pipeline_add_js_processor(
          pipeline,
          js_key,
          hook_mask,
          realtime_phases,
          err
        ),
        'anira_em_pipeline_add_js_processor',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Fills an engine descriptor whose process (always), reset and query (per bit) are
   * trampolines into the scope registry's engine, and whose release frees the record
   * behind user_data without crossing into JavaScript. The init slot stays NULL: a
   * JavaScript engine is ready when its Worker's registry booted (its init resolved),
   * before the Worker enters its loop. load, unload, prepare and unprepare are C
   * trampolines that never cross into JavaScript, since the engine lives in the scopes of
   * the threads that run its calls and not on the control thread: load builds anira's
   * record of the loaded model (the entry's row, its path copied, its bytes borrowed, a
   * serial) and enters the model in the list of the loaded ones, prepare hands the record
   * to every process and reset call as their prepared pointer, unprepare does nothing,
   * and unload takes the model out of the list, frees the record and wakes the inference
   * threads. The engine's own object of a loaded model (what its load returns in the
   * package, the twin of anira::Engine::Loaded) is built in each scope at the scope's
   * first call for the model and released there behind the unload, by the registry's
   * engine in ANIRA_PHASE_UNLOAD: at once on a thread parked in its loop, behind the
   * inference it is running on a thread inside one (of another model: the unload comes
   * behind the model's last inference), at its next call on a thread that drives
   * anira_inference_thread_execute itself. The unload does not wait for them: the control
   * entry that unloads returns before the scopes released. edge answers the statement of
   * the slot's direction where one was given and leaves the provider rule of that
   * direction where none was, and stays NULL when neither was given. flags is
   * engine_flags; providers stay empty (the CPU path alone), for a C caller to fill
   * before anira_custom_engine_create. A descriptor that is never created keeps its
   * record.
   *
   * @param desc The caller's descriptor, overwritten from ANIRA_ENGINE_DESC_INIT.
   * @param js_key The key the hook receives, the engine's entry in the instance's
   *   registry.
   * @param hook_mask An OR of the ANIRA_EM_ENGINE_HOOK_* bits; process crosses without
   *   one.
   * @param engine_flags The descriptor's flags, the engine's promises, which JavaScript
   *   cannot write into the descriptor itself: an OR of ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL,
   *   ANIRA_ENGINE_FLAG_REALTIME_SAFE, ANIRA_ENGINE_FLAG_DYNAMIC_TIME and
   *   ANIRA_ENGINE_FLAG_STATE_ALIAS, or 0 for none. Stored as given: a bit the header does
   *   not define is refused by anira_custom_engine_create.
   * @param input_edge The engine's edge statement for every input slot, read within its
   *   struct_size and copied (the reason too): a JavaScript engine runs in the inference
   *   Workers, so the main thread states it here, where the plan report is built; the
   *   descriptor's edge answers it without crossing into JavaScript. Per direction, not per
   *   slot: the engine is added before the model is known. NULL: no statement for the
   *   inputs, the provider rule of an input (zero-copy on the CPU path).
   * @param output_edge As input_edge, for every output slot; NULL: the provider rule of
   *   an output.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL desc, a bit hook_mask does
   *   not define, or an input_edge or output_edge whose struct_size is below its edge_class
   *   or whose edge_class anira_edge_class does not name; ANIRA_ERROR_OUT_OF_MEMORY when
   *   the record cannot be allocated. A failed status throws an AniraError.
   * Thread: [main-thread]
   */
  anira_em_engine_desc_init(
    desc: number,
    js_key: number,
    hook_mask: number,
    engine_flags: number,
    input_edge: number,
    output_edge: number
  ): number {
    const m = this.module
    return checkStatus(
      m,
      m._anira_em_engine_desc_init(
        desc,
        js_key,
        hook_mask,
        engine_flags,
        input_edge,
        output_edge
      ),
      'anira_em_engine_desc_init'
    )
  }

  /**
   * anira_em_engine_desc_init with engine_flags, input_edge and output_edge,
   * anira_custom_engine_create under engine_id, anira_pipeline_add_engine and
   * anira_custom_engine_destroy of the handle: the pipeline holds the JavaScript engine,
   * and model entries name it as ANIRA_ENGINE_CUSTOM with engine_id. The descriptor has
   * no providers list, so the engine serves ANIRA_PROVIDER_CPU alone and a query bit has
   * nothing to answer; an engine with providers is built with anira_em_engine_desc_init.
   * A refused create frees the record; a refused addition destroys the handle, which
   * releases the engine and frees it.
   *
   * @param pipeline The pipeline.
   * @param engine_id The engine's reverse-URI id, as anira_custom_engine_create takes it;
   *   copied.
   * @param js_key As in anira_em_engine_desc_init.
   * @param hook_mask As in anira_em_engine_desc_init.
   * @param engine_flags The descriptor's flags: an OR of
   *   ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL, ANIRA_ENGINE_FLAG_REALTIME_SAFE,
   *   ANIRA_ENGINE_FLAG_DYNAMIC_TIME and ANIRA_ENGINE_FLAG_STATE_ALIAS, which JavaScript
   *   cannot write into the descriptor itself.
   * @param input_edge The engine's edge statement for every input slot, read within its
   *   struct_size and copied (the reason too): a JavaScript engine runs in the inference
   *   Workers, so the main thread states it here, where the plan report is built; the
   *   descriptor's edge answers it without crossing into JavaScript. Per direction, not per
   *   slot: the engine is added before the model is known. NULL: no statement for the
   *   inputs, the provider rule of an input (zero-copy on the CPU path).
   * @param output_edge As input_edge, for every output slot; NULL: the provider rule of
   *   an output.
   * @returns As anira_em_engine_desc_init, then as anira_custom_engine_create
   *   (ANIRA_ERROR_INVALID_ARGUMENT for an id without a '.', with the prefix "anira." or a
   *   flags bit the header does not define), then as anira_pipeline_add_engine
   *   (ANIRA_ERROR_INVALID_STATE when the pipeline already has an engine under the id). A
   *   failed status throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_em_pipeline_add_js_engine(
    pipeline: number,
    engine_id: string,
    js_key: number,
    hook_mask: number,
    engine_flags: number,
    input_edge: number,
    output_edge: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const engine_id_ = engine_id === null ? 0 : m.stringToUTF8OnStack(engine_id)
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_em_pipeline_add_js_engine(
          pipeline,
          engine_id_,
          js_key,
          hook_mask,
          engine_flags,
          input_edge,
          output_edge,
          err
        ),
        'anira_em_pipeline_add_js_engine',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Registers the scope registries' log as a log sink of this module, beside the C sinks
   * of the contexts (anira_context_config_set_log_sink works on WebAssembly too): every
   * record at any level the core logs reaches the registry of the scope that logs or
   * drains (anira_drain_log), as an anira_log_record pointer it reads through layout.ts
   * while it runs. One registration for the whole module: the threads share one memory
   * and so one sink list. While registered the hook takes the place of the platform sink,
   * which on WebAssembly is the console by level (console.debug, .info, .warn, .error;
   * tanh-lib's own stderr sink stays off), so a record reaches the console once: the same
   * hold on the platform sink a context's ANIRA_LOG_FLAG_DISABLE_PLATFORM_SINK takes,
   * released with the hook.
   *
   * @param enable ANIRA_TRUE registers the hook as a log sink, ANIRA_FALSE removes it; a
   *   repeated call changes nothing.
   * Thread: [main-thread]
   */
  anira_em_set_log_hook(enable: boolean): void {
    const m = this.module
    m._anira_em_set_log_hook(enable ? 1 : 0)
  }

  /**
   * The one web-only field of a context config: the ES module every inference Worker
   * imports before it enters its loop. The context's inference threads are Wasm Workers
   * (as natively they are OS threads), and anira_inference_thread_start starts one for a
   * user-driven thread; each imports this module first, which defines the JavaScript
   * engines and processors of its scope on the registry
   * globalThis[Symbol.for('anira.registry')] (the package's defineEngine and
   * defineProcessor), and awaits the registry's boot (the engines' async init) before the
   * loop. A module that fails to load, or a boot that fails (an engine's init), is
   * recorded (anira_em_inference_thread_boot_failure, which Context.ready() rejects with
   * and a prepare of a session on the inference threads is refused with), not logged, and
   * the Worker runs its loop without it. Like the idle waits, the first context's module
   * is the one in effect for the process's thread groups; a later context naming another
   * is warned about. Not part of the context config's JSON.
   *
   * @param config The config.
   * @param url The absolute URL of an ES module, copied; NULL or empty for none.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config. A failed status
   *   throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_em_context_config_set_worker_module(config: number, url: string | null): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const url_ = url === null ? 0 : m.stringToUTF8OnStack(url)
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_em_context_config_set_worker_module(config, url_, err),
        'anira_em_context_config_set_worker_module',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * The inference threads inside their loops now, whatever work they take: the thread
   * groups' (both groups, a normal group of its own included) and the user-driven ones
   * alike (anira_em_realtime_work_threads_in_loop counts those of them that take REALTIME
   * work). A Wasm Worker anira starts enters its loop asynchronously, once the browser
   * has started it (the main thread must yield to its event loop first) and its worker
   * module is imported and booted: a host that waits for the inferences of a prepared
   * handler on the main thread (an offline render, anira_handler_process_wait) first
   * waits, yielding, until anira_em_group_threads_in_loop reaches
   * anira_num_realtime_threads plus anira_num_normal_threads (this count, which the
   * user-driven threads join, can reach it first); natively the thread groups are inside
   * their loops by the time anira_handler_prepare returns. A Worker whose boot failed
   * enters its loop too and is counted: read anira_em_inference_thread_boot_failure
   * beside the count.
   *
   * @returns The count.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_em_inference_threads_in_loop(): number {
    const m = this.module
    return m._anira_em_inference_threads_in_loop() >>> 0
  }

  /**
   * The threads of the two thread groups inside their loops now, the realtime and the
   * normal threads anira started, the user-driven ones left out: a host that waits for
   * the groups' Workers to boot (a prepare whose pass runs on them, an offline render
   * that waits for its inferences) waits, yielding, until this reaches
   * anira_num_realtime_threads plus anira_num_normal_threads, as Context.ready() of the
   * web package does (anira_em_inference_threads_in_loop counts the user-driven threads
   * beside them, so it can reach that sum first). Takes the core's lifecycle lock.
   *
   * @returns The count.
   * Thread: [main-thread]
   */
  anira_em_group_threads_in_loop(): number {
    const m = this.module
    return m._anira_em_group_threads_in_loop() >>> 0
  }

  /**
   * The inference threads inside their loops now that take REALTIME work: a thread
   * group's that runs it (the realtime threads, or the normal threads under a realtime
   * ANIRA_THREADS_SHARED) and a user-driven thread whose classes take REALTIME work
   * (ANIRA_THREAD_REALTIME, or ANIRA_THREAD_NORMAL under a realtime
   * ANIRA_THREADS_SHARED). A Hard handler's warm-up pass and the _wait twins run on one
   * of these: a host that prepares a Hard handler whose contract warms up waits,
   * yielding, until this is at least 1 as well (Context.ready() of the web package does);
   * under realtime threads of 0 that is one of the host's own threads. Never more than
   * anira_em_inference_threads_in_loop.
   *
   * @returns The count.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_em_realtime_work_threads_in_loop(): number {
    const m = this.module
    return m._anira_em_realtime_work_threads_in_loop() >>> 0
  }

  /**
   * Why an inference thread's boot failed: the first Wasm Worker anira started (a thread
   * group's or a user-driven one) whose worker module failed to import, or whose scope
   * registry's boot rejected (a JavaScript engine's init threw), since the module started
   * or the thread groups last stopped. The Worker still enters its loop, without what the
   * module defines; it records the failure before it does, so a host that sees
   * anira_em_group_threads_in_loop reach anira_num_realtime_threads plus
   * anira_num_normal_threads sees the failure of every Worker counted there. Kept until
   * the thread groups stop (the last context destroyed, its sessions gone), when it is
   * forgotten and the next groups' Workers boot afresh; a Worker whose boot a stop
   * cancelled records nothing. While one is recorded, anira_handler_prepare refuses a
   * handler whose session runs on the inference threads (worker execution, the only one
   * of a JavaScript engine) with ANIRA_ERROR_INVALID_STATE and this text, before its
   * warm-up and before any inference; Context.ready() of the web package rejects with it.
   *
   * @returns NULL while no boot failed; else the message, UTF-8 in static storage, at
   *   most 1023 bytes (a longer one cut at a character): "the inference Worker module <url>
   *   failed to load: <error>" or "the inference Worker module <url> failed its boot: the
   *   JavaScript engine '<id>' failed its init: <error>" (<url> "(none)" for a context
   *   without a worker module). Valid until the thread groups stop: copy it.
   * Thread: [thread-safe] ANIRA_NONBLOCKING
   */
  anira_em_inference_thread_boot_failure(): string | null {
    const m = this.module
    return readCString(m, m._anira_em_inference_thread_boot_failure())
  }

  /**
   * The handler's end word: a 32-bit counter in the module's shared memory that the
   * thread which ends one of the handler's jobs (an inference Worker, a thread that pumps
   * the inference with anira_inference_thread_execute, or the thread of a prepare or a
   * destroy of the handler, which ends the queued jobs, or of an
   * anira_handler_remove_variant that removes a job's variant, which ends such a job that
   * has no window running (a running window's thread ends the job otherwise);
   * anira_handler_ticket_cancel never ends one itself) increments, wrapping, behind the
   * job's end, and then notifies every waiter on (memory.atomic.notify: wait-free, no
   * message, legal on a Worker and in the worklet). A page waits on it with
   * Atomics.waitAsync on the main thread, which may not block, and then reads
   * anira_handler_ended: the word says that an end happened, never which, and an end that
   * comes between a read of the word and the wait changes it, so a waiter that compares
   * against the value it read before its look at anira_handler_ended loses none. The word
   * belongs to the handler for its life, across its prepares; it starts at 0. Every end
   * of a job moves it once, the ends of the queued jobs a prepare or a destroy cancels
   * included (which get no on_end wake, anira_handler_prepare). The web package's end
   * pump waits on it (InferenceHandler.submit, Ticket.done); natively
   * anira_handler_wait_ended is the wait, and this entry does not exist.
   *
   * @param handler The handler.
   * @returns The word's address, 4-byte aligned, valid until the handler's destroy; NULL
   *   for a NULL handler.
   * Thread: [thread-safe] [callback-safe] ANIRA_NONBLOCKING
   */
  anira_em_handler_end_word(handler: number): number {
    const m = this.module
    return m._anira_em_handler_end_word(handler) >>> 0
  }

  /**
   * Creates a Wasm Audio Worklet node that streams through the handler, asynchronously:
   * the first node of a context starts the context's worklet thread (once; its stack
   * stays the context's), a node of n AudioParams registers the processor anira-node-n
   * once per context, and the node is created after both, from the main thread's event
   * loop; out_status turns from ANIRA_INCOMPLETE to the result. Per render quantum, on
   * the audio thread, the C render callback hands the node's buffers to the handler as
   * planar host tensors (no copy: the output tensor is the node's output), stores an
   * AudioParam's value in its Static input when it changed (a tensor slot's value is
   * stored by anira_em_audio_node_set_static_input itself, on the main thread), and calls
   * anira_handler_process_multi (or anira_handler_process_multi_wait) once for every
   * Streamed slot it serves, an empty tensor at every other position, so a model with
   * several streams keeps every guarantee of the multi form (ANIRA_MISS_BYPASS passes the
   * anchored input through to every output, the driver ratio's wait for the block
   * measured on the anchored input, one anira_miss_fn call per block); the miss rule:
   * ANIRA_MISSED keeps the miss policy's fill, a failure is silence, a success silences
   * what an output was not delivered. Every Streamed slot of the model is served by
   * exactly one input or output of the node, unless
   * ANIRA_EM_AUDIO_NODE_FLAG_PARTIAL_STREAMS leaves some out (their positions stay
   * empty). Driving one handler from several nodes, one slot each, is not the supported
   * form: the streams stay aligned, but a non-anchored call loses BYPASS (zeros on a
   * miss), the driver ratio's wait and the miss callback's view of the block. A quantum
   * other than the declared one is silence. A JavaScript processor of the handler runs
   * its worklet phases on the worklet scope's registry, which the caller fills before
   * (audioWorklet.addModule of a module that calls defineProcessor) and anira boots over
   * the worklet's instance at every create. The render callback allocates nothing and
   * locks nothing; nodes are at most 256 at once.
   *
   * @param handler A handler prepared under a Hard contract whose block range holds the
   *   context's render quantum; it must outlive the node (anira_em_audio_node_destroy
   *   first).
   * @param audio_context The audio context: what emscriptenRegisterAudioObject returned
   *   for an AudioContext or an OfflineAudioContext.
   * @param input_slots num_input_slots Streamed input slots, input k of the node feeding
   *   the k-th; each input has the slot's channels (the node's channelCount is the largest
   *   of them, explicit, discrete; a slot reads its first channels). NULL: every Streamed
   *   input slot of the model, in slot order.
   * @param num_input_slots Their count, at most 32; ignored for NULL. 0 with a non-NULL
   *   list: a node without an input.
   * @param output_slots num_output_slots Streamed output slots, output k of the node
   *   playing the k-th with the slot's channels. NULL: every Streamed output slot of the
   *   model, in slot order.
   * @param num_output_slots Their count, at most 32; ignored for NULL.
   * @param param_slots num_param_slots input slots of float32 Static scalars (rank 1, one
   *   element), each driven by the AudioParam of its index ('0', '1', ...; k-rate, default
   *   0); NULL for none.
   * @param num_param_slots Their count, at most 32.
   * @param tensor_slots num_tensor_slots Static input slots the main thread writes whole
   *   with anira_em_audio_node_set_static_input (any dtype, concrete extents); NULL for
   *   none.
   * @param num_tensor_slots Their count.
   * @param flags ANIRA_EM_AUDIO_NODE_FLAG_*; 0 for none.
   * @param wait_ms 0: every quantum calls anira_handler_process_multi (a live context);
   *   above 0: anira_handler_process_multi_wait with this bound, which waits for each
   *   quantum's own block (an offline render that never misses a block the bound allows;
   *   only ANIRA_WAIT_FOREVER waits for every inference in flight, and a bounded one over a
   *   range whose calls collect what they submit).
   * @param out_status Written later: ANIRA_INCOMPLETE now, the creation's status once it
   *   completed (written last, with release ordering); the caller keeps the word alive
   *   until then.
   * @param out_node Written later, before out_status: the node's handle
   *   (emscriptenGetAudioObject gives the AudioWorkletNode).
   * @returns ANIRA_OK when the creation is under way; ANIRA_ERROR_INVALID_ARGUMENT for a
   *   NULL handler or out word, a slot list longer than 32 or without its pointer, a slot
   *   listed twice, a slot that is not a Streamed slot of its side, a Streamed slot no
   *   input or output serves (without ANIRA_EM_AUDIO_NODE_FLAG_PARTIAL_STREAMS), a node
   *   without any input or output, a slot of more than 64 channels;
   *   ANIRA_ERROR_INVALID_STATE for an unprepared handler; ANIRA_ERROR_CONFIG for a
   *   contract that is not Hard or whose block range excludes the quantum, a Streamed slot
   *   whose ring dtype is not float32, a parameter slot that is not a float32 Static
   *   scalar, a tensor slot that is not Static or has a dynamic extent;
   *   ANIRA_ERROR_NOT_SUPPORTED when the context's worklet thread failed to start (later
   *   failures land in out_status: ANIRA_ERROR_NOT_SUPPORTED for a thread or processor that
   *   failed, ANIRA_ERROR_UNKNOWN for a node the browser refused);
   *   ANIRA_ERROR_OUT_OF_MEMORY. A failed status throws an AniraError with the entry's
   *   message.
   * Thread: [main-thread]
   */
  anira_em_audio_node_create(
    handler: number,
    audio_context: number,
    input_slots: number,
    num_input_slots: number,
    output_slots: number,
    num_output_slots: number,
    param_slots: number,
    num_param_slots: number,
    tensor_slots: number,
    num_tensor_slots: number,
    flags: number,
    wait_ms: number,
    out_status: number,
    out_node: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_em_audio_node_create(
          handler,
          audio_context,
          input_slots,
          num_input_slots,
          output_slots,
          num_output_slots,
          param_slots,
          num_param_slots,
          tensor_slots,
          num_tensor_slots,
          flags,
          wait_ms,
          out_status,
          out_node,
          err
        ),
        'anira_em_audio_node_create',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Stores a Static input a node serves in the node's handler, on the calling thread (the
   * main thread): anira_handler_set_static_input over the caller's bytes, in the spec's
   * shape and dtype. The render callback's next chunk takes the value stored last, never
   * a torn one and without a wait.
   *
   * @param node A node of anira_em_audio_node_create.
   * @param slot One of its tensor slots.
   * @param bytes The whole value, the spec's bytes in its layout; copied.
   * @param size Their count: exactly the spec's.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for an unknown node, a slot it does
   *   not serve, NULL bytes, a size other than the spec's, or bytes that do not start on a
   *   multiple of the element size; ANIRA_ERROR_CONCURRENT_CALL, with nothing stored, when
   *   the store meets another one of the same slot (the render callback storing an
   *   AudioParam's value: a slot that is a parameter slot of a node as well has two
   *   sources): store again. A failed status throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_em_audio_node_set_static_input(
    node: number,
    slot: number,
    bytes: number,
    size: number
  ): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_em_audio_node_set_static_input(node, slot, bytes, size, err),
        'anira_em_audio_node_set_static_input',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Re-prepares the node's handler under contract while the node lives and its context
   * runs: the way to change the host blocks of a running node (a new host_block_max after
   * the output device changed). The render callback is held off first: from its next
   * quantum it outputs silence and leaves the handler alone, and this call waits (at most
   * 5000 ms, on the main thread; the callback never waits) until the quantum in flight
   * returned; then anira_handler_prepare's work runs, the node's state that depends on
   * the prepare is rebuilt off the audio thread (the handler's empty tensors; its Static
   * inputs are pushed again at the next quantum), and the callback resumes. The quanta in
   * between are silence. anira_handler_prepare itself refuses while a node streams
   * through the handler. Nothing allocates on the audio thread.
   *
   * @param node A node of anira_em_audio_node_create.
   * @param contract A Hard contract whose block range holds the context's render quantum;
   *   copied by the prepare.
   * @returns ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for an unknown node or a NULL
   *   contract; ANIRA_ERROR_CONFIG for a contract that is not Hard or whose block range
   *   excludes the render quantum (the handler untouched); ANIRA_ERROR_INVALID_STATE when
   *   the render callback did not return within the bound (the handler untouched);
   *   otherwise anira_handler_prepare's statuses, after which a failed prepare leaves the
   *   handler unprepared and the node silent until a prepare succeeds. A failed status
   *   throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_em_audio_node_prepare(node: number, contract: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_em_audio_node_prepare(node, contract, err),
        'anira_em_audio_node_prepare',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Holds the node's render callback off, or releases it: from its next quantum a held
   * node outputs silence and leaves its handler alone (nothing pushed, nothing pulled, no
   * inference started), as anira_em_audio_node_prepare holds it while it re-prepares;
   * released, it streams on from where it was held. For a quiet audio thread while the
   * page measures the context's render geometry. Does not wait for the quantum in flight.
   * A hold and a re-prepare do not release each other's hold.
   *
   * @param node A node of anira_em_audio_node_create.
   * @param held Nonzero holds the node, 0 releases it.
   * @returns ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an unknown node. A failed
   *   status throws an AniraError with the entry's message.
   * Thread: [main-thread]
   */
  anira_em_audio_node_hold(node: number, held: number): number {
    const m = this.module
    const sp = m.stackSave()
    try {
      const err = stackError(m)
      return checkStatus(
        m,
        m._anira_em_audio_node_hold(node, held, err),
        'anira_em_audio_node_hold',
        err
      )
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Stops the node's render callback calling into the handler (a quantum inside it
   * finishes first, at most its wait bound), disconnects the node and releases its
   * handle; the callback outputs silence and lets the browser drop the node. Destroy the
   * nodes before the handler they stream through.
   *
   * @param node A node of anira_em_audio_node_create; an unknown one is a no-op.
   * Thread: [main-thread]
   */
  anira_em_audio_node_destroy(node: number): void {
    const m = this.module
    m._anira_em_audio_node_destroy(node)
  }
}
