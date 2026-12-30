/*
 * test/abi/generated/enum_bases.inc -- gate 4, generated from abi/anira.yml by
 * tools/abi/gen.py. In C++ every enum of the C ABI has the fixed underlying type int32_t,
 * so every int32_t is one of its values. header_cxx17.cpp includes it after the headers and
 * <cstdint> and <type_traits>. Do not edit.
 */
static_assert(std::is_same_v<std::underlying_type_t<anira_status>, int32_t>,
              "anira_status has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_dtype_code>, int32_t>,
              "anira_dtype_code has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_domain>, int32_t>,
              "anira_domain has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_sync_kind>, int32_t>,
              "anira_sync_kind has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_tensor_flags>, int32_t>,
              "anira_tensor_flags has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_struct_id>, int32_t>,
              "anira_struct_id has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_container>, int32_t>,
              "anira_container has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_pixel_format>, int32_t>,
              "anira_pixel_format has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_color_matrix>, int32_t>,
              "anira_color_matrix has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_color_range>, int32_t>,
              "anira_color_range has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_axis_tag>, int32_t>,
              "anira_axis_tag has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_role>, int32_t>,
              "anira_role has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_contract_kind>, int32_t>,
              "anira_contract_kind has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_budget_kind>, int32_t>,
              "anira_budget_kind has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_warmup_mode>, int32_t>,
              "anira_warmup_mode has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_warmup_outcome>, int32_t>,
              "anira_warmup_outcome has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_hook_source>, int32_t>,
              "anira_hook_source has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_rt_verdict>, int32_t>,
              "anira_rt_verdict has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_plan_state>, int32_t>,
              "anira_plan_state has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_miss_policy>, int32_t>,
              "anira_miss_policy has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_variant_state>, int32_t>,
              "anira_variant_state has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_execution>, int32_t>,
              "anira_execution has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_late_policy>, int32_t>,
              "anira_late_policy has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_scheduling>, int32_t>,
              "anira_scheduling has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_ownership>, int32_t>,
              "anira_ownership has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_exec_policy>, int32_t>,
              "anira_exec_policy has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_gl_threads>, int32_t>,
              "anira_gl_threads has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_wait_strategy>, int32_t>,
              "anira_wait_strategy has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_thread_priority>, int32_t>,
              "anira_thread_priority has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_log_level>, int32_t>,
              "anira_log_level has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_log_drain>, int32_t>,
              "anira_log_drain has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_edge_class>, int32_t>,
              "anira_edge_class has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_mover_flags>, int32_t>,
              "anira_mover_flags has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_probe_rung>, int32_t>,
              "anira_probe_rung has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_memory_kind>, int32_t>,
              "anira_memory_kind has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_model_state>, int32_t>,
              "anira_model_state has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_bytes_ownership>, int32_t>,
              "anira_bytes_ownership has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_ticket_status>, int32_t>,
              "anira_ticket_status has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_pad_policy>, int32_t>,
              "anira_pad_policy has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_job_stream>, int32_t>,
              "anira_job_stream has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_engine>, int32_t>,
              "anira_engine has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_provider>, int32_t>,
              "anira_provider has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_phase>, int32_t>,
              "anira_phase has the underlying type int32_t");
static_assert(std::is_same_v<std::underlying_type_t<anira_binding>, int32_t>,
              "anira_binding has the underlying type int32_t");
