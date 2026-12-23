# ==============================================================================
# anira · cmake/tanh-lib-pin.cmake — the tanh-lib commit, in one place.
#
#   ANIRA_TANH_LIB_REPOSITORY   the repository anira fetches tanh-lib from
#   ANIRA_TANH_LIB_COMMIT       the commit it pins
#
# Read by CMakeLists.txt (the private copy of tanh-lib's core that libanira absorbs) and by
# test/contracts/install/CMakeLists.txt (the host's own tanh-lib of consumer_tanh_first), so the
# two can never pin different commits. anira and the pinned tanh-lib must carry the same
# tanh-tooling tag in cmake/tanh/ (modules-version.cmake warns otherwise).
# ==============================================================================
include_guard(GLOBAL)

set(ANIRA_TANH_LIB_REPOSITORY https://github.com/tanh-lab/tanh-lib.git)
# v0.9.0 (f2bc33b). Needed since v0.9.0 (tanh-lab/tanh-lib#187): thl::core::ThreadPolicy, a
# portable level (Background, Low, Normal, High, VeryHigh, RealTime) with a Linux block (the
# SCHED_FIFO priority, default 4, and the nice) and an Apple block (the time constraint and the QoS
# relative priority), ThreadOptions::m_policy, Thread::set_current_policy() and
# Thread::current_state(), through which each thread group of the context applies its
# anira_thread_policy and reads back what it got (InferenceThread::start); a refused RealTime runs
# at VeryHigh, and every value out of range is refused, never clamped. Needed since v0.8.0
# (tanh-lab/tanh-lib#185): a ThreadPriority::RealTime
# thread on Linux and Android gets a timer slack of 1 ns (PR_SET_TIMERSLACK) before its
# SCHED_FIFO request, so an inference thread left at nice -10 (no rtprio rights) no longer ends
# each backoff sleep and timed wait up to 50 us late. Needed since v0.7.0:
# thl::core::RealtimeConstraint and
# ThreadOptions::m_realtime (tanh-lab/tanh-lib#158; AppleThreadPolicy::m_time_constraint since
# v0.9.0), the Mach time-constraint policy a ThreadPriority::RealTime thread asks for on Apple
# platforms, to which the realtime threads pass their values (InferenceThread::start). With v0.7.0 the absorbed core also compiles
# src/core/History.cpp (thl::History, tanh-lab/tanh-lib#162) and src/core/ControlLoop.cpp
# (thl::core::ControlLoop), which tanh_add_core_library lists and anira does not call, and
# defines TANH_VERSION for src/core.cpp alone instead of on the target. Needed since v0.6.0
# (tanh-lab/tanh-lib#101): thl::RCU's publication in two steps
# (RCU::stage_update() / stage_replace(), which build the next version and reserve what its
# publication needs and may throw, and RCU::commit(Staged&&), which is noexcept and allocates
# nothing), through which
# anira_handler_add_variant and anira_handler_remove_variant publish a session's plan table and
# a handler's plan rows together, behind everything that can fail. Needed since v0.5.1
# (tanh-lab/tanh-lib#68): thl::RCU's reader slots (RCU::add_reader(), read_scope(Reader)), a read
# section that allocates nothing, locks nothing and registers no thread, which a handler's plan
# table is read through on the driving thread while a control thread replaces it, and the nested
# read scopes and the reader-node lifetime fix that come with them. Needed since v0.5.0
# (tanh-lab/tanh-lib#84): tanh_add_core_library in cmake/core-library.cmake and the inline ABI
# namespace (thl::inline THL_ABI_NAMESPACE), through which CMakeLists.txt builds anira_tanh_core
# in thl::anira. Needed since v0.4.0: the strided RingBuffer calls (tanh-lab/tanh-lib#50:
# push_block / pop_block / peek_past_block with a stride) that anira_ring forwards to. Needed
# since v0.3.0: the logger carriers (tanh-lab/tanh-lib#37: platform identity, per-record flags,
# the drop count on the record) and the compiled log ceiling (#38). tanh-tooling v0.3.0, the
# same tooling tag this tree pins.
set(ANIRA_TANH_LIB_COMMIT f2bc33bd2e69b8db8c0bf363fe258dec820b8e02)
