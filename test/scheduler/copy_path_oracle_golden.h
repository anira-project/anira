#ifndef ANIRA_TEST_COPY_PATH_ORACLE_GOLDEN_H
#define ANIRA_TEST_COPY_PATH_ORACLE_GOLDEN_H

// The golden transcripts of test_CopyPathOracle.cpp: what the float copy core of
// InferenceManager (process_input, process_output, hold_output, bypass_output and clear_output
// over float***, src/scheduler/InferenceManager.cpp) did at commit f7e062b, the last commit
// before that core was rewritten over anira_tensor.
//
// Produced once, on that commit's core, by running the scenarios with
//     ANIRA_COPY_ORACLE_RECORD=<file> test_scheduler --gtest_filter='CopyPathOracle.*'
// and pasting the file between the namespace braces below (test/support/copy_oracle.h,
// k_record_env). The build was quick-static (gcc, Debug, static, no engine); nothing in a
// transcript depends on the build, the machine or the timing, see "Determinism" in
// copy_oracle.h. Never record again to make a failing core pass: a difference is a change of
// what a host receives. A change that is meant is recorded for the one transcript it
// concerns, and its commit says so.
//
// Recorded again once, with Fares' authorisation (2026-10-31), when the catch-up after a miss
// changed by decision: every late sample that has arrived is discarded, so a block is the
// stream at its latency or a miss under the policy, never late samples (InferenceManager::
// process_output). Thirteen transcripts changed, every one of the starved, block-size,
// push/pop, multi-slot, mono-to-stereo and waiting scenarios but k_manager_generator. A call
// differs from the earlier recording only where the earlier one delivered late samples (it is
// now a miss with the policy's fill) and in what follows from that: the ring levels of a miss
// before it (the late samples are discarded during the miss), the "settled:" ring levels, the
// Static row of a block that became a miss (as every missed block's in its transcript) and the
// fill of a later HOLD_LAST miss (it repeats the last block delivered, an earlier one now). The
// commit that recorded them lists every changed call with how late its samples were.

//
// Recorded again with Fares' authorisation (2026-11-05) for #235: a non-streamed output no longer
// rounds the latency of the stream up to whole hops (LatencyCalculator::sync_latencies counts
// the Streamed outputs alone). Three transcripts changed, k_manager_multi_zeros, _hold_last and
// _bypass, whose model has a Streamed and a Static output under host blocks of 1 to 8 samples
// of a hop of 8: the inference queue of 15/8 hops is no longer rounded to 2 by the Static output.
// Their prepare line says latency=[15,0] and recv_capacity=[47,0] (16 and 48 before), every
// receive ring holds one sample less, and every output sample arrives one position earlier;
// every call's outcome is the recording of the previous file.
//
// Recorded again once, with Fares' authorisation (2026-12-29), when the Hard latency came to cover
// every sequence of a range's blocks under a burst host (#330, #228): k_manager_waiting_stems
// alone, whose contract (blocks of 1 to 8 at a driver ratio of 0.5) reports 15 samples where every
// block held from call to call needed 8 (a period of eight 1-sample calls needs a hop its first
// call completed, before the 0.88-sample inference ends). Its latency, its structs (2 to 4), its
// receive capacity (24 to 47) and the receive ring levels (7 higher; 4 at call #10, which pops
// 3 of the 7) changed, the outputs of calls #2 to #9 come 7 samples later, and call #10 (a pop of
// 3 samples without input) is delivered from the 7 samples more where it missed; nothing else.
//
// Reading a transcript. The first line is what prepare left: the latencies, the ring
// capacities, the inference structs, the samples waiting per channel in every send and receive
// ring ("-" for a Static slot, which has no ring). A call is "#<n> <function> in=<counts handed
// in> out=<requests> [in-place] [null-unused] -> in=<num_input_samples after the call>
// out=<num_output_samples after the call> returned=<out when the returned pointer is
// num_output_samples> missed=<last_block_missed()> [outcome=<Core::WaitOutcome>]", then the
// rings as the call left them. Below it, one line per channel of every output the call was
// handed (io0 is the shared memory of an in-place call): the requested floats, " |", then two
// guard floats. "." is a float the call did not write. "settled:" is the rings after the gate
// opened and every submitted inference was collected; a call without it left its inferences
// at the closed gate.

#include <string_view>

namespace anira_test::oracle {

inline constexpr std::string_view k_manager_block_sizes_zeros = R"oracle(
latency=[15] send_capacity=[15] recv_capacity=[47] structs=4 send=[0/0] recv=[15/15]
#1 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[15/15]
#2 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 1 | . .
  out0.c1: 0 0 0 0 0 0 0 1001 | . .
  settled: send=[0/0] recv=[15/15]
#3 process_nowait in=[3] out=[3] -> in=[3] out=[3] returned=out missed=0 send=[3/3] recv=[12/12]
  out0.c0: 2 3 4 | . .
  out0.c1: 1002 1003 1004 | . .
  settled: send=[3/3] recv=[12/12]
#4 process_nowait in=[3] out=[3] -> in=[3] out=[3] returned=out missed=0 send=[6/6] recv=[9/9]
  out0.c0: 5 6 7 | . .
  out0.c1: 1005 1006 1007 | . .
  settled: send=[6/6] recv=[9/9]
#5 process_nowait in=[3] out=[3] -> in=[3] out=[3] returned=out missed=0 send=[1/1] recv=[6/6]
  out0.c0: 8 9 10 | . .
  out0.c1: 1008 1009 1010 | . .
  settled: send=[1/1] recv=[14/14]
#6 process_nowait in=[0] out=[0] -> in=[0] out=[0] returned=out missed=0 send=[1/1] recv=[14/14]
  out0.c0: | . .
  out0.c1: | . .
  settled: send=[1/1] recv=[14/14]
#7 process_nowait in=[13] out=[13] -> in=[13] out=[13] returned=out missed=0 send=[6/6] recv=[1/1]
  out0.c0: 11 12 13 14 15 16 17 18 19 20 21 22 23 | . .
  out0.c1: 1011 1012 1013 1014 1015 1016 1017 1018 1019 1020 1021 1022 1023 | . .
  settled: send=[6/6] recv=[9/9]
#8 process_nowait in=[8] out=[8] in-place -> in=[8] out=[8] returned=out missed=0 send=[6/6] recv=[1/1]
  io0.c0: 24 25 26 27 28 29 30 31 | . .
  io0.c1: 1024 1025 1026 1027 1028 1029 1030 1031 | . .
  settled: send=[6/6] recv=[9/9]
#9 process_nowait in=[3] out=[3] in-place -> in=[3] out=[3] returned=out missed=0 send=[1/1] recv=[6/6]
  io0.c0: 32 33 34 | . .
  io0.c1: 1032 1033 1034 | . .
  settled: send=[1/1] recv=[14/14]
#10 process_nowait in=[13] out=[13] in-place -> in=[13] out=[13] returned=out missed=0 send=[6/6] recv=[1/1]
  io0.c0: 35 36 37 38 39 40 41 42 43 44 45 46 47 | . .
  io0.c1: 1035 1036 1037 1038 1039 1040 1041 1042 1043 1044 1045 1046 1047 | . .
  settled: send=[6/6] recv=[9/9]
#11 process_nowait in=[0] out=[0] in-place -> in=[0] out=[0] returned=out missed=0 send=[6/6] recv=[9/9]
  io0.c0: | . .
  io0.c1: | . .
  settled: send=[6/6] recv=[9/9]
#12 process in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[6/6] recv=[1/1]
  out0.c0: 48 49 50 51 52 53 54 55 | . .
  out0.c1: 1048 1049 1050 1051 1052 1053 1054 1055 | . .
  settled: send=[6/6] recv=[9/9]
#13 process_nowait in=[8] out=[40] -> in=[8] out=[0] returned=out missed=1 send=[6/6] recv=[9/9]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[6/6] recv=[17/17]
#14 process_nowait in=[8] out=[40] in-place -> in=[8] out=[0] returned=out missed=1 send=[6/6] recv=[0/0]
  io0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  io0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[6/6] recv=[8/8]
#15 process_nowait in=[8] out=[3] -> in=[8] out=[0] returned=out missed=1 send=[6/6] recv=[0/0]
  out0.c0: 0 0 0 | . .
  out0.c1: 0 0 0 | . .
  settled: send=[6/6] recv=[8/8]
#16 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[6/6] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[6/6] recv=[8/8]
#17 reset send=[0/0] recv=[15/15]
#18 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[15/15]
#19 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 103 | . .
  out0.c1: 0 0 0 0 0 0 0 1103 | . .
  settled: send=[0/0] recv=[15/15]
#20 process_nowait in=[20] out=[13] -> in=[20] out=[13] returned=out missed=0 send=[7/7] recv=[2/2]
  out0.c0: 104 105 106 107 108 109 110 111 112 113 114 115 116 | . .
  out0.c1: 1104 1105 1106 1107 1108 1109 1110 1111 1112 1113 1114 1115 1116 | . .
  settled: send=[7/7] recv=[10/10]
#21 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[7/7] recv=[2/2]
  out0.c0: 117 118 124 125 126 127 128 129 | . .
  out0.c1: 1117 1118 1124 1125 1126 1127 1128 1129 | . .
  settled: send=[7/7] recv=[10/10]
#22 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[7/7] recv=[2/2]
  out0.c0: 130 131 132 133 134 135 136 137 | . .
  out0.c1: 1130 1131 1132 1133 1134 1135 1136 1137 | . .
  settled: send=[7/7] recv=[10/10]
)oracle";

inline constexpr std::string_view k_manager_block_sizes_hold_last = R"oracle(
latency=[15] send_capacity=[15] recv_capacity=[47] structs=4 send=[0/0] recv=[15/15]
#1 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[15/15]
#2 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 1 | . .
  out0.c1: 0 0 0 0 0 0 0 1001 | . .
  settled: send=[0/0] recv=[15/15]
#3 process_nowait in=[3] out=[3] -> in=[3] out=[3] returned=out missed=0 send=[3/3] recv=[12/12]
  out0.c0: 2 3 4 | . .
  out0.c1: 1002 1003 1004 | . .
  settled: send=[3/3] recv=[12/12]
#4 process_nowait in=[3] out=[3] -> in=[3] out=[3] returned=out missed=0 send=[6/6] recv=[9/9]
  out0.c0: 5 6 7 | . .
  out0.c1: 1005 1006 1007 | . .
  settled: send=[6/6] recv=[9/9]
#5 process_nowait in=[3] out=[3] -> in=[3] out=[3] returned=out missed=0 send=[1/1] recv=[6/6]
  out0.c0: 8 9 10 | . .
  out0.c1: 1008 1009 1010 | . .
  settled: send=[1/1] recv=[14/14]
#6 process_nowait in=[0] out=[0] -> in=[0] out=[0] returned=out missed=0 send=[1/1] recv=[14/14]
  out0.c0: | . .
  out0.c1: | . .
  settled: send=[1/1] recv=[14/14]
#7 process_nowait in=[13] out=[13] -> in=[13] out=[13] returned=out missed=0 send=[6/6] recv=[1/1]
  out0.c0: 11 12 13 14 15 16 17 18 19 20 21 22 23 | . .
  out0.c1: 1011 1012 1013 1014 1015 1016 1017 1018 1019 1020 1021 1022 1023 | . .
  settled: send=[6/6] recv=[9/9]
#8 process_nowait in=[8] out=[8] in-place -> in=[8] out=[8] returned=out missed=0 send=[6/6] recv=[1/1]
  io0.c0: 24 25 26 27 28 29 30 31 | . .
  io0.c1: 1024 1025 1026 1027 1028 1029 1030 1031 | . .
  settled: send=[6/6] recv=[9/9]
#9 process_nowait in=[3] out=[3] in-place -> in=[3] out=[3] returned=out missed=0 send=[1/1] recv=[6/6]
  io0.c0: 32 33 34 | . .
  io0.c1: 1032 1033 1034 | . .
  settled: send=[1/1] recv=[14/14]
#10 process_nowait in=[13] out=[13] in-place -> in=[13] out=[13] returned=out missed=0 send=[6/6] recv=[1/1]
  io0.c0: 35 36 37 38 39 40 41 42 43 44 45 46 47 | . .
  io0.c1: 1035 1036 1037 1038 1039 1040 1041 1042 1043 1044 1045 1046 1047 | . .
  settled: send=[6/6] recv=[9/9]
#11 process_nowait in=[0] out=[0] in-place -> in=[0] out=[0] returned=out missed=0 send=[6/6] recv=[9/9]
  io0.c0: | . .
  io0.c1: | . .
  settled: send=[6/6] recv=[9/9]
#12 process in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[6/6] recv=[1/1]
  out0.c0: 48 49 50 51 52 53 54 55 | . .
  out0.c1: 1048 1049 1050 1051 1052 1053 1054 1055 | . .
  settled: send=[6/6] recv=[9/9]
#13 process_nowait in=[8] out=[40] -> in=[8] out=[0] returned=out missed=1 send=[6/6] recv=[9/9]
  out0.c0: 48 49 50 51 52 53 54 55 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 1048 1049 1050 1051 1052 1053 1054 1055 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[6/6] recv=[17/17]
#14 process_nowait in=[8] out=[40] in-place -> in=[8] out=[0] returned=out missed=1 send=[6/6] recv=[0/0]
  io0.c0: 48 49 50 51 52 53 54 55 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  io0.c1: 1048 1049 1050 1051 1052 1053 1054 1055 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[6/6] recv=[8/8]
#15 process_nowait in=[8] out=[3] -> in=[8] out=[0] returned=out missed=1 send=[6/6] recv=[0/0]
  out0.c0: 48 49 50 | . .
  out0.c1: 1048 1049 1050 | . .
  settled: send=[6/6] recv=[8/8]
#16 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[6/6] recv=[0/0]
  out0.c0: 48 49 50 51 52 53 54 55 | . .
  out0.c1: 1048 1049 1050 1051 1052 1053 1054 1055 | . .
  settled: send=[6/6] recv=[8/8]
#17 reset send=[0/0] recv=[15/15]
#18 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[15/15]
#19 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 103 | . .
  out0.c1: 0 0 0 0 0 0 0 1103 | . .
  settled: send=[0/0] recv=[15/15]
#20 process_nowait in=[20] out=[13] -> in=[20] out=[13] returned=out missed=0 send=[7/7] recv=[2/2]
  out0.c0: 104 105 106 107 108 109 110 111 112 113 114 115 116 | . .
  out0.c1: 1104 1105 1106 1107 1108 1109 1110 1111 1112 1113 1114 1115 1116 | . .
  settled: send=[7/7] recv=[10/10]
#21 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[7/7] recv=[2/2]
  out0.c0: 117 118 124 125 126 127 128 129 | . .
  out0.c1: 1117 1118 1124 1125 1126 1127 1128 1129 | . .
  settled: send=[7/7] recv=[10/10]
#22 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[7/7] recv=[2/2]
  out0.c0: 130 131 132 133 134 135 136 137 | . .
  out0.c1: 1130 1131 1132 1133 1134 1135 1136 1137 | . .
  settled: send=[7/7] recv=[10/10]
)oracle";

inline constexpr std::string_view k_manager_block_sizes_bypass = R"oracle(
latency=[15] send_capacity=[15] recv_capacity=[47] structs=4 send=[0/0] recv=[15/15]
#1 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[15/15]
#2 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 1 | . .
  out0.c1: 0 0 0 0 0 0 0 1001 | . .
  settled: send=[0/0] recv=[15/15]
#3 process_nowait in=[3] out=[3] -> in=[3] out=[3] returned=out missed=0 send=[3/3] recv=[12/12]
  out0.c0: 2 3 4 | . .
  out0.c1: 1002 1003 1004 | . .
  settled: send=[3/3] recv=[12/12]
#4 process_nowait in=[3] out=[3] -> in=[3] out=[3] returned=out missed=0 send=[6/6] recv=[9/9]
  out0.c0: 5 6 7 | . .
  out0.c1: 1005 1006 1007 | . .
  settled: send=[6/6] recv=[9/9]
#5 process_nowait in=[3] out=[3] -> in=[3] out=[3] returned=out missed=0 send=[1/1] recv=[6/6]
  out0.c0: 8 9 10 | . .
  out0.c1: 1008 1009 1010 | . .
  settled: send=[1/1] recv=[14/14]
#6 process_nowait in=[0] out=[0] -> in=[0] out=[0] returned=out missed=0 send=[1/1] recv=[14/14]
  out0.c0: | . .
  out0.c1: | . .
  settled: send=[1/1] recv=[14/14]
#7 process_nowait in=[13] out=[13] -> in=[13] out=[13] returned=out missed=0 send=[6/6] recv=[1/1]
  out0.c0: 11 12 13 14 15 16 17 18 19 20 21 22 23 | . .
  out0.c1: 1011 1012 1013 1014 1015 1016 1017 1018 1019 1020 1021 1022 1023 | . .
  settled: send=[6/6] recv=[9/9]
#8 process_nowait in=[8] out=[8] in-place -> in=[8] out=[8] returned=out missed=0 send=[6/6] recv=[1/1]
  io0.c0: 24 25 26 27 28 29 30 31 | . .
  io0.c1: 1024 1025 1026 1027 1028 1029 1030 1031 | . .
  settled: send=[6/6] recv=[9/9]
#9 process_nowait in=[3] out=[3] in-place -> in=[3] out=[3] returned=out missed=0 send=[1/1] recv=[6/6]
  io0.c0: 32 33 34 | . .
  io0.c1: 1032 1033 1034 | . .
  settled: send=[1/1] recv=[14/14]
#10 process_nowait in=[13] out=[13] in-place -> in=[13] out=[13] returned=out missed=0 send=[6/6] recv=[1/1]
  io0.c0: 35 36 37 38 39 40 41 42 43 44 45 46 47 | . .
  io0.c1: 1035 1036 1037 1038 1039 1040 1041 1042 1043 1044 1045 1046 1047 | . .
  settled: send=[6/6] recv=[9/9]
#11 process_nowait in=[0] out=[0] in-place -> in=[0] out=[0] returned=out missed=0 send=[6/6] recv=[9/9]
  io0.c0: | . .
  io0.c1: | . .
  settled: send=[6/6] recv=[9/9]
#12 process in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[6/6] recv=[1/1]
  out0.c0: 48 49 50 51 52 53 54 55 | . .
  out0.c1: 1048 1049 1050 1051 1052 1053 1054 1055 | . .
  settled: send=[6/6] recv=[9/9]
#13 process_nowait in=[8] out=[40] -> in=[8] out=[0] returned=out missed=1 send=[6/6] recv=[9/9]
  out0.c0: 71 72 73 74 75 76 77 78 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 1071 1072 1073 1074 1075 1076 1077 1078 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[6/6] recv=[17/17]
#14 process_nowait in=[8] out=[40] in-place -> in=[8] out=[0] returned=out missed=1 send=[6/6] recv=[0/0]
  io0.c0: 79 80 81 82 83 84 85 86 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  io0.c1: 1079 1080 1081 1082 1083 1084 1085 1086 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[6/6] recv=[8/8]
#15 process_nowait in=[8] out=[3] -> in=[8] out=[0] returned=out missed=1 send=[6/6] recv=[0/0]
  out0.c0: 87 88 89 | . .
  out0.c1: 1087 1088 1089 | . .
  settled: send=[6/6] recv=[8/8]
#16 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[6/6] recv=[0/0]
  out0.c0: 95 96 97 98 99 100 101 102 | . .
  out0.c1: 1095 1096 1097 1098 1099 1100 1101 1102 | . .
  settled: send=[6/6] recv=[8/8]
#17 reset send=[0/0] recv=[15/15]
#18 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[15/15]
#19 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 103 | . .
  out0.c1: 0 0 0 0 0 0 0 1103 | . .
  settled: send=[0/0] recv=[15/15]
#20 process_nowait in=[20] out=[13] -> in=[20] out=[13] returned=out missed=0 send=[7/7] recv=[2/2]
  out0.c0: 104 105 106 107 108 109 110 111 112 113 114 115 116 | . .
  out0.c1: 1104 1105 1106 1107 1108 1109 1110 1111 1112 1113 1114 1115 1116 | . .
  settled: send=[7/7] recv=[10/10]
#21 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[7/7] recv=[2/2]
  out0.c0: 117 118 124 125 126 127 128 129 | . .
  out0.c1: 1117 1118 1124 1125 1126 1127 1128 1129 | . .
  settled: send=[7/7] recv=[10/10]
#22 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[7/7] recv=[2/2]
  out0.c0: 130 131 132 133 134 135 136 137 | . .
  out0.c1: 1130 1131 1132 1133 1134 1135 1136 1137 | . .
  settled: send=[7/7] recv=[10/10]
)oracle";

inline constexpr std::string_view k_manager_starved_zeros = R"oracle(
latency=[15] send_capacity=[15] recv_capacity=[47] structs=4 send=[0/0] recv=[15/15]
#1 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[15/15]
#2 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 1 | . .
  out0.c1: 0 0 0 0 0 0 0 1001 | . .
  settled: send=[0/0] recv=[15/15]
#3 process_nowait in=[13] out=[13] -> in=[13] out=[13] returned=out missed=0 send=[5/5] recv=[2/2]
  out0.c0: 2 3 4 5 6 7 8 9 10 11 12 13 14 | . .
  out0.c1: 1002 1003 1004 1005 1006 1007 1008 1009 1010 1011 1012 1013 1014 | . .
#4 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[5/5] recv=[2/2]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
#5 process_nowait in=[3] out=[13] -> in=[3] out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
#6 process_nowait in=[8] out=[8] in-place -> in=[8] out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  io0.c0: 0 0 0 0 0 0 0 0 | . .
  io0.c1: 0 0 0 0 0 0 0 0 | . .
#7 process_nowait in=[5] out=[3] -> in=[5] out=[0] returned=out missed=1 send=[5/5] recv=[0/0]
  out0.c0: 0 0 0 | . .
  out0.c1: 0 0 0 | . .
#8 pop_data out=[8] -> out=[0] returned=out missed=1 send=[5/5] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[5/5] recv=[32/32]
#9 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[5/5] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[5/5] recv=[8/8]
#10 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[5/5] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[5/5] recv=[8/8]
#11 reset send=[0/0] recv=[15/15]
#12 pop_data out=[20] -> out=[0] returned=out missed=1 send=[0/0] recv=[15/15]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[15/15]
#13 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[8/8]
#14 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[8/8]
)oracle";

inline constexpr std::string_view k_manager_starved_hold_last = R"oracle(
latency=[15] send_capacity=[15] recv_capacity=[47] structs=4 send=[0/0] recv=[15/15]
#1 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[15/15]
#2 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 1 | . .
  out0.c1: 0 0 0 0 0 0 0 1001 | . .
  settled: send=[0/0] recv=[15/15]
#3 process_nowait in=[13] out=[13] -> in=[13] out=[13] returned=out missed=0 send=[5/5] recv=[2/2]
  out0.c0: 2 3 4 5 6 7 8 9 10 11 12 13 14 | . .
  out0.c1: 1002 1003 1004 1005 1006 1007 1008 1009 1010 1011 1012 1013 1014 | . .
#4 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[5/5] recv=[2/2]
  out0.c0: 2 3 4 5 6 7 8 9 | . .
  out0.c1: 1002 1003 1004 1005 1006 1007 1008 1009 | . .
#5 process_nowait in=[3] out=[13] -> in=[3] out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  out0.c0: 2 3 4 5 6 7 8 9 0 0 0 0 0 | . .
  out0.c1: 1002 1003 1004 1005 1006 1007 1008 1009 0 0 0 0 0 | . .
#6 process_nowait in=[8] out=[8] in-place -> in=[8] out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  io0.c0: 2 3 4 5 6 7 8 9 | . .
  io0.c1: 1002 1003 1004 1005 1006 1007 1008 1009 | . .
#7 process_nowait in=[5] out=[3] -> in=[5] out=[0] returned=out missed=1 send=[5/5] recv=[0/0]
  out0.c0: 2 3 4 | . .
  out0.c1: 1002 1003 1004 | . .
#8 pop_data out=[8] -> out=[0] returned=out missed=1 send=[5/5] recv=[0/0]
  out0.c0: 2 3 4 5 6 7 8 9 | . .
  out0.c1: 1002 1003 1004 1005 1006 1007 1008 1009 | . .
  settled: send=[5/5] recv=[32/32]
#9 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[5/5] recv=[0/0]
  out0.c0: 2 3 4 5 6 7 8 9 | . .
  out0.c1: 1002 1003 1004 1005 1006 1007 1008 1009 | . .
  settled: send=[5/5] recv=[8/8]
#10 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[5/5] recv=[0/0]
  out0.c0: 2 3 4 5 6 7 8 9 | . .
  out0.c1: 1002 1003 1004 1005 1006 1007 1008 1009 | . .
  settled: send=[5/5] recv=[8/8]
#11 reset send=[0/0] recv=[15/15]
#12 pop_data out=[20] -> out=[0] returned=out missed=1 send=[0/0] recv=[15/15]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[15/15]
#13 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[8/8]
#14 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[8/8]
)oracle";

inline constexpr std::string_view k_manager_starved_bypass = R"oracle(
latency=[15] send_capacity=[15] recv_capacity=[47] structs=4 send=[0/0] recv=[15/15]
#1 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[15/15]
#2 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 1 | . .
  out0.c1: 0 0 0 0 0 0 0 1001 | . .
  settled: send=[0/0] recv=[15/15]
#3 process_nowait in=[13] out=[13] -> in=[13] out=[13] returned=out missed=0 send=[5/5] recv=[2/2]
  out0.c0: 2 3 4 5 6 7 8 9 10 11 12 13 14 | . .
  out0.c1: 1002 1003 1004 1005 1006 1007 1008 1009 1010 1011 1012 1013 1014 | . .
#4 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[5/5] recv=[2/2]
  out0.c0: 30 31 32 33 34 35 36 37 | . .
  out0.c1: 1030 1031 1032 1033 1034 1035 1036 1037 | . .
#5 process_nowait in=[3] out=[13] -> in=[3] out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  out0.c0: 38 39 40 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 1038 1039 1040 0 0 0 0 0 0 0 0 0 0 | . .
#6 process_nowait in=[8] out=[8] in-place -> in=[8] out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  io0.c0: 41 42 43 44 45 46 47 48 | . .
  io0.c1: 1041 1042 1043 1044 1045 1046 1047 1048 | . .
#7 process_nowait in=[5] out=[3] -> in=[5] out=[0] returned=out missed=1 send=[5/5] recv=[0/0]
  out0.c0: 49 50 51 | . .
  out0.c1: 1049 1050 1051 | . .
#8 pop_data out=[8] -> out=[0] returned=out missed=1 send=[5/5] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[5/5] recv=[32/32]
#9 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[5/5] recv=[0/0]
  out0.c0: 54 55 56 57 58 59 60 61 | . .
  out0.c1: 1054 1055 1056 1057 1058 1059 1060 1061 | . .
  settled: send=[5/5] recv=[8/8]
#10 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[5/5] recv=[0/0]
  out0.c0: 62 63 64 65 66 67 68 69 | . .
  out0.c1: 1062 1063 1064 1065 1066 1067 1068 1069 | . .
  settled: send=[5/5] recv=[8/8]
#11 reset send=[0/0] recv=[15/15]
#12 pop_data out=[20] -> out=[0] returned=out missed=1 send=[0/0] recv=[15/15]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[15/15]
#13 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  out0.c0: 70 71 72 73 74 75 76 77 | . .
  out0.c1: 1070 1071 1072 1073 1074 1075 1076 1077 | . .
  settled: send=[0/0] recv=[8/8]
#14 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  out0.c0: 78 79 80 81 82 83 84 85 | . .
  out0.c1: 1078 1079 1080 1081 1082 1083 1084 1085 | . .
  settled: send=[0/0] recv=[8/8]
)oracle";

inline constexpr std::string_view k_manager_push_pop_zeros = R"oracle(
latency=[15] send_capacity=[15] recv_capacity=[47] structs=4 send=[0/0] recv=[15/15]
#1 push_data in=[8] -> in=[8] send=[0/0] recv=[15/15]
  settled: send=[0/0] recv=[23/23]
#2 push_data in=[3] -> in=[3] send=[3/3] recv=[23/23]
  settled: send=[3/3] recv=[23/23]
#3 push_data in=[5] -> in=[5] send=[0/0] recv=[23/23]
  settled: send=[0/0] recv=[31/31]
#4 pop_data out=[5] -> out=[5] returned=out missed=0 send=[0/0] recv=[26/26]
  out0.c0: 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[26/26]
#5 pop_data out=[11] -> out=[11] returned=out missed=0 send=[0/0] recv=[15/15]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 1 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 1001 | . .
  settled: send=[0/0] recv=[15/15]
#6 pop_data out=[0] -> out=[0] returned=out missed=0 send=[0/0] recv=[15/15]
  out0.c0: | . .
  out0.c1: | . .
  settled: send=[0/0] recv=[15/15]
#7 pop_data out=[30] -> out=[0] returned=out missed=1 send=[0/0] recv=[15/15]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[15/15]
#8 push_data in=[8] -> in=[8] send=[0/0] recv=[15/15]
  settled: send=[0/0] recv=[23/23]
#9 pop_data out=[8] -> out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[0/0]
#10 push_data in=[8] -> in=[8] send=[0/0] recv=[0/0]
#11 pop_data_until out=[8] -> out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[8/8]
#12 pop_data out=[13] -> out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[0/0]
)oracle";

inline constexpr std::string_view k_manager_push_pop_hold_last = R"oracle(
latency=[15] send_capacity=[15] recv_capacity=[47] structs=4 send=[0/0] recv=[15/15]
#1 push_data in=[8] -> in=[8] send=[0/0] recv=[15/15]
  settled: send=[0/0] recv=[23/23]
#2 push_data in=[3] -> in=[3] send=[3/3] recv=[23/23]
  settled: send=[3/3] recv=[23/23]
#3 push_data in=[5] -> in=[5] send=[0/0] recv=[23/23]
  settled: send=[0/0] recv=[31/31]
#4 pop_data out=[5] -> out=[5] returned=out missed=0 send=[0/0] recv=[26/26]
  out0.c0: 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[26/26]
#5 pop_data out=[11] -> out=[11] returned=out missed=0 send=[0/0] recv=[15/15]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 1 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 1001 | . .
  settled: send=[0/0] recv=[15/15]
#6 pop_data out=[0] -> out=[0] returned=out missed=0 send=[0/0] recv=[15/15]
  out0.c0: | . .
  out0.c1: | . .
  settled: send=[0/0] recv=[15/15]
#7 pop_data out=[30] -> out=[0] returned=out missed=1 send=[0/0] recv=[15/15]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[15/15]
#8 push_data in=[8] -> in=[8] send=[0/0] recv=[15/15]
  settled: send=[0/0] recv=[23/23]
#9 pop_data out=[8] -> out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[0/0]
#10 push_data in=[8] -> in=[8] send=[0/0] recv=[0/0]
#11 pop_data_until out=[8] -> out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[8/8]
#12 pop_data out=[13] -> out=[0] returned=out missed=1 send=[0/0] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[0/0]
)oracle";

inline constexpr std::string_view k_manager_multi_zeros = R"oracle(
latency=[15,0] send_capacity=[15,0] recv_capacity=[47,0] structs=4 send=[0/0/0,-] recv=[15/15/15,-]
#1 process_nowait in=[8,3] out=[8,3] -> in=[8,3] out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  out0.c2: 0 0 0 0 0 0 0 0 | . .
  out1.c0: 0 0 0 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#2 process_nowait in=[8,3] out=[8,3] -> in=[8,3] out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 0 0 0 0 0 0 0 1 | . .
  out0.c1: 0 0 0 0 0 0 0 1001 | . .
  out0.c2: 0 0 0 0 0 0 0 2001 | . .
  out1.c0: 910010 910011 910012 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#3 process_nowait in=[8,0] out=[8,0] null-unused -> in=[8,0] out=[8,0] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 2 3 4 5 6 7 8 9 | . .
  out0.c1: 1002 1003 1004 1005 1006 1007 1008 1009 | . .
  out0.c2: 2002 2003 2004 2005 2006 2007 2008 2009 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#4 process_nowait in=[0,3] out=[0,3] null-unused -> in=[0,3] out=[0,3] returned=out missed=0 send=[0/0/0,-] recv=[15/15/15,-]
  out1.c0: 910020 910021 910022 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#5 process_nowait in=[8,3] out=[8,5] -> in=[8,3] out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 10 11 12 13 14 15 16 17 | . .
  out0.c1: 1010 1011 1012 1013 1014 1015 1016 1017 | . .
  out0.c2: 2010 2011 2012 2013 2014 2015 2016 2017 | . .
  out1.c0: 910020 910021 910022 . . | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#6 process_nowait in=[8,2] out=[8,2] in-place -> in=[8,2] out=[8,2] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  io0.c0: 18 19 20 21 22 23 24 25 | . .
  io0.c1: 1018 1019 1020 1021 1022 1023 1024 1025 | . .
  io0.c2: 2018 2019 2020 2021 2022 2023 2024 2025 | . .
  out1.c0: 910050 910051 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#7 push_data in=[8,3] -> in=[8,3] send=[0/0/0,-] recv=[15/15/15,-]
  settled: send=[0/0/0,-] recv=[23/23/23,-]
#8 push_data in=[0,3] null-unused -> in=[0,3] send=[0/0/0,-] recv=[23/23/23,-]
  settled: send=[0/0/0,-] recv=[23/23/23,-]
#9 pop_data out=[8,3] -> out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[15/15/15,-]
  out0.c0: 26 27 28 29 30 31 32 33 | . .
  out0.c1: 1026 1027 1028 1029 1030 1031 1032 1033 | . .
  out0.c2: 2026 2027 2028 2029 2030 2031 2032 2033 | . .
  out1.c0: 910070 910071 910072 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#10 pop_data out=[0,3] null-unused -> out=[0,3] returned=out missed=0 send=[0/0/0,-] recv=[15/15/15,-]
  out1.c0: 910070 910071 910072 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#11 pop_data out=[8,0] null-unused -> out=[8,0] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 34 35 36 37 38 39 40 41 | . .
  out0.c1: 1034 1035 1036 1037 1038 1039 1040 1041 | . .
  out0.c2: 2034 2035 2036 2037 2038 2039 2040 2041 | . .
  settled: send=[0/0/0,-] recv=[7/7/7,-]
#12 process_nowait in=[8,3] out=[40,5] -> in=[8,3] out=[0,0] returned=out missed=1 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c2: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out1.c0: 0 0 0 0 0 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#13 process_nowait in=[8,3] out=[40,2] in-place -> in=[8,3] out=[0,0] returned=out missed=1 send=[0/0/0,-] recv=[0/0/0,-]
  io0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  io0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  io0.c2: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out1.c0: 0 0 | . .
  settled: send=[0/0/0,-] recv=[8/8/8,-]
#14 pop_data out=[40,3] -> out=[0,0] returned=out missed=1 send=[0/0/0,-] recv=[0/0/0,-]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c2: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out1.c0: 0 0 0 | . .
  settled: send=[0/0/0,-] recv=[0/0/0,-]
#15 process_nowait in=[8,3] out=[8,3] -> in=[8,3] out=[0,0] returned=out missed=1 send=[0/0/0,-] recv=[0/0/0,-]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  out0.c2: 0 0 0 0 0 0 0 0 | . .
  out1.c0: 0 0 0 | . .
  settled: send=[0/0/0,-] recv=[8/8/8,-]
#16 reset send=[0/0/0,-] recv=[15/15/15,-]
#17 process_nowait in=[8,3] out=[8,3] -> in=[8,3] out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  out0.c2: 0 0 0 0 0 0 0 0 | . .
  out1.c0: 910150 910151 910152 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#18 process_nowait in=[8,3] out=[8,3] -> in=[8,3] out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 0 0 0 0 0 0 0 73 | . .
  out0.c1: 0 0 0 0 0 0 0 1073 | . .
  out0.c2: 0 0 0 0 0 0 0 2073 | . .
  out1.c0: 910170 910171 910172 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
)oracle";

inline constexpr std::string_view k_manager_multi_hold_last = R"oracle(
latency=[15,0] send_capacity=[15,0] recv_capacity=[47,0] structs=4 send=[0/0/0,-] recv=[15/15/15,-]
#1 process_nowait in=[8,3] out=[8,3] -> in=[8,3] out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  out0.c2: 0 0 0 0 0 0 0 0 | . .
  out1.c0: 0 0 0 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#2 process_nowait in=[8,3] out=[8,3] -> in=[8,3] out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 0 0 0 0 0 0 0 1 | . .
  out0.c1: 0 0 0 0 0 0 0 1001 | . .
  out0.c2: 0 0 0 0 0 0 0 2001 | . .
  out1.c0: 910010 910011 910012 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#3 process_nowait in=[8,0] out=[8,0] null-unused -> in=[8,0] out=[8,0] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 2 3 4 5 6 7 8 9 | . .
  out0.c1: 1002 1003 1004 1005 1006 1007 1008 1009 | . .
  out0.c2: 2002 2003 2004 2005 2006 2007 2008 2009 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#4 process_nowait in=[0,3] out=[0,3] null-unused -> in=[0,3] out=[0,3] returned=out missed=0 send=[0/0/0,-] recv=[15/15/15,-]
  out1.c0: 910020 910021 910022 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#5 process_nowait in=[8,3] out=[8,5] -> in=[8,3] out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 10 11 12 13 14 15 16 17 | . .
  out0.c1: 1010 1011 1012 1013 1014 1015 1016 1017 | . .
  out0.c2: 2010 2011 2012 2013 2014 2015 2016 2017 | . .
  out1.c0: 910020 910021 910022 . . | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#6 process_nowait in=[8,2] out=[8,2] in-place -> in=[8,2] out=[8,2] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  io0.c0: 18 19 20 21 22 23 24 25 | . .
  io0.c1: 1018 1019 1020 1021 1022 1023 1024 1025 | . .
  io0.c2: 2018 2019 2020 2021 2022 2023 2024 2025 | . .
  out1.c0: 910050 910051 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#7 push_data in=[8,3] -> in=[8,3] send=[0/0/0,-] recv=[15/15/15,-]
  settled: send=[0/0/0,-] recv=[23/23/23,-]
#8 push_data in=[0,3] null-unused -> in=[0,3] send=[0/0/0,-] recv=[23/23/23,-]
  settled: send=[0/0/0,-] recv=[23/23/23,-]
#9 pop_data out=[8,3] -> out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[15/15/15,-]
  out0.c0: 26 27 28 29 30 31 32 33 | . .
  out0.c1: 1026 1027 1028 1029 1030 1031 1032 1033 | . .
  out0.c2: 2026 2027 2028 2029 2030 2031 2032 2033 | . .
  out1.c0: 910070 910071 910072 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#10 pop_data out=[0,3] null-unused -> out=[0,3] returned=out missed=0 send=[0/0/0,-] recv=[15/15/15,-]
  out1.c0: 910070 910071 910072 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#11 pop_data out=[8,0] null-unused -> out=[8,0] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 34 35 36 37 38 39 40 41 | . .
  out0.c1: 1034 1035 1036 1037 1038 1039 1040 1041 | . .
  out0.c2: 2034 2035 2036 2037 2038 2039 2040 2041 | . .
  settled: send=[0/0/0,-] recv=[7/7/7,-]
#12 process_nowait in=[8,3] out=[40,5] -> in=[8,3] out=[0,0] returned=out missed=1 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 34 35 36 37 38 39 40 41 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 1034 1035 1036 1037 1038 1039 1040 1041 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c2: 2034 2035 2036 2037 2038 2039 2040 2041 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out1.c0: 910070 910071 910072 . . | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#13 process_nowait in=[8,3] out=[40,2] in-place -> in=[8,3] out=[0,0] returned=out missed=1 send=[0/0/0,-] recv=[0/0/0,-]
  io0.c0: 34 35 36 37 38 39 40 41 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  io0.c1: 1034 1035 1036 1037 1038 1039 1040 1041 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  io0.c2: 2034 2035 2036 2037 2038 2039 2040 2041 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out1.c0: 910120 910121 | . .
  settled: send=[0/0/0,-] recv=[8/8/8,-]
#14 pop_data out=[40,3] -> out=[0,0] returned=out missed=1 send=[0/0/0,-] recv=[0/0/0,-]
  out0.c0: 34 35 36 37 38 39 40 41 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 1034 1035 1036 1037 1038 1039 1040 1041 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c2: 2034 2035 2036 2037 2038 2039 2040 2041 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out1.c0: 910130 910131 910132 | . .
  settled: send=[0/0/0,-] recv=[0/0/0,-]
#15 process_nowait in=[8,3] out=[8,3] -> in=[8,3] out=[0,0] returned=out missed=1 send=[0/0/0,-] recv=[0/0/0,-]
  out0.c0: 34 35 36 37 38 39 40 41 | . .
  out0.c1: 1034 1035 1036 1037 1038 1039 1040 1041 | . .
  out0.c2: 2034 2035 2036 2037 2038 2039 2040 2041 | . .
  out1.c0: 910130 910131 910132 | . .
  settled: send=[0/0/0,-] recv=[8/8/8,-]
#16 reset send=[0/0/0,-] recv=[15/15/15,-]
#17 process_nowait in=[8,3] out=[8,3] -> in=[8,3] out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  out0.c2: 0 0 0 0 0 0 0 0 | . .
  out1.c0: 910150 910151 910152 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#18 process_nowait in=[8,3] out=[8,3] -> in=[8,3] out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 0 0 0 0 0 0 0 73 | . .
  out0.c1: 0 0 0 0 0 0 0 1073 | . .
  out0.c2: 0 0 0 0 0 0 0 2073 | . .
  out1.c0: 910170 910171 910172 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
)oracle";

inline constexpr std::string_view k_manager_multi_bypass = R"oracle(
latency=[15,0] send_capacity=[15,0] recv_capacity=[47,0] structs=4 send=[0/0/0,-] recv=[15/15/15,-]
#1 process_nowait in=[8,3] out=[8,3] -> in=[8,3] out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  out0.c2: 0 0 0 0 0 0 0 0 | . .
  out1.c0: 0 0 0 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#2 process_nowait in=[8,3] out=[8,3] -> in=[8,3] out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 0 0 0 0 0 0 0 1 | . .
  out0.c1: 0 0 0 0 0 0 0 1001 | . .
  out0.c2: 0 0 0 0 0 0 0 2001 | . .
  out1.c0: 910010 910011 910012 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#3 process_nowait in=[8,0] out=[8,0] null-unused -> in=[8,0] out=[8,0] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 2 3 4 5 6 7 8 9 | . .
  out0.c1: 1002 1003 1004 1005 1006 1007 1008 1009 | . .
  out0.c2: 2002 2003 2004 2005 2006 2007 2008 2009 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#4 process_nowait in=[0,3] out=[0,3] null-unused -> in=[0,3] out=[0,3] returned=out missed=0 send=[0/0/0,-] recv=[15/15/15,-]
  out1.c0: 910020 910021 910022 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#5 process_nowait in=[8,3] out=[8,5] -> in=[8,3] out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 10 11 12 13 14 15 16 17 | . .
  out0.c1: 1010 1011 1012 1013 1014 1015 1016 1017 | . .
  out0.c2: 2010 2011 2012 2013 2014 2015 2016 2017 | . .
  out1.c0: 910020 910021 910022 . . | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#6 process_nowait in=[8,2] out=[8,2] in-place -> in=[8,2] out=[8,2] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  io0.c0: 18 19 20 21 22 23 24 25 | . .
  io0.c1: 1018 1019 1020 1021 1022 1023 1024 1025 | . .
  io0.c2: 2018 2019 2020 2021 2022 2023 2024 2025 | . .
  out1.c0: 910050 910051 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#7 push_data in=[8,3] -> in=[8,3] send=[0/0/0,-] recv=[15/15/15,-]
  settled: send=[0/0/0,-] recv=[23/23/23,-]
#8 push_data in=[0,3] null-unused -> in=[0,3] send=[0/0/0,-] recv=[23/23/23,-]
  settled: send=[0/0/0,-] recv=[23/23/23,-]
#9 pop_data out=[8,3] -> out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[15/15/15,-]
  out0.c0: 26 27 28 29 30 31 32 33 | . .
  out0.c1: 1026 1027 1028 1029 1030 1031 1032 1033 | . .
  out0.c2: 2026 2027 2028 2029 2030 2031 2032 2033 | . .
  out1.c0: 910070 910071 910072 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#10 pop_data out=[0,3] null-unused -> out=[0,3] returned=out missed=0 send=[0/0/0,-] recv=[15/15/15,-]
  out1.c0: 910070 910071 910072 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#11 pop_data out=[8,0] null-unused -> out=[8,0] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 34 35 36 37 38 39 40 41 | . .
  out0.c1: 1034 1035 1036 1037 1038 1039 1040 1041 | . .
  out0.c2: 2034 2035 2036 2037 2038 2039 2040 2041 | . .
  settled: send=[0/0/0,-] recv=[7/7/7,-]
#12 process_nowait in=[8,3] out=[40,5] -> in=[8,3] out=[0,0] returned=out missed=1 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 49 50 51 52 53 54 55 56 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 1049 1050 1051 1052 1053 1054 1055 1056 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c2: 2049 2050 2051 2052 2053 2054 2055 2056 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out1.c0: 0 0 0 0 0 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#13 process_nowait in=[8,3] out=[40,2] in-place -> in=[8,3] out=[0,0] returned=out missed=1 send=[0/0/0,-] recv=[0/0/0,-]
  io0.c0: 57 58 59 60 61 62 63 64 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  io0.c1: 1057 1058 1059 1060 1061 1062 1063 1064 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  io0.c2: 2057 2058 2059 2060 2061 2062 2063 2064 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out1.c0: 0 0 | . .
  settled: send=[0/0/0,-] recv=[8/8/8,-]
#14 pop_data out=[40,3] -> out=[0,0] returned=out missed=1 send=[0/0/0,-] recv=[0/0/0,-]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c2: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out1.c0: 0 0 0 | . .
  settled: send=[0/0/0,-] recv=[0/0/0,-]
#15 process_nowait in=[8,3] out=[8,3] -> in=[8,3] out=[0,0] returned=out missed=1 send=[0/0/0,-] recv=[0/0/0,-]
  out0.c0: 65 66 67 68 69 70 71 72 | . .
  out0.c1: 1065 1066 1067 1068 1069 1070 1071 1072 | . .
  out0.c2: 2065 2066 2067 2068 2069 2070 2071 2072 | . .
  out1.c0: 0 0 0 | . .
  settled: send=[0/0/0,-] recv=[8/8/8,-]
#16 reset send=[0/0/0,-] recv=[15/15/15,-]
#17 process_nowait in=[8,3] out=[8,3] -> in=[8,3] out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  out0.c2: 0 0 0 0 0 0 0 0 | . .
  out1.c0: 910150 910151 910152 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
#18 process_nowait in=[8,3] out=[8,3] -> in=[8,3] out=[8,3] returned=out missed=0 send=[0/0/0,-] recv=[7/7/7,-]
  out0.c0: 0 0 0 0 0 0 0 73 | . .
  out0.c1: 0 0 0 0 0 0 0 1073 | . .
  out0.c2: 0 0 0 0 0 0 0 2073 | . .
  out1.c0: 910170 910171 910172 | . .
  settled: send=[0/0/0,-] recv=[15/15/15,-]
)oracle";

inline constexpr std::string_view k_manager_mono_to_stereo_bypass = R"oracle(
latency=[15] send_capacity=[15] recv_capacity=[47] structs=4 send=[0] recv=[15/15]
#1 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0] recv=[15/15]
#2 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0] recv=[7/7]
  out0.c0: 0 0 0 0 0 0 0 1 | . .
  out0.c1: 0 0 0 0 0 0 0 1001 | . .
  settled: send=[0] recv=[15/15]
#3 process_nowait in=[13] out=[13] -> in=[13] out=[13] returned=out missed=0 send=[5] recv=[2/2]
  out0.c0: 2 3 4 5 6 7 8 9 10 11 12 13 14 | . .
  out0.c1: 1002 1003 1004 1005 1006 1007 1008 1009 1010 1011 1012 1013 1014 | . .
#4 process_nowait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[5] recv=[2/2]
  out0.c0: 30 31 32 33 34 35 36 37 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
#5 process_nowait in=[3] out=[13] -> in=[3] out=[0] returned=out missed=1 send=[0] recv=[0/0]
  out0.c0: 38 39 40 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
#6 process_nowait in=[8] out=[3] -> in=[8] out=[0] returned=out missed=1 send=[0] recv=[0/0]
  out0.c0: 41 42 43 | . .
  out0.c1: 0 0 0 | . .
  settled: send=[0] recv=[32/32]
#7 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0] recv=[2/2]
  out0.c0: 39 40 41 42 43 44 45 46 | . .
  out0.c1: 1039 1040 1041 1042 1043 1044 1045 1046 | . .
  settled: send=[0] recv=[10/10]
#8 process_nowait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0] recv=[2/2]
  out0.c0: 47 48 49 50 51 52 53 54 | . .
  out0.c1: 1047 1048 1049 1050 1051 1052 1053 1054 | . .
  settled: send=[0] recv=[10/10]
)oracle";

inline constexpr std::string_view k_manager_generator = R"oracle(
latency=[15] send_capacity=[0] recv_capacity=[47] structs=4 send=[-] recv=[15]
#1 push_data in=[4] -> in=[4] send=[-] recv=[15]
  settled: send=[-] recv=[15]
#2 pop_data out=[8] -> out=[8] returned=out missed=0 send=[-] recv=[7]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  settled: send=[-] recv=[15]
#3 pop_data out=[8] -> out=[8] returned=out missed=0 send=[-] recv=[7]
  out0.c0: 0 0 0 0 0 0 0 900010 | . .
  settled: send=[-] recv=[15]
#4 pop_data out=[3] -> out=[3] returned=out missed=0 send=[-] recv=[12]
  out0.c0: 900011 900012 900013 | . .
  settled: send=[-] recv=[12]
#5 process_nowait in=[4] out=[13] -> in=[4] out=[0] returned=out missed=1 send=[-] recv=[12]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[-] recv=[28]
#6 process_nowait in=[2] out=[8] -> in=[2] out=[8] returned=out missed=0 send=[-] recv=[7]
  out0.c0: 900051 900052 900053 900054 900055 900056 900057 900050 | . .
  settled: send=[-] recv=[15]
#7 pop_data out=[20] -> out=[0] returned=out missed=1 send=[-] recv=[15]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[-] recv=[31]
#8 pop_data out=[8] -> out=[8] returned=out missed=0 send=[-] recv=[3]
  out0.c0: 900065 900066 900067 900060 900061 900062 900063 900064 | . .
  settled: send=[-] recv=[11]
#9 reset send=[-] recv=[15]
#10 pop_data out=[8] -> out=[8] returned=out missed=0 send=[-] recv=[7]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  settled: send=[-] recv=[15]
#11 pop_data out=[8] -> out=[8] returned=out missed=0 send=[-] recv=[7]
  out0.c0: 0 0 0 0 0 0 0 900060 | . .
  settled: send=[-] recv=[15]
)oracle";

inline constexpr std::string_view k_manager_waiting_stems = R"oracle(
latency=[15] send_capacity=[15] recv_capacity=[47] structs=4 send=[0/0] recv=[15/15]
#1 process in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[15/15]
  out0.c0: 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 | . .
  settled: send=[0/0] recv=[15/15]
#2 process in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 send=[0/0] recv=[15/15]
  out0.c0: 0 0 0 0 0 0 0 1 | . .
  out0.c1: 0 0 0 0 0 0 0 1001 | . .
  settled: send=[0/0] recv=[15/15]
#3 process_wait in=[8] out=[8] -> in=[8] out=[8] returned=out missed=0 outcome=Done send=[0/0] recv=[15/15]
  out0.c0: 2 3 4 5 6 7 8 9 | . .
  out0.c1: 1002 1003 1004 1005 1006 1007 1008 1009 | . .
  settled: send=[0/0] recv=[15/15]
#4 process_wait in=[2] out=[2] in-place -> in=[2] out=[2] returned=out missed=0 outcome=Done send=[2/2] recv=[13/13]
  io0.c0: 10 11 | . .
  io0.c1: 1010 1011 | . .
  settled: send=[2/2] recv=[13/13]
#5 process_nowait in=[13] out=[13] -> in=[13] out=[13] returned=out missed=0 send=[7/7] recv=[8/8]
  out0.c0: 12 13 14 15 16 17 18 19 20 21 22 23 24 | . .
  out0.c1: 1012 1013 1014 1015 1016 1017 1018 1019 1020 1021 1022 1023 1024 | . .
  settled: send=[7/7] recv=[8/8]
#6 push_data in=[8] -> in=[8] send=[7/7] recv=[8/8]
  settled: send=[7/7] recv=[16/16]
#7 pop_data_until out=[8] -> out=[8] returned=out missed=0 send=[7/7] recv=[8/8]
  out0.c0: 25 26 27 28 29 30 31 32 | . .
  out0.c1: 1025 1026 1027 1028 1029 1030 1031 1032 | . .
  settled: send=[7/7] recv=[8/8]
#8 push_data in=[8] -> in=[8] send=[7/7] recv=[8/8]
  settled: send=[7/7] recv=[16/16]
#9 pop_data_wait out=[8] -> out=[8] returned=out missed=0 outcome=Done send=[7/7] recv=[8/8]
  out0.c0: 33 34 35 36 37 38 39 40 | . .
  out0.c1: 1033 1034 1035 1036 1037 1038 1039 1040 | . .
  settled: send=[7/7] recv=[8/8]
#10 pop_data out=[3] -> out=[3] returned=out missed=0 send=[7/7] recv=[5/5]
  out0.c0: 41 42 43 | . .
  out0.c1: 1041 1042 1043 | . .
  settled: send=[7/7] recv=[5/5]
#11 process_wait in=[8] out=[40] -> in=[8] out=[0] returned=out missed=1 outcome=Done send=[7/7] recv=[13/13]
  out0.c0: 56 57 58 59 60 61 62 63 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 1056 1057 1058 1059 1060 1061 1062 1063 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[7/7] recv=[13/13]
#12 process in=[8] out=[40] in-place -> in=[8] out=[0] returned=out missed=1 send=[7/7] recv=[0/0]
  io0.c0: 64 65 66 67 68 69 70 71 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  io0.c1: 1064 1065 1066 1067 1068 1069 1070 1071 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[7/7] recv=[0/0]
#13 pop_data_wait out=[40] -> out=[0] returned=out missed=1 outcome=Done send=[7/7] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[7/7] recv=[0/0]
#14 pop_data_until out=[40] -> out=[0] returned=out missed=1 send=[7/7] recv=[0/0]
  out0.c0: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  out0.c1: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 | . .
  settled: send=[7/7] recv=[0/0]
#15 process_wait in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 outcome=Done send=[7/7] recv=[0/0]
  out0.c0: 72 73 74 75 76 77 78 79 | . .
  out0.c1: 1072 1073 1074 1075 1076 1077 1078 1079 | . .
  settled: send=[7/7] recv=[0/0]
#16 process in=[8] out=[8] -> in=[8] out=[0] returned=out missed=1 send=[7/7] recv=[0/0]
  out0.c0: 80 81 82 83 84 85 86 87 | . .
  out0.c1: 1080 1081 1082 1083 1084 1085 1086 1087 | . .
  settled: send=[7/7] recv=[0/0]
)oracle";

}  // namespace anira_test::oracle

#endif  // ANIRA_TEST_COPY_PATH_ORACLE_GOLDEN_H
