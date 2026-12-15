#!/usr/bin/env bash
# DIAG (diag/android-test-abi only): find the test_abi case after which the adb shell
# goes away on the emulator, and the mechanism. Each pass runs test_abi with every
# case so far found deadly excluded; a pass that ends without TANH_EXIT names its
# last "[ RUN ]" as the next culprit.
set -u
DEV=/data/local/tmp/anira
B=build/ci/android-emulator

adb shell "rm -rf $DEV && mkdir -p $DEV"
p=$(find "$B/test" -name test_abi -type f | head -1)
adb push "$p" "$DEV/test_abi"
adb shell "chmod 755 $DEV/test_abi"
printf '%s\n' "$EXTRA_PUSH_PATHS" | while IFS= read -r path; do
  [ -n "$path" ] || continue
  if [ -e "$path" ]; then adb push "$path" "$DEV/" > /dev/null; else echo "skipping missing $path"; fi
done

echo "::group::device facts"
adb shell 'nproc; head -3 /proc/meminfo; id; ulimit -a; cat /proc/sys/vm/overcommit_memory; cat /proc/uptime'
adb shell 'ps -A -o PID,PPID,PGID,USER,NAME | grep -E "adbd|lmkd"; cat /proc/$(pidof adbd)/oom_score_adj'
echo "::endgroup::"
adb shell "cd $DEV && LD_LIBRARY_PATH=$DEV ./test_abi --gtest_list_tests" | grep -c '^  ' | sed 's/^/test_abi cases: /'

adb logcat -c || true
EXCL=""
CULPRITS=()
for pass in 1 2 3 4 5 6 7 8; do
  FILTER="*"
  [ -n "$EXCL" ] && FILTER="*-$EXCL"
  echo "=== pass $pass $(date +%T) filter=$FILTER"
  # a 1 s memory/thread sampler for the run
  adb shell 'while :; do s="$(date +%T) $(grep MemAvailable /proc/meminfo | tr -s " ")"; for q in $(pidof test_abi); do s="$s pid=$q $(grep -E "^(VmRSS|Threads)" /proc/$q/status | tr -s " \t" " " | tr "\n" " ") adj=$(cat /proc/$q/oom_score_adj)"; done; echo "$s"; sleep 1; done' > "/tmp/mem_$pass.txt" 2>&1 &
  SAMPLER=$!
  start=$(date +%s)
  adb shell "cd $DEV && LD_LIBRARY_PATH=$DEV ./test_abi --gtest_print_time=1 --gtest_filter='$FILTER'; echo TANH_EXIT=\$?" 2>&1 | tee "/tmp/abi_$pass.txt"
  rc=${PIPESTATUS[0]}
  echo "=== pass $pass: adb rc=$rc after $(($(date +%s) - start)) s at $(date +%T)"
  kill "$SAMPLER" 2> /dev/null
  echo "--- sampler, last 40 s:"
  tail -40 "/tmp/mem_$pass.txt"
  echo "--- device after the pass:"
  adb shell 'echo device-alive; cat /proc/uptime; ps -A -o PID,PPID,PGID,USER,NAME | grep -E "test_abi|adbd|system_server"' 2>&1
  if grep -q 'TANH_EXIT=' "/tmp/abi_$pass.txt"; then
    grep 'TANH_EXIT=' "/tmp/abi_$pass.txt"
    break
  fi
  last=$(grep '^\[ RUN      \]' "/tmp/abi_$pass.txt" | tail -1 | sed 's/^\[ RUN      \] //' | tr -d '\r')
  echo "=== pass $pass: the shell went away in: $last"
  CULPRITS+=("$last")
  echo "::group::logcat after pass $pass (filtered)"
  adb logcat -d -v threadtime -b main,system,crash,events,kernel 2>&1 \
    | grep -iE "lowmem|lmkd|oom|kill|test_abi|signal|fatal|tombstone|crash_dump|DEBUG|adbd|Abort|watchdog|died|reaper|anira" | tail -300
  echo "::endgroup::"
  adb logcat -c || true
  EXCL="${EXCL:+$EXCL:}$last"
done

echo "=== culprits: ${CULPRITS[*]:-none}"
# Each culprit alone, then in a session of its own (a process-group kill spares the shell).
for c in "${CULPRITS[@]}"; do
  echo "=== alone: $c"
  adb shell "cd $DEV && LD_LIBRARY_PATH=$DEV ./test_abi --gtest_print_time=1 --gtest_filter='$c'; echo TANH_EXIT=\$?" 2>&1 | tail -40
  echo "=== alone under setsid: $c"
  adb shell "cd $DEV && LD_LIBRARY_PATH=$DEV setsid ./test_abi --gtest_print_time=1 --gtest_filter='$c' > $DEV/setsid.txt 2>&1; echo SETSID_EXIT=\$?; sleep 25; tail -40 $DEV/setsid.txt" 2>&1
  echo "::group::logcat after the solo runs of $c"
  adb logcat -d -v threadtime -b main,system,crash,events,kernel 2>&1 | tail -200
  echo "::endgroup::"
  adb logcat -c || true
done

echo "::group::dmesg (adb root)"
adb root > /dev/null 2>&1 || true
sleep 3
adb wait-for-device
adb shell dmesg 2>&1 | tail -200
echo "::endgroup::"
exit 1
