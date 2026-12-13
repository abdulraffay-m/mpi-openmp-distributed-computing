#!/bin/sh
#
# Runs every experiment and writes
#   results/<experiment>.log   full output of every run
#   results/summary.txt        best (minimum) time of the REPS runs of each configuration
#
# Usage:   ./run.sh [q1|q2|q3|all]          (default: all)
# Options (environment variables):
#   REPS=5      repetitions of every timed run (best of five)
#   CORES=n     cores per node for the OpenMP / hybrid runs (default: all cores seen)
#   METHOD=allreduce|ring   all-reduce used by task3_3 (pick the faster one from task3_2)
#
# Plain POSIX sh (the cluster image has no bash). Works with MPICH and Open MPI.
# Nodes: a file "hosts" next to this script (one node per line), otherwise the
# MPICH default hostfile $HYDRA_HOST_FILE of the Docker cluster, otherwise this machine.

set -u
cd "$(dirname "$0")"
WHAT=${1:-all}
REPS=${REPS:-5}
CORES=${CORES:-$(nproc 2>/dev/null || grep -c ^processor /proc/cpuinfo)}
METHOD=${METHOD:-allreduce}

HOSTS=""
if [ -f hosts ]; then HOSTS=hosts; elif [ -n "${HYDRA_HOST_FILE:-}" ] && [ -s "$HYDRA_HOST_FILE" ]; then HOSTS=$HYDRA_HOST_FILE; fi
NODES=1
[ -n "$HOSTS" ] && NODES=$(grep -cv '^[[:space:]]*$' "$HOSTS")

# MPI : MPI only, 1 thread per process (ranks placed round-robin over the nodes)
# HYB : hybrid, 1 process per node with CORES threads each
# OMP : OpenMP only, 1 process with CORES threads on one node
if mpirun --version 2>&1 | grep -q "Open MPI"; then
    R=""; [ "$(id -u)" = "0" ] && R="--allow-run-as-root"
    H=""; [ -n "$HOSTS" ] && H="--hostfile $HOSTS"
    MPI="mpirun $R $H --oversubscribe -x OMP_NUM_THREADS=1"
    HYB="mpirun $R $H --map-by ppr:1:node --bind-to none -x OMP_NUM_THREADS=$CORES"
    OMP="mpirun $R --bind-to none -x OMP_NUM_THREADS=$CORES"
else
    H=""; [ -n "$HOSTS" ] && H="-f $HOSTS"
    MPI="mpirun $H -genv OMP_NUM_THREADS 1"
    HYB="mpirun $H -ppn 1 -genv OMP_NUM_THREADS $CORES"
    OMP="mpirun -hosts localhost -genv OMP_NUM_THREADS $CORES"
fi

mkdir -p results
make -s all || exit 1
echo "nodes = $NODES, cores per node = $CORES, repetitions = $REPS"

# run <log name> <repetitions> <command...>
run() {
    name=$1; reps=$2; shift 2
    echo ">> $name : $*"
    for i in $(seq "$reps"); do
        echo "### run $i : $*"
        "$@"
    done >> "results/$name.log" 2>&1
}

q1() {
    rm -f results/q1_*.log
    run q1_task1_1_N8 1 env OMP_NUM_THREADS=1 bin/task1_1 8
    for N in 1000 2000 4000; do run q1_task1_1_N$N "$REPS" env OMP_NUM_THREADS=$CORES bin/task1_1 $N; done
    for t in 2 3 4; do
        for p in 1 2 3; do run q1_small_test_task1_$t 1 $MPI -n $p bin/task1_$t 8; done
        for N in 2000 4000; do
            for p in 1 2 4 8; do run q1_task1_${t}_N$N "$REPS" $MPI -n $p bin/task1_$t $N; done
        done
    done
    run q1_task1_4_hybrid_N4000 "$REPS" $HYB -n $NODES bin/task1_4 4000
}

q2() {
    rm -f results/q2_*.log
    run q2_task2_1_n100000 1 env OMP_NUM_THREADS=$CORES bin/task2_1 100000
    th=1
    while :; do
        [ $th -gt $CORES ] && th=$CORES
        run q2_task2_1_n1000000 "$REPS" env OMP_NUM_THREADS=$th bin/task2_1 1000000
        [ $th -eq $CORES ] && break
        th=$((th * 2))
    done
    for t in 2 3 4; do run q2_check_task2_$t 1 $MPI -n 3 bin/task2_$t 100000; done
    for p in 1 2 4 8; do run q2_task2_2 "$REPS" $MPI -n $p bin/task2_2 1000000; done
    for p in 1 2 4 8; do run q2_task2_3 "$REPS" $MPI -n $p bin/task2_3 1000000; done
    for p in 4 8;     do run q2_task2_4 "$REPS" $MPI -n $p bin/task2_4 1000000; done
    run q2_task2_4_hybrid "$REPS" $HYB -n $NODES bin/task2_4 1000000
}

q3() {
    rm -f results/q3_*.log
    for p in 1 2 3 4; do run q3_check_task3_1_m512 1 $MPI -n $p bin/task3_1 512; done
    for p in 1 2 4 8; do run q3_task3_1_m1024 "$REPS" $MPI -n $p bin/task3_1 1024; done
    for p in 2 3 4 8; do run q3_task3_2 1 $MPI -n $p bin/task3_2 512; done
    for p in 1 2 4 8; do run q3_task3_3 "$REPS" $MPI -n $p bin/task3_3 1024 $METHOD; done
    run q3_task3_3 "$REPS" $OMP -n 1 bin/task3_3 1024 $METHOD
    run q3_task3_3 "$REPS" $HYB -n $NODES bin/task3_3 1024 $METHOD
}

case $WHAT in
    q1) q1 ;;
    q2) q2 ;;
    q3) q3 ;;
    all) q1; q2; q3 ;;
    *) echo "usage: $0 [q1|q2|q3|all]"; exit 1 ;;
esac

# best of the repetitions: same RESULT line (without times) -> smallest time
cat results/*.log | awk '
/^RESULT/ && /time=/ {
    key = ""; t = ""
    for (i = 2; i <= NF; i++) {
        split($i, kv, "=")
        if (kv[1] == "time") t = kv[2]
        else if (kv[1] != "per_step") key = key " " $i
    }
    if (!(key in best) || t + 0 < best[key] + 0) best[key] = t
}
/^RESULT/ && /bench=/ { bench[$0] = 1 }
END {
    for (k in best) printf "%-90s best_time=%s\n", k, best[k]
    for (b in bench) print b
}' | sort > results/summary.txt

echo "done - see results/summary.txt and results/*.log"
