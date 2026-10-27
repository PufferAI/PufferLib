#!/bin/sh
# Runs a heavy command (nvcc, a recorder, a parity or GPU test run) in its own memory-capped
# user cgroup at low CPU priority: past the cap the kernel kills the command, not the machine.
# nvcc of the device test needs more than 20 GB in ptxas, and uncapped builds next to the
# recorder fleet froze the PC once.
#
#   ISAAC_MEM=24G ocean/isaac/capped.sh nvcc ...      (default cap 8G)
exec systemd-run --user --scope --quiet -p MemoryMax="${ISAAC_MEM:-8G}" -p MemorySwapMax=0 \
    -p CPUWeight=20 nice -n 10 "$@"
