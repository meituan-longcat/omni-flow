# Source from Bash. Build-only CPU budget, never runtime thread settings.
_omni_detect_build_jobs() {
    local jobs path controllers relative quota period limit
    jobs=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
    # Old coreutils nproc does not account for quotas. Check both cgroup layouts,
    # including visible parents and containers whose mount already starts at leaf.
    while IFS=: read -r _ controllers relative; do
        case ",$controllers," in
            ,,) path="/sys/fs/cgroup$relative" ;;
            *,cpu,*) path="/sys/fs/cgroup/cpu$relative" ;;
            *) continue ;;
        esac
        while [[ "$path" == /sys/fs/cgroup* ]]; do
            quota= period=
            if [[ -r "$path/cpu.max" ]]; then
                read -r quota period < "$path/cpu.max"
            elif [[ -r "$path/cpu.cfs_quota_us" ]]; then
                read -r quota < "$path/cpu.cfs_quota_us"
                read -r period < "$path/cpu.cfs_period_us"
            fi
            if [[ "$quota" =~ ^[0-9]+$ && "$period" =~ ^[1-9][0-9]*$ ]]; then
                limit=$(( (quota + period - 1) / period ))
                if (( limit > 0 && limit < jobs )); then jobs=$limit; fi
            fi
            path=${path%/*}
        done
    done < /proc/self/cgroup
    printf '%s\n' "$jobs"
}
export OMNI_FLOW_BUILD_JOBS="${OMNI_FLOW_BUILD_JOBS:-$(_omni_detect_build_jobs)}"
if [[ ! "$OMNI_FLOW_BUILD_JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo 'OMNI_FLOW_BUILD_JOBS must be a positive integer' >&2
    return 2
fi
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-$OMNI_FLOW_BUILD_JOBS}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$OMNI_FLOW_BUILD_JOBS}"
export MAX_JOBS="${MAX_JOBS:-$OMNI_FLOW_BUILD_JOBS}"
unset -f _omni_detect_build_jobs
