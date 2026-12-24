# Source before starting Python: use the CUDA toolchain's C++ runtime when present.
# MTOS's system libstdc++ lacks the GLIBCXX_3.4.30 needed by Mooncake.
_OMNI_NATIVE_LIB="${OMNI_FLOW_NATIVE_LIBSTDCXX:-}"
if [[ -z "${_OMNI_NATIVE_LIB}" ]]; then
    for _candidate in /usr/local/cuda/nsight-compute-*/host/*/libstdc++.so.6 /usr/local/cuda/nsight-systems-*/host*/libstdc++.so.6; do
        if [[ -f "${_candidate}" ]]; then
            _OMNI_NATIVE_LIB="${_candidate}"
            break
        fi
    done
fi
if [[ -n "${_OMNI_NATIVE_LIB}" && -f "${_OMNI_NATIVE_LIB}" ]]; then
    case ":${LD_PRELOAD:-}:" in
        *":${_OMNI_NATIVE_LIB}:"*) ;;
        *) export LD_PRELOAD="${_OMNI_NATIVE_LIB}${LD_PRELOAD:+:${LD_PRELOAD}}" ;;
    esac
    export OMNI_FLOW_MM_NATIVE_LIBSTDCXX_PRELOAD="${_OMNI_NATIVE_LIB}"
fi
