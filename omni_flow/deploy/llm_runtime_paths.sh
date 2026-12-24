# Source with _PROJ_ROOT pointing to this checkout. Keep startup engine choice
# explicit and consistent with compute_flow.llm.engine.
_omni_flow_engine="${OMNI_FLOW_LLM_ENGINE-sglang}"
_omni_flow_engine="${_omni_flow_engine,,}"
_omni_flow_engine="${_omni_flow_engine#"${_omni_flow_engine%%[![:space:]]*}"}"
_omni_flow_engine="${_omni_flow_engine%"${_omni_flow_engine##*[![:space:]]}"}"
case "${_omni_flow_engine}" in
    sglang)
        _OMNI_FLOW_RUNTIME_PY_PATHS=("${_PROJ_ROOT}/sglang/python")
        if [[ -n "${OMNI_FLOW_SGLANG_LAUNCHER:-}" ]]; then
            export OMNI_FLOW_LLM_PYTHON="${OMNI_FLOW_SGLANG_LAUNCHER}"
        fi
        if [[ -n "${OMNI_FLOW_SGLANG_PYTHONPATH:-}" ]]; then
            export OMNI_FLOW_LLM_PYTHONPATH="${OMNI_FLOW_SGLANG_PYTHONPATH}"
        elif [[ -n "${OMNI_FLOW_SGLANG_LAUNCHER:-}" ]]; then
            unset OMNI_FLOW_LLM_PYTHONPATH
        fi
        ;;
    *)
        echo "OMNI_FLOW_LLM_ENGINE must be sglang" >&2
        return 1
        ;;
esac
if [[ "${OMNI_FLOW_USE_FLUENTLLM:-0}" == "1" ]]; then
    if [[ "${_omni_flow_engine}" != "sglang" ]]; then
        echo "FluentLLM startup requires sglang" >&2
        return 1
    fi
    _OMNI_FLOW_RUNTIME_PY_PATHS+=("${_PROJ_ROOT}/fluentllm/python")
fi
