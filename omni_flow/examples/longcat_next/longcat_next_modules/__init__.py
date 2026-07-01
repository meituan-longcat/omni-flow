# longcat_next 多模 sampler / processor 模块（从 nmm_infer/modules 复制并改造）

from omni_flow.utils.logging import getLogger

logger = getLogger("longcat_next_modules")

# loguru 兼容：补一个 .trace 方法，映射到 debug
if not hasattr(logger, "trace"):
    logger.trace = logger.debug  # type: ignore[attr-defined]
