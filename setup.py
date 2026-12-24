"""
Setup configuration for omni-flow project.
"""
from setuptools import find_namespace_packages, setup


# The required Rust runtime is installed by docker/install.sh after the editable Python package is
# available. Do not invoke maturin here: pip imports setup.py in an isolated
# build environment merely to obtain editable-build metadata, where the target
# virtual environment's pip/maturin are intentionally unavailable.


setup(
    name='omni-flow',
    version='0.1.0',
    description='omni-flow: A unified framework for multi-modal LLM serving',
    author='Meituan',
    packages=['omni_flow'] + [
        f'omni_flow.{name}' for name in find_namespace_packages(
            where='omni_flow', exclude=['utils.native_sdk', 'utils.native_sdk.*', 'data_flow.client.native', 'data_flow.client.native.*', 'data_flow.client.rust', 'data_flow.client.rust.*', 'data_flow.src', 'data_flow.src.*', 'data_flow.examples', 'data_flow.examples.*', 'compute_flow.encoder.native', 'compute_flow.encoder.native.*', 'compute_flow.diffusion.native', 'compute_flow.diffusion.native.*', 'compute_flow.llm.native.bindings', 'compute_flow.llm.native.bindings.*', 'compute_flow.llm.backends.sglang.native', 'compute_flow.llm.backends.sglang.native.*', 'control_flow.bindings', 'control_flow.bindings.*', 'control_flow.src', 'control_flow.src.*', 'control_flow.core', 'control_flow.core.*', 'examples.native_bundle', 'examples.native_bundle.*', 'utils.redis_management.src', 'utils.redis_management.src.*', 'utils.redis_management.examples', 'utils.redis_management.tests', 'utils.client.native', 'utils.client.native.*', 'utils.client.bindings', 'utils.client.bindings.*', 'utils.native_runtime.src', 'utils.native_runtime.src.*', 'utils.native_runtime.examples', 'utils.native_runtime.scripts', 'utils.native_runtime.docs', 'rust', 'rust.*', 'control_flow_rust', 'control_flow_rust.*', 'control_flow.native.src', 'control_flow.native.target', 'control_flow.native.target.*', 'compute_flow.entry.preprocess.native.src', 'compute_flow.entry.preprocess.native.target', 'compute_flow.entry.preprocess.native.target.*', 'data_flow.native.src', 'data_flow.native.target', 'data_flow.native.target.*']
        )
    ],
    package_data={'omni_flow.utils.redis_management': ['*.sh', 'README.md']},
    python_requires='>=3.10',
    install_requires=[
        # The shared environment also runs example CI and repository tests.
        'pytest>=9.1.1',
        'pytest-asyncio>=1.4.0',
        'click>=8.2.1',
        'pyyaml>=6.0.2',
        'pydantic>=2.11.7',
        'redis>=7.4.0',
        # 'redis-server',
        'pyzmq>=27.0.1',
        # Match SGLang's Mooncake version, using the CUDA 12 distribution.
        'mooncake-transfer-engine==0.3.14',
        'msgpack>=1.1.2',
        'orjson>=3.11.1,<4',
        # Triton r23.02's embedded Python backend requires the NumPy 1.x ABI.
        'numpy==1.26.4',
        # Arrow 26 requires NumPy 2 at import time despite omitting the bound
        # from its wheel metadata. Keep all non-Docker installs compatible too.
        'pyarrow>=21,<26',
        'imageio>=2.37.3',
        # Portable ffmpeg for video CI on hosts without the system executable.
        'imageio-ffmpeg>=0.6.0,<0.7',
        'tqdm>=4.67.1',
        'diffusers>=0.38.0',
        'addict>=2.4.0',
        'cache_dit>=1.3.7',
        'av>=17.0.1',
        # Lance preprocessing imports Decord when initializing its encoders.
        'decord>=0.6.0',
        # Qwen multimodal processors use these image/video loading helpers.
        'qwen-vl-utils>=0.0.14,<0.1',
        'opencv-python-headless>=4.10,<4.12',
        'trimesh>=4.12.2',
        'fastapi>=0.116.1',
        'uvicorn>=0.35.0',
        # Uvicorn's base wheel does not include an ASGI WebSocket protocol
        # implementation; the WebUI realtime same-origin bridge requires one.
        'websockets>=15.0.1',
        'aiohttp>=3.12.15',
        'python-multipart>=0.0.20',
        # Transformers imports its audio backend while SGLang registers
        # multimodal processors. Keep librosa new enough for NumPy 2.x and its
        # lazy-loader dependency complete in ASR deployments.
        'librosa>=0.11.0',
        'lazy-loader>=0.4',
        'soxr>=0.3.2',
        'soundfile>=0.13.1',
        # Realtime Qwen uses TEN VAD first and Silero as a portable fallback.
        # Both are imported lazily, so native-duplex models do not initialize
        # either detector. TEN's PyPI wheel has no Torch/NumPy dependency pins.
        'ten-vad>=1.0.6.8',
        # Qwen config uses Silero's ONNX path; declare its runtime instead of
        # relying on an unrelated model environment to have installed it.
        'silero-vad[onnx-cpu]>=6.0.0',
        'gradio>=6.9.0',
        # Shared configuration, audio processing and diagnostics used by examples.
        'hydra-core>=1.3.8,<1.4',
        'omegaconf==2.3.0',
        'hyperpyyaml',
        'kaldiio',
        'einops',
        # qwen-tts is installed without dependency resolution to preserve the
        # SGLang Transformers version; its actual accelerator helper is shared.
        'accelerate==1.12.0',
        'onnx',
        'onnxruntime>=1.29.0',
        'numba',
        'joblib',
        'pooch',
        'scikit-learn',
        'sox',
        'flatbuffers',
        'argbind>=0.3.7',
        'pyloudnorm',
        'importlib-resources',
        'scipy',
        'julius',
        'ffmpy',
        'ipython',
        'rich',
        'matplotlib',
        'pystoi',
        'torch-stoi',
        'flatten-dict',
        'markdown2',
        'randomname',
        # TensorBoard 2.14 uses NumPy APIs removed in NumPy 2.x.
        'tensorboard>=2.18',
        # The server and clients use the same NumPy 1.x Python environment.
        # Install the official Triton client and Meituan Octo RPC client in
        # docker/install.sh so their installation options remain explicit.
        'grpcio>=1.63.0',
        'protobuf>=6.33.5,<7',
        'python-rapidjson>=1.23'
    ],
    entry_points={
        'console_scripts': [
            'omni-flow=omni_flow.deploy.launch.cli:main',
        ],
    },
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Developers',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
    ],
)
