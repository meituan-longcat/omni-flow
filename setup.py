"""
Setup configuration for omni-flow project.
"""
from setuptools import find_packages, setup


# Rust ZMQ is installed by install.sh after the editable Python package is
# available. Do not invoke maturin here: pip imports setup.py in an isolated
# build environment merely to obtain editable-build metadata, where the target
# virtual environment's pip/maturin are intentionally unavailable.


setup(
    name='omni-flow',
    version='0.1.0',
    description='omni-flow: A unified framework for multi-modal LLM serving',
    author='Meituan',
    packages=find_packages(),
    python_requires='>=3.10',
    install_requires=[
        'click>=8.2.1',
        'pyyaml>=6.0.2',
        'pydantic>=2.11.7',
        'ray>=2.55.1',
        'redis>=7.4.0',
        # 'redis-server',
        'pyzmq>=27.0.1',
        'msgpack>=1.1.2',
        'orjson>=3.11.1,<4',
        'numpy>=2.4.6',
        'imageio>=2.37.3',
        'tqdm>=4.67.1',
        'diffusers>=0.38.0',
        'addict>=2.4.0',
        'cache_dit>=1.3.7',
        'av>=17.0.1',
        # Qwen multimodal processors use these image/video loading helpers.
        'qwen-vl-utils==0.0.11',
        'opencv-python-headless>=4.13.0',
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
        #mt_tritonclient[grpc,whale]==1.0.2
    ],
    entry_points={
        'console_scripts': [
            'omni-flow=omni_flow.cli.cli:main',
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
