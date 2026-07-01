"""
Setup configuration for omni-flow project.
"""
from setuptools import setup, find_packages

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
        'numpy>=2.4.6',
        'imageio>=2.37.3',
        'tqdm>=4.67.1',
        'diffusers>=0.38.0',
        'addict>=2.4.0',
        'cache_dit>=1.3.7',
        'av>=17.0.1',
        'opencv-python-headless>=4.13.0',
        'trimesh>=4.12.2',
        'fastapi>=0.116.1',
        'uvicorn>=0.35.0',
        'aiohttp>=3.12.15',
        'python-multipart>=0.0.20',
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
