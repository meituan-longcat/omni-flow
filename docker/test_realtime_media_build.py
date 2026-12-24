"""Exercise the production build driver across dependency-prefix changes."""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess


def test_reused_build_directory_selects_current_dependency(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    driver = source / 'build.sh'
    shutil.copyfile(Path(__file__).resolve().parents[1] /
                    'omni_flow/deploy/realtime_media/numerics/build.sh', driver)
    (source / 'CMakeLists.txt').write_text('''
cmake_minimum_required(VERSION 3.18)
project(dependency_reselection LANGUAGES CXX)
find_package(Torch REQUIRED)
find_package(Protobuf CONFIG REQUIRED)
add_library(probe SHARED probe.cpp)
target_compile_definitions(probe PRIVATE TORCH_MARKER=${TORCH_MARKER} PROTO_MARKER=${PROTO_MARKER})
install(TARGETS probe LIBRARY DESTINATION lib)
''')
    (source / 'probe.cpp').write_text(
        'extern "C" int selected_dependency() { return TORCH_MARKER * 10 + PROTO_MARKER; }\n')
    env = dict(os.environ,
               OMNI_FLOW_REALTIME_MEDIA_BUILD_DIR=str(tmp_path / 'build'),
               OMNI_FLOW_ONNXRUNTIME_INCLUDE_DIR=str(tmp_path),
               OMNI_FLOW_TEN_VAD_INCLUDE_DIR=str(tmp_path),
               OMNI_FLOW_CXX11_ABI='1')
    for index in (1, 2):
        prefix = tmp_path / f'env{index}'
        for package, variable in [('Torch', 'TORCH_MARKER'), ('Protobuf', 'PROTO_MARKER')]:
            config = prefix / 'lib/cmake' / package
            config.mkdir(parents=True)
            (config / f'{package}Config.cmake').write_text(f'set({variable} {index})\n')
        install = tmp_path / f'install{index}'
        env.update(OMNI_FLOW_TORCH_PREFIX=str(prefix), CMAKE_PREFIX_PATH=str(prefix),
                   OMNI_FLOW_REALTIME_MEDIA_INSTALL_DIR=str(install))
        subprocess.run(['bash', str(driver)], env=env, check=True, capture_output=True, text=True)
        library = ctypes.CDLL(str(install / 'lib/libprobe.so'))
        assert library.selected_dependency() == index * 11
        cache = (tmp_path / 'build/CMakeCache.txt').read_text()
        assert f'Torch_DIR:PATH={prefix}/lib/cmake/Torch' in cache
        assert f'Protobuf_DIR:PATH={prefix}/lib/cmake/Protobuf' in cache
