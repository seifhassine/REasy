import glob
import os
from setuptools import setup, Extension


compile_args = ['/O2'] if os.name == 'nt' else ['-O3']
ext_modules = []
for module_name in ('fast_pakresolve', 'fast_path_search', 'fast_string_scan', 'fastmesh', 'fastsdftex',
                    'fastkey'):
    source_path = f'native/{module_name}.c'
    if os.path.exists(source_path):
        ext_modules.append(
            Extension(
                module_name,
                sources=[source_path],
                extra_compile_args=compile_args,
                py_limited_api=module_name == 'fastsdftex',
            )
        )

if os.name == 'nt':
    ext_modules.append(Extension('fastaudio', sources=['native/fastaudio.c'], extra_compile_args=['/O2']))
    ext_modules.append(
        Extension(
            'fastwem',
            sources=['native/fastwem.c', *sorted(glob.glob('native/third_party/opus/*/*.c'))],
            include_dirs=[f'native/third_party/opus/{name}' for name in ('include', 'celt', 'silk')],
            define_macros=[('OPUS_BUILD', None), ('USE_ALLOCA', None), ('HAVE_LRINT', None), ('HAVE_LRINTF', None)],
            extra_compile_args=['/O2'],
        )
    )
    ext_modules.append(
        Extension(
            'fastmatpreview',
            sources=['native/fastmatpreview.cpp'],
            extra_compile_args=['/O2', '/EHsc', '/std:c++17'],
            libraries=['d3d12', 'dxgi', 'dxguid'],
            py_limited_api=True,
        )
    )
    ext_modules.append(
        Extension(
            'fastdxil',
            sources=['native/fastdxil.cpp'],
            extra_compile_args=['/O2', '/EHsc', '/std:c++17'],
            py_limited_api=True,
        )
    )
    ext_modules.append(
        Extension(
            'fastdxiltext',
            sources=['native/fastdxiltext.cpp'],
            extra_compile_args=['/O2', '/EHsc', '/std:c++17'],
        )
    )
    ext_modules.append(
        Extension(
            'fastsurface',
            sources=['native/fastsurface.cpp'],
            extra_compile_args=['/O2', '/EHsc', '/std:c++17'],
        )
    )
    ext_modules.append(
        Extension(
            'fastgraph',
            sources=['native/fastgraph.cpp'],
            extra_compile_args=['/O2', '/EHsc', '/std:c++17'],
        )
    )
    ext_modules.append(
        Extension(
            'fastjcns',
            sources=['native/fastjcns.cpp'],
            extra_compile_args=['/O2', '/EHsc', '/std:c++17'],
        )
    )
    ext_modules.append(
        Extension(
            'fastefx',
            sources=['native/fastefx.cpp'],
            extra_compile_args=['/O2', '/EHsc', '/std:c++17'],
        )
    )
    ext_modules.append(
        Extension(
            'fastparticles',
            sources=['native/fastparticles.cpp'],
            extra_compile_args=['/O2', '/EHsc', '/std:c++17'],
        )
    )
    harfbuzz = 'native/third_party/harfbuzz/src'
    ext_modules.append(
        Extension(
            'fastglyph',
            sources=['native/fastglyph.cpp', *sorted(f'{harfbuzz}/{name}' for name in os.listdir(harfbuzz)
                                                     if name.endswith('.cc')), f'{harfbuzz}/hb-ucdn/ucdn.c'],
            include_dirs=[harfbuzz, f'{harfbuzz}/hb-ucdn'],
            define_macros=[('HAVE_OT', '1'), ('HAVE_UCDN', '1'), ('HAVE_FALLBACK', '1')],
            extra_compile_args=['/O2', '/EHsc', '/std:c++17'],
        )
    )
    ext_modules.append(
        Extension(
            'fasttexenc',
            sources=['native/fasttexenc.cpp', 'native/third_party/bc7e/basisu_bc7e_scalar.cpp',
                     'native/third_party/rgbcx/rgbcx.cpp'],
            extra_compile_args=['/O2', '/EHsc', '/std:c++17'],
        )
    )

setup(name='reasy-native', version='0.1.0', ext_modules=ext_modules)
