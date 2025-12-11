set -euo pipefail

# inside container
cd /workspace/TensorRT/python

rm -rf build/

STANDALONE=1 CUDA=cuda-11.8 ./build.sh

# Take the extra shared libs we need from the published version of tensorrt. These are included in the published
# version but don't seem to get copied over by the build script nvidia gives us. Do it manually.
#
# We download the 3.10 wheel because that's the only version that exists for 8.5.2.2. This is o.k. because we're
# not taking anything that is built against python 3.11.
mkdir /wheelhouse && \
pip download \
    --no-deps \
    --python-version 310 \
    --implementation cp \
    --abi none \
    --platform manylinux_2_17_x86_64 \
    --only-binary=:all: \
    --dest /wheelhouse \
    tensorrt==8.5.2.2 && \
unzip /wheelhouse/tensorrt-8.5.2.2-cp310-none-manylinux_2_17_x86_64.whl -d /tmp/tensorrt

cd build/tensorrt && \
# Copy all .so* files except tensorrt.so from wheelhouse
for file in /tmp/tensorrt/tensorrt/*.so*; do
    if [ -f "$file" ] && [ "$(basename "$file")" != "tensorrt.so" ]; then
        cp "$file" .
    fi
done

# Build wheel
cd ..
python setup.py bdist_wheel --python-tag=cp311 --plat-name=linux_x86_64
