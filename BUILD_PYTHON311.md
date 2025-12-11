# Building TensorRT 8.5.2.2 for Python 3.11

## Changeset


1. `python/build.sh`: Python version changed from 3.8 to 3.11
2. `requirements.txt`: Updated with Python 3.11 compatible packages
3. `python/requirements.txt`: Updated numpy version for Python >= 3.11
4. `docker/ubuntu-20.04-py311.Dockerfile`: Reference existing docker files, but modify for python 3.11

## Steps

### 1. Build the Docker container

```bash
cd /home/andy.sun/dev/TensorRT
sudo ./docker/build.sh --file docker/ubuntu-20.04-py311.Dockerfile --tag tensorrt-ubuntu20.04-cuda11.8-py311
```

### 2. Launch the container

```bash
sudo docker run --runtime=nvidia --rm -v /home/andy.sun/dev/TensorRT:/workspace/TensorRT -it tensorrt-ubuntu20.04-cuda11.8-py311:latest
```

- `sudo` password inside container is `nvidia`
- TensorRT source at `/workspace/TensorRT`

### 3. Build TensorRT OSS components inside container - need ONNX parser 

Prereq: Need to make sure git submodules are downloaded:
```bash
git config --global --add safe.directory /workspace/TensorRT
git config --global --add safe.directory /workspace/TensorRT/parsers/onnx
git config --global --add safe.directory /workspace/TensorRT/third_party/cub
git config --global --add safe.directory /workspace/TensorRT/third_party/protobuf
git submodule update --init --recursive

```

```bash
# inside the container
cd /workspace/TensorRT
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

### 4. Build Python 3.11 bindings inside container

```bash
# insdie container
cd /workspace/TensorRT/python

rm -rf build/

STANDALONE=1 CUDA=cuda-11.8 ./build.sh

# HAck, attempt to copy over tensorrt libs

# At run time, ran into lots of files not found errors, so hack to copy all libs over to same folder as
# output of pybind. Then patch all files in that folder to have RPATH set to $ORIGIN -> which tells dynamic linker to look
# in the same folder for its dependencies.

cd build/tensorrt && \
cp /usr/lib/x86_64-linux-gnu/libnvinfer.so.8* . && \
cp /usr/lib/x86_64-linux-gnu/libnvinfer_builder_resource.so.8* . && \
cp /usr/lib/x86_64-linux-gnu/libnvonnxparser.so.8* . && \
cp /usr/lib/x86_64-linux-gnu/libnvparsers.so.8* . && \
cp /usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so.8* . && \
cp /usr/lib/x86_64-linux-gnu/libcudnn.so.8* . && \
cp /usr/lib/x86_64-linux-gnu/libcudnn_ops_infer.so.8* . && \
cp /usr/lib/x86_64-linux-gnu/libcudnn_cnn_infer.so.8* . && \
cp /usr/local/cuda/lib64/libcudart.so.11* . && \
cp /usr/local/cuda/lib64/libnvrtc.so.11* . && \
cp /usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.11* . && \
cp /usr/local/cuda/targets/x86_64-linux/lib/libcublasLt.so.11* .

# Patch ALL .so files to set RPATH to $ORIGIN
# This is needed to tell libraries that there dependencies are in the same folder as themselves

apt-get update && apt-get install -y patchelf # andysun can remove this command if install is moved to dockerfile
for lib in *.so*; do
    if [ -f "$lib" ] && file "$lib" | grep -q "ELF"; then
        echo "Patching $lib"
        patchelf --set-rpath '$ORIGIN' "$lib" 2>/dev/null || true
    fi
done

# Verify RPATH was set on key libraries
readelf -d tensorrt.so | grep RUNPATH
readelf -d libnvinfer.so.8 | grep RUNPATH

cd ..
python setup.py bdist_wheel --python-tag=cp311 --plat-name=linux_x86_64

```

wheel file will be in `build/dist/`

one that starts with nvidia-tensorrt-*.whl is the one we build via build.sh script, where trt libs are not packaged.

one that starts with tensorrt-*.whl is the one we hacked via setup.py, where trt libs are packaged.

### 5. Install the wheel outside of container in conda env and test

```bash
pip install build/dist/tensorrt-*.whl
python verify_tensorrt_install.py
```

### 6. To uninstall:

```bash
pip uninstall tensorrt -y
```
