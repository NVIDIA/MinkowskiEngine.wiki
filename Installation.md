# Installing the Minkowski Engine

## System Python

```
sudo apt install libopenblas-dev
pip install MinkowskiEngine
```

### From the Source

```
sudo apt install libopenblas-dev
git clone https://github.com/StanfordVL/MinkowskiEngine.git
cd MinkowskiEngine
python setup.py install
```

If you have multiple python versions and want to specify the version, define an environment variable to install the Minkowski Engine on the specified version.

```
export PYTHON=python3.7
$PYTHON setup.py install
```

## With Anaconda

```
conda install mkl mkl-include -c intel
conda install pytorch -c pytorch
git clone https://github.com/StanfordVL/MinkowskiEngine.git
cd MinkowskiEngine
python setup.py install --blas=mkl
```

## Specifying BLAS directory

```
export BLAS_INCLUDE_DIRS=$OPENBLAS_ROOT/include/
export BLAS_LIBRARY_DIRS=$OPENBLAS_ROOT/lib/
python setup.py install --blas=openblas
```

## With Docker

https://github.com/StanfordVL/MinkowskiEngine/issues/88