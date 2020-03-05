# Installing the Minkowski Engine

## System Python

```
sudo apt install libopenblas-dev
pip install MinkowskiEngine
```

## With Anaconda

```
conda install pytorch -c pytorch
conda install mkl-include
git clone https://github.com/StanfordVL/MinkowskiEngine.git
cd MinkowskiEngine
python setup.py install --blas=mkl
```

## With Docker

https://github.com/StanfordVL/MinkowskiEngine/issues/88
