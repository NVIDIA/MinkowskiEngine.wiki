# Installing with Anaconda

```
conda install pytorch -c pytorch
conda install mkl-include
git clone https://github.com/StanfordVL/MinkowskiEngine.git
cd MinkowskiEngine
python setup.py install --blas=mkl
```