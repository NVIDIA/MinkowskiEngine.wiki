# Sparse Tensor

Abbreviated keywords to complete keywords.

```python
import MinkowskiEngine as ME

# v0.4.x
sinput = ME.SparseTensor(feats, coords=coords)
manager = sinput.coords_man
key = sinput.coords_key
# v0.5.x
sinput = ME.SparseTensor(feats, coordinates=coords)
manager = sinput.coordinate_manager
key = sinput.coordinate_map_key
```

# Convolution / ConvolutionTranspose

Use the standard pytorch keywords.

```python
# v0.4.x
conv = ME.MinkowskiConvolution(,... has_bias=False)
# v0.5.x
conv = ME.MinkowskiConvolution(,... bias=False)
```