# Published results of SparkDensityTree-examples

Taken from the exported notebooks of
[lamastex/SparkDensityTree-examples](https://github.com/lamastex/SparkDensityTree-examples) at commit
`2cf1b6d947b60f45f6e44d9c94530ecfe1584ef0` (Apache License 2.0; Axel Sandstedt, Johannes Graner, Tilo
Wiklund, Raazesh Sainudiin). `notebooks/sparkdensitytree_examples.py` shows them next to rp's results.

| File | Source |
|---|---|
| `normal_mde_chart.json` | `normal-mde.html`, the data of the `display(margHist...)` chart: the 335 leaves of the 1D normal MDE histogram as `[cell centre, probability]` |
| `cross10d_slice0_200.png` | `SparkDensityTree-10D-LineMixtures-1TB.html`, cell 40: 200 points from the MDE conditioned on x1, x3, x6..x10 = 0 |
| `cross10d_slice0_5000.png` | the same notebook, cell 42: 5000 points, the same slice |
| `cross10d_slice075_200.png` | cell 44: 200 points, the slice at 0.75 |
| `cross10d_slice0825_5000.png` | cell 46: 5000 points, the slice at 0.825 |

The images and the chart data are extracted unchanged from the notebook model embedded in each HTML file.
