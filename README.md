# ember

**A PyTorch-shaped autograd engine in 1,450 lines of pure Python.** No NumPy, zero deps.

![CI](https://img.shields.io/github/actions/workflow/status/WsNodeX/ember/ci.yml?branch=main&style=flat-square)

```mermaid
graph LR
  A[math: stdlib] --> B[Tensor+ops: autograd] --> C[nn: layers+loss] --> D[train: SGD+DataLoader]
```

```bash
pip install git+https://github.com/WsNodeX/ember.git   # zero deps
git clone https://github.com/WsNodeX/ember && cd ember && python examples/fit_linear.py   # y = 3.000 * x + 2.002
```

All ops are finite-difference gradient-checked in a 60-test suite. `benchmark.py` shows a ~100x gap to NumPy that varies by machine, with identical final loss.

[Run it in a browser](https://wsnodex.github.io/ember/) · [Full guide](docs/GUIDE.md) · MIT
