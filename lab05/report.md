1. Goal

The goal of this laboratory is to design and implement a scalar automatic-differentiation engine supporting dynamic graph construction and reverse-mode topological backpropagation. Additional objectives include verifying custom gradients against PyTorch autograd and numerical estimates, training a tiny multi-layer perceptron on the make_moons dataset, and benchmarking PyTorch eager versus compiled/traced execution modes alongside tensor memory contiguity impacts.

2. Method

First, we built a scalar automatic-differentiation engine by creating a Value node class that stores data, gradients, parent connections, and local derivative rules for basic operations like addition, multiplication, powers, and ReLU. We then implemented a backward pass that topologically sorts the computation graph, sets the output gradient to one, and visits nodes in reverse order to accumulate gradients properly without overwriting. Next, we verified these custom gradients against PyTorch autograd and numerical estimates on a test expression

3. Results
![alt text](<results/Screenshot 2026-11-08 131033.png>)
![alt text](results/image.png)
4. Conclusion

Building our own scalar autograd engine taught us how automatic differentiation works step by step, and we proved that our custom gradients match PyTorch and numerical checks with almost zero error.

Training a small model using our pure Python engine took much longer than using PyTorch, which clearly shows why machine learning systems rely on optimized C++ backends to handle heavy computations quickly.

Compiling execution graphs and keeping tensor memory contiguous can make operations much faster by cutting down on interpreter delays and avoiding slow memory access patterns.