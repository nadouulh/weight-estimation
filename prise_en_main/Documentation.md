# Understanding Tensors in PyTorch

A **tensor** in PyTorch is a multi-dimensional array similar to a NumPy array, but with additional capabilities that make it suitable for deep learning tasks, especially when performing computations on **GPUs** (Graphics Processing Units).

## Key Features of Tensors in PyTorch

### 1. Multiple Dimensions
A tensor can have any number of dimensions (from 0 to n). Examples:
- **0D Tensor**: A scalar (a single number).
```python
import torch
tensor_0d = torch.tensor(5)
```
- **1D Tensor**: A vector (a list of numbers).
```python
import torch
tensor_1d = torch.tensor([1, 2, 3, 4])
```
- **2D Tensor**: A matrix (a table of numbers).
```python
import torch
tensor_2d = torch.tensor([[1, 2], [3, 4]])
```
- **3D Tensor**: A cube of data, and so on.
```python
import torch
tensor_3d = torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
```

- **Tensor with specific dimensions** :
```python
import torch
tensor_zeros = torch.zeros(3, 3)  # Creates a 3x3 tensor filled with zeros
tensor_ones = torch.ones(3, 3)    # Creates a 3x3 tensor filled with ones
```

### 2. GPU Support
Tensors in PyTorch can be moved to a GPU for faster computations, which is essential for deep learning tasks. PyTorch makes it easy to move tensors between the **CPU** and **GPU**.

### 3. Mathematical Operations
You can perform a wide variety of mathematical operations on tensors, such as:
- Addition, multiplication, division
- Transposition, reshaping
- Complex operations like convolutions

### 4. Gradients for Backpropagation
PyTorch allows you to track gradients of tensors, which is crucial for training deep learning models using **backpropagation**(: a method for adjusting a neural network's weights by calculating errors and correcting them from output to input.).
