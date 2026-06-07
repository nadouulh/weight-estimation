
# Technical documentation

## PyTorch installation

### Prerequisites

Before installing PyTorch, ensure that the following are installed on your machine:

- **Python**: Version 3.8 or higher is recommended. You can download it from [python.org](https://www.python.org/downloads/).
- **pip**: The Python package manager. It is typically installed with Python, but can be updated with:

  ```bash
  python -m pip install --upgrade pip
  ```

### Installation Steps

1. **Install Python**

   Download and install Python from the official website:  
   👉 [https://www.python.org/downloads/](https://www.python.org/downloads/)

   When installing, **make sure to check the "Add Python to PATH" option** if you're on Windows.

2. **Verify Python and pip installation**

   Open a terminal and run:

   ```bash
   python --version
   pip --version
   ```

   These commands should display the installed versions of Python and pip.

3. **Install PyTorch**

   Once pip is installed, you can install PyTorch. For a CUDA-compatible GPU (NVIDIA), you can install the GPU-supported version with:

   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

