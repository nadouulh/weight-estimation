# Results for digit classification

---

## 1. The output

    Epoch [1/5], Step [938/938], Loss: 0.6733
    Epoch [2/5], Step [938/938], Loss: 0.5211
    Epoch [3/5], Step [938/938], Loss: 0.3720
    Epoch [4/5], Step [938/938], Loss: 0.5202
    Epoch [5/5], Step [938/938], Loss: 0.0290
    Accuracy: 93.51%

## 2. The comments

- **Learning progress** : 
    The loss goes down from 0.6733 to 0.3720, which shows the model learns fast.

- **Unexpected loss rise** :
    In epoch 4, the loss increases. This may be because the learning rate is too high.

- **Good final results** :
    In Epoch 5, the loss drops dramatically to 0.0290 and the model reaches 93.51% accuracy, which means the model performs well overall.

## 3. Suggestions for improvement

- **Lower the learning rate gradually** : 
    During training, the loss in epoch 4 increased. This might be because the learning rate is too high. A high learning rate makes the model change too much in one step. Lowering it gradually helps the model adjust slowly and smoothly.

```python
   optimizer = optim.Adam(model.parameters(), lr=0.001)
```

- **Consider adding a learning rate scheduler**: 
    A learning rate scheduler automatically adjusts the learning rate during training. So, it can decrease the learning rate over epochs.

```python
   scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
   #After every 2 epochs, the learning rate will be multiplied by 0.5.
```

Then, at the end of the training loop, add:
```python
   scheduler.step()
```

- **Implement Dropout for Regularization**:  
  Dropout is a regularization technique that randomly disables neurons during training. This prevents the network from overfitting (:s'adapter) the training data by forcing the remaining neurons to learn more robust features.

  Code modified in neural network definition :
```python
   class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.dropout = nn.Dropout(p=0.5)  #Disables 50% of neurons randomly
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)  #Apply the dropout AFTER activation
        x = self.fc2(x)
        return x
```


- **Use Convolutional Neural Networks (CNNs)**:  
  Since MNIST is an image dataset, CNNs are more effective in this case. Switching to CNN layers might further boost accuracy.

  Definition of a CNN architecture:
```python
   class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        # Layer 1: Convolution + ReLU + Max Pooling
        self.conv1 = nn.Conv2d(
            in_channels=1,    # MNIST has grayscale images (1 channel)
            out_channels=16,  # 16 filters
            kernel_size=3,    # Filter size: 3x3
            padding=1         # Keep the same image size
        )
        self.pool = nn.MaxPool2d(2, 2)  # Reduce size by 50% (28x28 → 14x14)
        
        # Layer 2: Convolution + ReLU + Max Pooling
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        # After pooling: 14x14 → 7x7
        
        # Fully connected layers
        self.fc1 = nn.Linear(32 * 7 * 7, 128)  # 32 channels * 7x7 pixels
        self.fc2 = nn.Linear(128, 10)         # 10 output classes (digits 0–9)

    def forward(self, x):
        # Apply first conv layer + ReLU + max pooling
        x = self.pool(torch.relu(self.conv1(x)))  # Output shape: [batch, 16, 14, 14]
        
        # Apply second conv layer + ReLU + max pooling
        x = self.pool(torch.relu(self.conv2(x)))  # Output shape: [batch, 32, 7, 7]
        
        # Flatten the tensor
        x = x.view(-1, 32 * 7 * 7)
        
        # Fully connected layers
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x
```

---

## 4. Output with these improvements
    Epoch [1/5], Step [938/938], Loss: 0.0538
    Epoch [2/5], Step [938/938], Loss: 0.1016
    Epoch [3/5], Step [938/938], Loss: 0.0092
    Epoch [4/5], Step [938/938], Loss: 0.0833
    Epoch [5/5], Step [938/938], Loss: 0.0460
    Accuracy: 98.35%
