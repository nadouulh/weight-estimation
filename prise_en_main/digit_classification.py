import torch
import torch.nn as nn #neural networks
import torch.optim as optim #optimizers
import torchvision #import datasets and images transformstions
import torchvision.transforms as transforms #images preparation
import torch.utils.data as DataLoader #load datasets

#MINIST dataset : handwritten digits dataset

transform = transforms.Compose([
    transforms.ToTensor(), #convert images to tensor
    transforms.Normalize((0.5,), (0.5,)) #normalize images
])

#define the data set
trainset = torchvision.datasets.MNIST(
    root= './data', #storage location
    train=True, 
    download=True, #download the dataset if not already present
    transform=transform #apply the transformations
)

#define the test set
testset = torchvision.datasets.MNIST(
    root= './data', 
    train=False, 
    download=True, 
    transform=transform
)

trainLoader = DataLoader.DataLoader(
    trainset, #load the training set
    batch_size=64, #number of samples per batch
    shuffle=True #shuffle (:mélange) the data => avoid memorizing the order
)

testLoader = DataLoader.DataLoader(
    testset, #load the test set
    batch_size=64, #number of images per iteration
    shuffle=False #don't shuffle the data => to study which images are misclassified, keeping their original order makes it easier to locate them
)


# Define the neural network architecture
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 128) #input layer ; nn.Linear(input_size, output_size)
        self.fc2 = nn.Linear(128, 10)     #output layer ; 10 classes (digits 0-9)

    def forward(self, x):
        x = x.view(-1, 28 * 28) #flatten (:applatit) the input image
        x = torch.relu(self.fc1(x)) #activation function for the input layer
        x = self.fc2(x) #
        return x

    #Input (784) → fc1 (128 + ReLU) → fc2 (64 + ReLU) → Output (10)
    

# Define the CNN architecture
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.dropout = nn.Dropout(p=0.5)
        self.fc2 = nn.Linear(128, 10)
        
    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 32 * 7 * 7)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x    
        
            
# Initialize the model
model = SimpleNN()
CNN_model = CNN()

# Define the loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)
CNN_optimizer = optim.Adam(CNN_model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.StepLR(CNN_optimizer, step_size=2, gamma=0.5)

 
####UPDATE FOR CNN######

# Training loop 
num_epochs = 5
for epoch in range(num_epochs):
    for i, (images, labels) in enumerate(trainLoader):
        CNN_optimizer.zero_grad() # Reset gradients from previous batch (avoids accumulation)
        
        #Make predictions
        outputs = CNN_model(images) # Pass images through the CNN
        loss = criterion(outputs, labels) #calculate the loss
        
        #Learn from mistakes
        loss.backward() #backward pass (calculating gradients)
        CNN_optimizer.step() #update the weights
    scheduler.step()
    print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(trainLoader)}], Loss: {loss.item():.4f}') # ".4f" : formatting to 4 decimal places
            
            
            
# Model evaluation
correct = 0
total = 0

with torch.no_grad(): # Disable gradient calculations (saves memory + speeds up evaluation)
    for inputs, labels in testLoader :
        outputs = CNN_model(inputs) #get the CNN_model's predictions
        _, predicted = torch.max(outputs.data, 1) # '_' : ignore the first output (the value of the confidence score) and get the index of the max value (the predicted class)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
accuracy = (correct/total)*100 #% of correct predictions
print(f'Accuracy: {accuracy:.2f}%')
