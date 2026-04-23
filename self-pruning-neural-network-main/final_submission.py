# 1. IMPORTS

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# =========================
# 2. PRUNABLE LINEAR LAYER
# =========================
class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        
        # Standard weights and bias
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))
        
        # Learnable gate scores (same shape as weights)
        self.gate_scores = nn.Parameter(torch.ones(out_features, in_features))

    def forward(self, x):
        # Convert gate scores → values between 0 and 1
        gates = torch.sigmoid(self.gate_scores)
        
        # Apply gating (pruning effect)
        pruned_weights = self.weight * gates
        
        return F.linear(x, pruned_weights, self.bias)


# =========================
# 3. MODEL DEFINITION
# =========================
class PrunableNet(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten image
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# =========================
# 4. DATA LOADING (CIFAR-10)
# =========================
def get_dataloaders(batch_size=64):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
    ])

    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True
    )

    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False
    )

    return trainloader, testloader


# =========================
# 5. SPARSITY LOSS (L1)
# =========================
def sparsity_loss(model):
    loss = 0
    total = 0
    
    for m in model.modules():
        if isinstance(m, PrunableLinear):
            gates = torch.sigmoid(m.gate_scores)
            loss += torch.sum(gates)
            total += gates.numel()
    
    return loss / total  # normalize


# =========================
# 6. TRAINING LOOP
# =========================
def train(model, trainloader, lambda_val, epochs=10):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(epochs):
        model.train()
        
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            
            # Classification loss
            ce_loss = F.cross_entropy(outputs, labels)
            
            # Sparsity loss
            sp_loss = sparsity_loss(model)
            
            # Total loss
            loss = ce_loss + lambda_val * sp_loss * 10

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1} completed")

    return model


# =========================
# 7. EVALUATION
# =========================
def evaluate(model, testloader):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval()

    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, pred = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (pred == labels).sum().item()

    return 100 * correct / total


# =========================
# 8. SPARSITY CALCULATION
# =========================
def calculate_sparsity(model, threshold=1e-2):
    total, pruned = 0, 0

    for m in model.modules():
        if isinstance(m, PrunableLinear):
            gates = torch.sigmoid(m.gate_scores)
            total += gates.numel()
            pruned += (gates < threshold).sum().item()

    return 100 * pruned / total


# =========================
# 9. PLOT GATE DISTRIBUTION
# =========================
def plot_gates(model):
    all_gates = []

    for m in model.modules():
        if isinstance(m, PrunableLinear):
            gates = torch.sigmoid(m.gate_scores).detach().cpu().numpy()
            all_gates.extend(gates.flatten())

    plt.hist(all_gates, bins=50)
    plt.title("Gate Value Distribution")
    plt.xlabel("Gate values")
    plt.ylabel("Frequency")
    plt.savefig("gate_plot.png")
    plt.show()


# =========================
# 10. MAIN EXECUTION
# =========================
if __name__ == "__main__":

    trainloader, testloader = get_dataloaders()

    lambdas = [1e-4, 1e-3, 1e-2]

    results = []

    for lam in lambdas:
        print(f"\nTraining with lambda = {lam}")

        model = PrunableNet()
        model = train(model, trainloader, lam)

        acc = evaluate(model, testloader)
        sparsity = calculate_sparsity(model)

        print(f"Accuracy: {acc:.2f}% | Sparsity: {sparsity:.2f}%")

        results.append((lam, acc, sparsity))

    print("\nFinal Results:")
    for r in results:
        print(r)

    # Plot for last trained model
    plot_gates(model)