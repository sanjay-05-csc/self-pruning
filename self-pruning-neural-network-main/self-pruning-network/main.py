from models.network import PrunableNet
from utils.train import train
from utils.evaluate import evaluate
from utils.sparsity import calculate_sparsity
from data_loader import get_dataloaders

lambdas = [1e-5, 1e-4, 1e-3]

trainloader, testloader = get_dataloaders()

for lam in lambdas:
    print(f"\nLambda: {lam}")

    model = PrunableNet()
    model = train(model, trainloader, lam)

    acc = evaluate(model, testloader)
    sp = calculate_sparsity(model)

    print(f"Accuracy: {acc:.2f}% | Sparsity: {sp:.2f}%")