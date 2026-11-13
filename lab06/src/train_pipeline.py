import os
import yaml
import mlflow
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from model_utils import CNN, get_datasets, evaluate, set_seed

def main():
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    set_seed(config["experiment"]["seed"])
    ckpt_dir = config["experiment"]["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)

    train_dataset, _, test_dataset = get_datasets()
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["num_workers"]
    )
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    mlflow.set_experiment(config["experiment"]["name"])
    with mlflow.start_run():
        mlflow.log_params(config["training"])
        mlflow.log_param("seed", config["experiment"]["seed"])

        model = CNN()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=config["training"]["lr"])

        for epoch in range(config["training"]["epochs"]):
            model.train()
            running_loss = 0.0
            for X_b, y_b in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(X_b), y_b)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()

            epoch_loss = running_loss / len(train_loader)
            test_acc = evaluate(model, test_loader)
            mlflow.log_metrics({"train_loss": epoch_loss, "test_acc": test_acc}, step=epoch)
            print(f"Epoch [{epoch+1}/{config['training']['epochs']}] Loss: {epoch_loss:.4f} | Test Acc: {test_acc:.2f}%")

        ckpt_path = os.path.join(ckpt_dir, "cnn_final.pth")
        torch.save(model.state_dict(), ckpt_path)
        mlflow.log_artifact(ckpt_path)

if __name__ == "__main__":
    main()