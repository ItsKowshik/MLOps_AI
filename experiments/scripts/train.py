import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import mlflow
import mlflow.pytorch
from mlflow.models.signature import infer_signature
import os
import logging
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import argparse
import pandas as pd

# Set matplotlib to non-interactive mode for headless environments
plt.switch_backend('agg')

# Setup logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True
)

# Connect to the Dockerized MLflow Tracking Server
mlflow.set_tracking_uri("http://localhost:5000")

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 56 * 56, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

def calculate_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    return acc, prec, rec, f1

def generate_artifacts(y_true, y_pred, classes, model, sample_images, sample_preds, sample_labels):
    os.makedirs("outputs", exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(classes)))
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Validation Confusion Matrix')
    cm_path = "outputs/confusion_matrix.png"
    plt.savefig(cm_path)
    plt.close()
    mlflow.log_artifact(cm_path)

    plt.figure(figsize=(12, 6))
    for i in range(min(6, len(sample_images))):
        plt.subplot(2, 3, i+1)
        img = sample_images[i].permute(1, 2, 0).numpy()
        plt.imshow(img)
        title_color = 'green' if sample_preds[i] == sample_labels[i] else 'red'
        plt.title(f"Pred: {classes[sample_preds[i]]}\nTrue: {classes[sample_labels[i]]}", color=title_color)
        plt.axis("off")
    plt.tight_layout()
    pred_path = "outputs/prediction_plot.png"
    plt.savefig(pred_path)
    plt.close()
    mlflow.log_artifact(pred_path)

    summary_path = "outputs/model_summary.txt"
    with open(summary_path, "w") as f:
        f.write(str(model))
    mlflow.log_artifact(summary_path)


def generate_eda_metadata(dataset, output_path="outputs/eda_summary.csv"):
    """Extracts lightweight metadata from a subset of the dataset for the EDA dashboard."""
    logging.info("Generating EDA metadata for frontend dashboard...")
    data = []

    # Sample up to 1000 images to keep the frontend fast
    sample_size = min(len(dataset), 1000)

    # Determine classes mapping safely depending on how dataset is loaded
    if hasattr(dataset, 'dataset') and hasattr(dataset.dataset, 'classes'):
        classes = dataset.dataset.classes
    elif hasattr(dataset, 'classes'):
        classes = dataset.classes
    else:
        classes = {0: "defective", 1: "ok"} # Fallback based on your index_to_name.json

    for i in range(sample_size):
        img_tensor, label_idx = dataset[i]

        # Calculate brightness (mean pixel value across channels)
        mean_brightness = img_tensor.mean().item()

        # Map index to string label
        class_name = classes[label_idx] if isinstance(classes, list) else classes.get(label_idx, str(label_idx))

        data.append({
            "class_label": class_name,
            "mean_brightness": mean_brightness
        })

    df = pd.DataFrame(data)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    logging.info(f"EDA metadata saved to {output_path}")

def train(args):
    mlflow.set_experiment("Industrial_Defect_Detection")
    
    with mlflow.start_run():
        logging.info("Starting Advanced Training Pipeline...")
        
        params = vars(args)
        params["architecture"] = "SimpleCNN"
        mlflow.log_params(params)

        # Ensure input size is 224x224 to match linear layer math (32 * 56 * 56)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
        
        full_dataset = datasets.ImageFolder("data/augmented/casting_512x512", transform=transform)
        classes = full_dataset.classes
        
        val_size = int(len(full_dataset) * args.val_split)
        train_size = len(full_dataset) - val_size
        train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        # ... inside your train(args) function, right after loading the dataset ...
        generate_eda_metadata(train_ds, output_path="outputs/eda_summary.csv")
        model = SimpleCNN()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=args.lr)

        for epoch in range(args.epochs):
            model.train()
            train_loss = 0.0
            train_preds, train_labels = [], []
            
            for images, labels in train_loader:
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                train_preds.extend(preds.numpy())
                train_labels.extend(labels.numpy())
                
            t_acc, t_prec, t_rec, t_f1 = calculate_metrics(train_labels, train_preds)
            avg_train_loss = train_loss / len(train_loader)
            logging.info(f"Epoch {epoch+1} Training Complete. Avg Loss: {avg_train_loss:.4f}, Accuracy: {t_acc:.4f}")

            model.eval()
            val_loss = 0.0
            val_preds, val_labels = [], []
            sample_images, sample_outputs = None, None

            with torch.no_grad():
                for images, labels in val_loader:
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    _, preds = torch.max(outputs, 1)
                    val_preds.extend(preds.numpy())
                    val_labels.extend(labels.numpy())
                    
                    if sample_images is None:
                        sample_images, sample_outputs = images, outputs

            v_acc, v_prec, v_rec, v_f1 = calculate_metrics(val_labels, val_preds)
            avg_val_loss = val_loss / len(val_loader)

            metrics = {
                "train_loss": avg_train_loss, "train_accuracy": t_acc, "train_f1": t_f1, "train_precision": t_prec, "train_recall": t_rec,
                "val_loss": avg_val_loss, "val_accuracy": v_acc, "val_f1": v_f1, "val_precision": v_prec, "val_recall": v_rec
            }
            mlflow.log_metrics(metrics, step=epoch)
            logging.info(f"Epoch {epoch+1}: Train Loss {avg_train_loss:.4f} | Val Loss {avg_val_loss:.4f} | Val F1 {v_f1:.4f}")

        # Extract sample predictions for artifacts
        _, sample_preds = torch.max(sample_outputs, 1)
        generate_artifacts(val_labels, val_preds, classes, model, sample_images, sample_preds.numpy(), val_labels[:len(sample_images)])
        
        logging.info("Saving raw model weights as a .pkl artifact...")
        weights_path = "outputs/model_weights.pkl"
        torch.save(model.state_dict(), weights_path)
        mlflow.log_artifact(weights_path)

        signature = infer_signature(sample_images.numpy(), sample_outputs.numpy())
        mlflow.pytorch.log_model(model, "defect_model", signature=signature)
        logging.info("Training complete. Model and Artifacts logged to MLflow.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CNN for Defect Detection")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--val_split", type=float, default=0.2, help="Validation split ratio")
    
    args = parser.parse_args()
    train(args)
    try:
        import sys
        import os
        # Add the current working directory (project root) to the Python path
        sys.path.append(os.getcwd())
        
        import deploy
        logging.info("Triggering automatic deployment to TorchServe...")
        deploy.deploy()
    except Exception as e:
        logging.error(f"Automatic deployment failed: {e}")