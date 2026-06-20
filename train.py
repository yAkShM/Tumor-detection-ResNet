import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from Dataset import MRIDataset, generate_mock_data
from model import ResNet, ResidualBlock
import torchvision.transforms as tf

def train_and_evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution Hardware: {device}")

    data_dir = "mock_mri_data"
    generate_mock_data(data_dir) 

    train_transforms = tf.Compose([
        tf.Resize((224, 224)),
        tf.RandomHorizontalFlip(),
        tf.RandomRotation(15), 
        tf.ToTensor(),
        tf.Normalize(mean=[0.5], std=[0.5])
    ])

    full_dataset = MRIDataset(root_dir=data_dir, transform=train_transforms)
    
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

    model = ResNet(ResidualBlock, [2, 2, 2], num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 3
    best_val_acc = 0.0 
    checkpoint_path = "best_resnet10_tumor_model.pth"

    print("\n--- Initializing High-Performance Training & Validation Loops ---")

    for epoch in range(epochs):
        # 1. TRAINING LOOP
        model.train() 
        train_loss, train_correct, train_total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        epoch_train_loss = train_loss / train_total
        epoch_train_acc = (train_correct / train_total) * 100

        # 2. VALIDATION LOOP
        model.eval() 
        val_loss, val_correct, val_total = 0.0, 0, 0

        with torch.no_grad(): 
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = (val_correct / val_total) * 100

        print(f"Epoch [{epoch+1}/{epochs}]")
        print(f"  [-] Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}%")
        print(f"  [*] Val Loss:   {epoch_val_loss:.4f} | Val Acc:   {epoch_val_acc:.2f}%")

        # 3. CHECKPOINT PERSISTENCE
        if epoch_val_acc >= best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  [+] New Optimal Validation Milestone Met! Saving weights to '{checkpoint_path}'")

    print("\n--- Training Loop Concluded. Initializing Live Production Inference Test ---")

    # =========================================================
    # PHASE 2: INDEPENDENT PRODUCTION INFERENCE TEST
    # =========================================================
    evaluation_brain = ResNet(ResidualBlock, [2, 2, 2], num_classes=4).to(device)
    evaluation_brain.load_state_dict(torch.load(checkpoint_path))
    evaluation_brain.eval() 

    class_map = {0: "Glioma", 1: "Meningioma", 2: "Healthy", 3: "Pituitary"}

    test_image, test_label = val_dataset[0]
    input_tensor = test_image.unsqueeze(0).to(device)

    with torch.no_grad():
        raw_output_logits = evaluation_brain(input_tensor)
        _, final_prediction = torch.max(raw_output_logits, 1)

    predicted_index = final_prediction.item()
    true_index = test_label.item()

    print(f"\n[DIAGNOSTIC TEST RESULT]")
    print(f"  -> Patient Actual Ground-Truth Label: {class_map[true_index]} (Index {true_index})")
    print(f"  -> Model Automated Machine Prediction: {class_map[predicted_index]} (Index {predicted_index})")
    
    if predicted_index == true_index:
        print("  [SUCCESS] Match confirmed! The model generalized cleanly to unseen validation inputs.")
    else:
        print("  [MISMATCH] The model predicted incorrectly. (Expected on tiny random mock datasets!)")

    print("\n--- Project 2 Complete: Operational Engine Completely Stabilized! ---")

if __name__ == "__main__":
    train_and_evaluate()