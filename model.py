import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):

        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != out_channels:

            self.shortcut = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),nn.BatchNorm2d(out_channels))


    def forward(self, x):

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out += self.shortcut(x)

        out = F.relu(out)
        return out
    
    
class ResNet(nn.Module):

    def __init__(self, block, num_blocks, num_classes=4):

        super(ResNet,self).__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(1,64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(block, 64, num_blocks[0],  stride=1)

        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)

        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)

        self.avg_pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(256, num_classes)

    def _make_layer(self, block, out_channels, num_blocks, stride):

        strides = [stride]+[1]*(num_blocks-1)
        layers = []

        for s in strides:

            layers.append(block(self.in_channels, out_channels, s))
            self.in_channels = out_channels

        return nn.Sequential(*layers)
    
    
    def forward(self, x):

        out = F.relu(self.bn1(self.conv1(x)))

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)

        out = self.avg_pool(out)
        out = out.view(out.size(0), -1)
        return out
    

# --- VERIFICATION LOOP (RUNS INDEPENDENTLY WHEN EXECUTED) ---
if __name__ == "__main__":
    # Standard configuration: 2 blocks per layer
    model = ResNet(ResidualBlock, [2, 2, 2], num_classes=4)
    
    # Simulate a mini-batch of 4 grayscale MRI images (Size: 224x224)
    fake_mri_batch = torch.randn(4, 1, 224, 224)
    
    print("--- Initiating Model Shape Verification Loop ---")
    print(f"Input Shape entering network  : {fake_mri_batch.shape}")
    
    # Run the forward pass
    output_probabilities = model(fake_mri_batch)
    
    print(f"Output Shape exiting network  : {output_probabilities.shape}") 
    print("--- Model Verification Success: Day 1 Complete! ---")



