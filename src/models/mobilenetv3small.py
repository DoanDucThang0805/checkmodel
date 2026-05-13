from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
import torch.nn as nn
from torchinfo import summary


num_classes = 8
weights = MobileNet_V3_Small_Weights.DEFAULT
model = mobilenet_v3_small(weights=weights)
model.classifier[-1] = nn.Linear(in_features=1024, out_features=num_classes)
summary(model, input_size=(1, 3, 224, 224), col_names=["input_size", "output_size", "num_params"])
