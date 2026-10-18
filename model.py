import torch
import torch.nn as nn


class SimpleUNet(nn.Module):
    def __init__(self, image_channels=3, time_embedding_size=128):
        super().__init__()

        self.time_embedding = nn.Sequential(
            nn.Linear(1, time_embedding_size),
            nn.ReLU(),
            nn.Linear(time_embedding_size, time_embedding_size),
        )

        self.down1 = nn.Conv2d(image_channels, 64, kernel_size=3, padding=1)
        self.down2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)

        self.middle = nn.Conv2d(128, 128, kernel_size=3, padding=1)

        self.up1 = nn.ConvTranspose2d(
            128, 64, kernel_size=4, stride=2, padding=1
        )
        self.output = nn.Conv2d(64, image_channels, kernel_size=3, padding=1)

        self.activation = nn.ReLU()

        self.time_to_channels_1 = nn.Linear(time_embedding_size, 64)
        self.time_to_channels_2 = nn.Linear(time_embedding_size, 128)

    def forward(self, image, timestep):
        """
        image shape:    [batch_size, channels, height, width]
        timestep shape: [batch_size]
        """

        # Convert timestep from [batch_size] to [batch_size, 1]
        timestep = timestep.float().unsqueeze(1)

        time_embedding = self.time_embedding(timestep)

        x1 = self.down1(image)
        x1 = self.activation(x1)

        time1 = self.time_to_channels_1(time_embedding)
        time1 = time1.unsqueeze(-1).unsqueeze(-1)
        x1 = x1 + time1

        x2 = self.down2(x1)
        x2 = self.activation(x2)

        time2 = self.time_to_channels_2(time_embedding)
        time2 = time2.unsqueeze(-1).unsqueeze(-1)
        x2 = x2 + time2

        x = self.middle(x2)
        x = self.activation(x)

        x = self.up1(x)
        x = self.activation(x)

        # Skip connection
        x = x + x1

        predicted_noise = self.output(x)

        return predicted_noise