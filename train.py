import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm

from model import SimpleUNet
from diffusion import Diffusion


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASET_PATH = r"C:\Users\yashc\OneDrive\Desktop\archive2\train"
OUTPUT_PATH = "outputs"
CHECKPOINT_PATH = "diffusion_model.pt"

IMAGE_SIZE = 64
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.0002
TIMESTEPS = 1000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------
# Prepare folders
# --------------------------------------------------

os.makedirs(OUTPUT_PATH, exist_ok=True)


# --------------------------------------------------
# Dataset
# --------------------------------------------------

transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
)

dataset = datasets.ImageFolder(
    root=DATASET_PATH,
    transform=transform,
)

dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)


# --------------------------------------------------
# Create model and diffusion process
# --------------------------------------------------

model = SimpleUNet(image_channels=3,).to(DEVICE)

diffusion = Diffusion(
    image_size=IMAGE_SIZE,
    timesteps=TIMESTEPS,
    device=DEVICE,
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)


# --------------------------------------------------
# Training loop
# --------------------------------------------------

for epoch in range(EPOCHS):
    progress_bar = tqdm(
        dataloader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}",
    )

    total_loss = 0.0

    for images, _ in progress_bar:
        images = images.to(DEVICE)

        batch_size = images.shape[0]

        # Pick one random diffusion timestep for every image
        timesteps = torch.randint(
            low=0,
            high=TIMESTEPS,
            size=(batch_size,),
            device=DEVICE,
        ).long()

        # Add noise to the clean images
        noisy_images, real_noise = diffusion.add_noise(
            images,
            timesteps,
        )

        # Predict the noise
        predicted_noise = model(
            noisy_images,
            timesteps,
        )

        # iDDPM-style basic noise prediction loss
        loss = F.mse_loss(
            predicted_noise,
            real_noise,
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        progress_bar.set_postfix(
            loss=loss.item(),
        )

    average_loss = total_loss / len(dataloader)

    print(
        f"Epoch {epoch + 1} completed. "
        f"Average loss: {average_loss:.4f}"
    )

    # Save a checkpoint after every epoch
    torch.save(
        {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": average_loss,
        },
        CHECKPOINT_PATH,
    )

    # Generate sample images
    with torch.no_grad():
        generated_images = diffusion.sample(
            model,
            number_of_images=16,
        )

        # Convert values from [-1, 1] to [0, 1]
        generated_images = (generated_images + 1.0) / 2.0

        save_image(
            generated_images,
            f"{OUTPUT_PATH}/epoch_{epoch + 1}.png",
            nrow=4,
        )