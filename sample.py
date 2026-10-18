import os

import torch
from torchvision.utils import save_image

from model import SimpleUNet
from diffusion import Diffusion


IMAGE_SIZE = 64
TIMESTEPS = 1000
NUMBER_OF_IMAGES = 16

CHECKPOINT_PATH = "diffusion_model.pt"
OUTPUT_PATH = "generated_samples.png"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


model = SimpleUNet(image_channels=3,).to(DEVICE)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE,)

model.load_state_dict(checkpoint["model_state_dict"],)

diffusion = Diffusion(
    image_size=IMAGE_SIZE,
    timesteps=TIMESTEPS,
    device=DEVICE,
)

generated_images = diffusion.sample(
    model,
    number_of_images=NUMBER_OF_IMAGES,
)

generated_images = (generated_images + 1.0) / 2.0

save_image(
    generated_images,
    OUTPUT_PATH,
    nrow=4,
)

print(f"Saved generated images to {OUTPUT_PATH}")