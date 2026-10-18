import torch


class Diffusion:
    def __init__(
        self,
        image_size=64,
        timesteps=1000,
        beta_start=0.0001,
        beta_end=0.02,
        device="cpu",
    ):
        self.image_size = image_size
        self.timesteps = timesteps
        self.device = device

        self.betas = torch.linspace(
            beta_start,
            beta_end,
            timesteps,
            device=device,
        )

        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def extract(self, values, timestep, image_shape):
        """
        Select values[timestep] and reshape them so they can
        multiply an image tensor.
        """

        batch_size = timestep.shape[0]

        selected = values.gather(0, timestep)

        return selected.reshape(batch_size, 1, 1, 1)

    def add_noise(self, clean_images, timestep):
        """
        Forward diffusion process:

        x_t = sqrt(alpha_bar_t) * x_0
              + sqrt(1 - alpha_bar_t) * noise
        """

        noise = torch.randn_like(clean_images)

        alpha_bar = self.extract(
            self.alpha_bars,
            timestep,
            clean_images.shape,
        )

        noisy_images = (
            torch.sqrt(alpha_bar) * clean_images
            + torch.sqrt(1.0 - alpha_bar) * noise
        )

        return noisy_images, noise

    @torch.no_grad()
    def sample(self, model, number_of_images):
        """
        Generate images using the reverse diffusion process.
        """

        model.eval()

        images = torch.randn(
            number_of_images,
            3,
            self.image_size,
            self.image_size,
            device=self.device,
        )

        for timestep_value in reversed(range(self.timesteps)):
            timestep = torch.full(
                (number_of_images,),
                timestep_value,
                device=self.device,
                dtype=torch.long,
            )

            predicted_noise = model(images, timestep)

            alpha = self.alphas[timestep_value]
            alpha_bar = self.alpha_bars[timestep_value]
            beta = self.betas[timestep_value]

            if timestep_value > 0:
                random_noise = torch.randn_like(images)
            else:
                random_noise = torch.zeros_like(images)

            images = (
                1.0 / torch.sqrt(alpha)
            ) * (
                images
                - ((1.0 - alpha) / torch.sqrt(1.0 - alpha_bar))
                * predicted_noise
            )

            images = images + torch.sqrt(beta) * random_noise

        model.train()

        return images