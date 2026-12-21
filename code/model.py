"""Small convolutional VAE with an 8-dimensional standard-normal latent prior.

The encoder emits mu and log-variance ell; the sigmoid decoder outputs
Bernoulli pixel probabilities, which keeps every displayed image in [0, 1].
This is the single model used for both reconstruction and prior generation.
"""
import torch
from torch import nn


class VAE(nn.Module):
    """Encoder/decoder used for the generative-modeling component."""
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size = 3, stride = 1, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size = 3, stride = 1, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(2),   
        )

        # Two 8-dimensional vectors (mu, logvar) share one linear layer.
        self.fc_params = nn.Linear(32 * 7 * 7, 16)

        self.fc_decode = nn.Linear(8, 32 * 7 * 7)

        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor = 2, mode = "nearest"),
            nn.Conv2d(32, 16, kernel_size = 3, padding = 1),
            nn.ReLU(),

            nn.Upsample(scale_factor = 2, mode = "nearest"),
            nn.Conv2d(16, 1, kernel_size = 3, padding = 1),
            nn.Sigmoid()  # Bernoulli pixel likelihood in [0, 1]
        )


    def encode(self, x):
        """Map an image batch to latent means and log-variances."""
        features = self.encoder(x)
        features = features.flatten(1)
        params = self.fc_params(features)
        mu, logvar = params.chunk(2, dim = 1)
        return mu, logvar

    def decode(self, z):
        """Map latent vectors to decoder probability images."""
        features = self.fc_decode(z)
        features = features.reshape(z.size(0), 32, 7, 7)
        return self.decoder(features)                

    def reparameterize(self, mu, logvar):
        """Sample z = mu + exp(0.5 * ell) * eps with fresh eps ~ N(0, I).

        Writing the standard deviation as exp(0.5 * ell) keeps it positive
        while allowing the encoder to output unbounded log-variance.
        """
        std = torch.exp(0.5 * logvar)
        noise = torch.randn_like(mu)
        z = mu + std * noise
        return z

if __name__ == "__main__":
    model = VAE()
    images = torch.rand(4, 1, 28, 28)
    mu, logvar = model.encode(images)
    z = model.reparameterize(mu, logvar)
    print(z.shape, model.decode(z).shape)
    reconstruction = model.decode(z)
    print(reconstruction.shape)
    print(reconstruction.min().item(), reconstruction.max().item())


