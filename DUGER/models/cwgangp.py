from torch import nn
import torch, sys
sys.path.append("..")

from utils.utils import idx2onehot

# 输入是[128, 512]
# z是[128, 200]

class CGAN_Cifar(nn.Module):
    def __init__(self, args):

        super().__init__()
        self.encoder_layer_sizes = args.encoder_layer_sizes
        self.latent_size = args.latent_size
        self.decoder_layer_sizes = args.decoder_layer_sizes
        self.num_labels = args.class_dim
        self.input_size = args.input_size

        self.generator = Generator(self.encoder_layer_sizes, self.latent_size, self.num_labels, self.input_size)
        self.critic = Critic(self.decoder_layer_sizes, self.latent_size, self.num_labels, self.input_size)

    def generate(self, z, c):
        return self.generator(z, c)

class Generator(nn.Module):
    def __init__(self, layer_sizes, latent_size, num_labels, input_size):
        # configurations
        super().__init__()
        self.num_labels = num_labels
        self.MLP = nn.Sequential(
            nn.Linear(latent_size + num_labels, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, input_size),
            nn.BatchNorm1d(input_size),
            nn.ReLU(),
        )
    
    def forward(self, z, c=None):

        c = idx2onehot(c, n=self.num_labels)
        z = torch.cat((z, c), dim=-1)

        x_ = self.MLP(z)

        return x_

    def watch(self):
        return self.MLP[2].weight



class Critic(nn.Module):
    def __init__(self, layer_sizes, latent_size, num_labels, input_size):

        super().__init__()
        self.num_labels = num_labels
        self.MLP = nn.Sequential(
            nn.Linear(input_size + num_labels, 512),
            nn.ReLU(), #nn.LeakyReLU(0.2),
            nn.Linear(512, 400),
            nn.ReLU(), #nn.LeakyReLU(0.2),
            nn.Linear(400, 300),
            nn.ReLU(), #nn.LeakyReLU(0.2),
            nn.Linear(300, 256),
            nn.ReLU(), #nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            # nn.Sigmoid()
        )
    
    def forward(self, x, c):

        c = idx2onehot(c, n=self.num_labels)
        x = torch.cat((x, c), dim=-1)

        return self.MLP(x)

    def watch(self):
        return self.MLP[2].weight



def compute_gradient_penalty(D, real_samples, fake_samples, c):
    alpha = torch.rand(real_samples.size(0), 1).to(real_samples.device)
    interpolates = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)

    d_interpolates = D(interpolates, c)
    fake = torch.ones_like(d_interpolates).to(real_samples.device)

    gradients = torch.autograd.grad(outputs=d_interpolates, inputs=interpolates,
                                    grad_outputs=fake, create_graph=True, retain_graph=True)[0]
    
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty