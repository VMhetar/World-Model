import torch
import torch.nn as nn
import torch.nn.functional as F

class LatentMemory(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.latents = {}
        self.dim = dim

    def get(self, key):
        if key not in self.latents:
            self.latents[key] = torch.zeros(self.dim)
        return self.latents[key]
    
    def update(self, key, delta):
        self.latents[key] += delta