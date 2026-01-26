import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, Pipeline

class Model(nn.Module):
    def __init__(self, model_name:str='gpt-3.5-turbo', device:str='cpu'):
        super().__init__()
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(model_name)

        for p in self.model.parameters():
            p.requires_grad = False

