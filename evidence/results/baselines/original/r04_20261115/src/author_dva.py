import torch
from torch import nn

def mse_step(A, B, y0, y, m):
    ym = y0
    ym = torch.mm(torch.linalg.matrix_power(A, m), ym - y) + y
    return ym


def ce_step(B, y0, y, m):
    ym = y0
    for i in range(m):
        zm = torch.softmax(ym, 1)
        ym = ym - torch.mm(B, (zm-y))
    return ym

def l1_step(B, y0, y, m):
    ym = y0
    for i in range(m):
        ym = ym - torch.mm(B, torch.sign(ym - y))
    return ym


class DVA(nn.Module):
    def __init__(self, C, D, m, coeff=1., **kwargs) -> None:
        super(DVA, self).__init__()
        self.C = C
        self.D = D
        self.m = m
        o_path = kwargs.get("o_path", None)
        self.seg = kwargs.get("seg", False)
        if o_path:
            self.o = torch.load(o_path)[:D]
            self.o = nn.Parameter(self.o)
            self.o.requires_grad = False
        else:
            self.o = None

        std_path = kwargs.get("std_path", None)
        if std_path:
            self.std = torch.load(std_path)[:D]
            self.std = nn.Parameter(self.std)
            self.std.requires_grad = False
        else:
            self.std = None

        self.model_size = kwargs.get("model_size", 0)

        layers = []
        for i in range(self.model_size):
            layers.append(nn.Linear(D,D))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(D,C))

        self.tmodel = nn.Sequential(*layers)

        self.lp = nn.Sequential(
            nn.Linear(C, C),
        )

        self.coeff = coeff

    def forward(self, x, y):
        if isinstance(x, list):
            x = x[-1]
        if len(x.shape) == 3:
            if self.seg:
                Batch, N_token, D = x.shape
                x = x[:, 0:, :].reshape(-1, D)
            else:
                x = x[:, 0, :]

        if self.o is not None and self.std is not None:
            x = (x - self.o) / self.std

        x = self.tmodel(x)
        x = nn.functional.normalize(x, p=2, dim=1)

        N = x.shape[0]
        X = x.detach()
        I = torch.eye(N, N, device=X.device) # device-only portability change
        B = torch.mm(X, X.t()) * self.coeff / N
        A = I - B.clone()

        y0 = x.clone()
        ym = mse_step(A, B, y0, y, self.m)
        # ym = l1_step(B, y0, y, self.m)

        logits = self.lp(ym)

        if self.seg:
            logits = logits.reshape(Batch, 14, 14, 6).permute(0,3,1,2)

        return ym, logits


def get_model(**kwargs):
    return DVA(**kwargs)
