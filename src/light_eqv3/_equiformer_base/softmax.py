import torch


class SoftCap(torch.nn.Module):
    def __init__(self, cap):
        super().__init__()
        self.cap = cap

    def forward(self, inputs):
        return torch.tanh(inputs / self.cap) * self.cap

    def __repr__(self):
        return f"{self.__class__.__name__}(cap={self.cap})"


class GraphSoftmax(torch.nn.Module):
    def __init__(self, eps=1e-16, exp_dropout=0.0, softcap=None):
        super().__init__()
        self.eps = eps
        self.exp_dropout = exp_dropout
        self.dropout = torch.nn.Dropout(exp_dropout) if self.exp_dropout > 0.0 else torch.nn.Identity()
        self.softcap = SoftCap(cap=softcap) if softcap is not None else torch.nn.Identity()

    def forward(self, src, index=None, ptr=None, num_nodes=None, dim=0, exp_rescale=None):
        src = self.softcap(src)
        if index is None:
            raise NotImplementedError('GraphSoftmax requires index tensor.')
        n = int(num_nodes) if num_nodes is not None else (int(index.max().item()) + 1 if index.numel() > 0 else 0)
        idx_exp = index.view((-1,) + (1,) * (src.dim() - 1)).expand_as(src)
        src_max = src.detach().new_full((n,) + src.shape[1:], -1e9)
        src_max.scatter_reduce_(0, idx_exp, src.detach(), reduce='amax', include_self=True)
        out = (src - src_max.index_select(0, index)).exp()
        if exp_rescale is not None:
            out = out * exp_rescale
        out = self.dropout(out)
        out_sum = out.new_full((n,) + out.shape[1:], self.eps)
        out_sum.index_add_(0, index, out)
        return out / out_sum.index_select(0, index)

    def extra_repr(self):
        return f'eps={self.eps}'
