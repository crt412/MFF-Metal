import torch
tmp = torch.load(r"E:\Desktop\teamodel\epoch-300-checkpoint.pth",map_location='cpu')
tmp.cpu()
torch.save(tmp, './new-epoch-300-checkpoint.ckpt')
