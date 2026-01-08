import model
import torch

#sou_model_file = 'OurModel_notion/epoch-300-checkpoint.pth'
sou_model_file = 'epoch-10-checkpoint.pth'
output_file = 'Teamodel.pth'

model = model.self_net()
state_dict = torch.load(sou_model_file)
model.load_state_dict(state_dict['state_dict'])
torch.save(model.state_dict(),output_file)