import torch
x = torch.ones(1,3,3)
y= torch.ones(1,3,3).cuda()
x=x.cuda()
print(x+y)
