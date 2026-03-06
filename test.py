
import torch
import os
import time
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset,DataLoader
import torchvision.transforms as transforms
import torch.nn.functional as F


learning_rate=0.0003
batch_size=48
hidden=920
file_path=r"D:\captcha_five\samples"
fk_size=3
sk_size=3
out_feature_f=16
out_feature_s=64
pooling_f=2
pooling_s=2
w=192
h=48
num_epochs=50
transform=transforms.Compose([
    transforms.Resize((w,h)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.7152],
        std=[0.3134]
    )
])

w_t=int(w/pooling_f/pooling_s)
h_t=int(h/pooling_f/pooling_s)

class Captcha(nn.Module):
    def __init__(self,w_t=w_t,h_t=h_t,fk_size=fk_size,sk_size=sk_size,out_feature_f=out_feature_f,out_feature_s=out_feature_s,pooling_f=pooling_f,pooling_s=pooling_s,hidden=hidden):
        super().__init__()
        self.con1=nn.Conv2d(1,out_feature_f,kernel_size=fk_size,stride=1,padding=1)
        self.maxp1=nn.MaxPool2d(pooling_f)
        self.con2=nn.Conv2d(out_feature_f,out_feature_s,kernel_size=sk_size,stride=1,padding=1)
        self.maxp2=nn.MaxPool2d(pooling_s)
        self.fc1=nn.Linear(w_t*h_t*out_feature_s,hidden)
        self.fc2=nn.Linear(hidden,310)
    def forward(self,x):
        x=F.leaky_relu(self.con1(x))
        x=self.maxp1(x)
        x=F.leaky_relu(self.con2(x))
        x=self.maxp2(x)
        x=x.view(-1,w_t*h_t*out_feature_s)
        x=F.leaky_relu(self.fc1(x))
        x=self.fc2(x)
        return x



model_path=r"D:\model\captcha_complete.pth"
model=Captcha()

model=torch.load(model_path,weights_only=False)
lists=['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
model.eval()
root_dir=r"D:\captcha_five\samples"

def ergodic(root_dir):
    name_list=os.listdir(root_dir)
    num_all=right_num=0
    for i in name_list:
        str_right=i.split('.')[0]
        fpath=os.path.join(root_dir,i)
        d=Image.open(fpath).convert('L')
        d=transform(d)
        r=[]
        with torch.no_grad():
            predict=model(d)
            predict=predict.tolist()
            for i in range(5):
                n=predict[0][62*i:62*(1+i)]
                ry=n.index(max(n))
                r.append(ry)
            str=""
            num_all+=1
            for h in r:
                str+=lists[h]
            
            print(str,str_right)
            if str==str_right:
                right_num+=1
    print(f"正确率为{(right_num/num_all):.4f}")
if __name__=='__main__':
    ergodic(root_dir=root_dir)
    
