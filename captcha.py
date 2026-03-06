import torch
import os
import time
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset,DataLoader
import torchvision.transforms as transforms
import torch.nn.functional as F

#超参数设置
learning_rate=0.00006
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
num_epochs=3


device=torch.device('cuda'if torch.cuda.is_available()else 'cpu')
# 将字符串转为one-hot编码的函数
def to_one_hot(x):
    # 字符列表：0-9（10个）+ a-z（26个）+ A-Z（26个）= 62个字符
    char_list = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
                 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j',
                 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't',
                 'u', 'v', 'w', 'x', 'y', 'z', 'A', 'B', 'C', 'D',
                 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N',
                 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
    
    char_num = []
    # 遍历元组中的每个字符串及其字符
    for s in x:
        for c in s:
            char_num.append(char_list.index(c))  
    
    batch_size = len(x)
    result_length = 310 * batch_size
    result = [0 for _ in range(result_length)]  
    
    # 填充one-hot编码
    for j in range(len(char_num)):
        char_idx = char_num[j]  
        pos = char_idx + j * 62  
        result[pos] = 1
    
    return torch.Tensor(result).view(batch_size,-1) 


transform=transforms.Compose([
    transforms.Resize((w,h)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.7152],
        std=[0.3134]
    )
])

class Mydata(Dataset):
    def __init__(self,file_path,transform=None):
        self.file_path=file_path
        self.transform=transform
        self.image=os.listdir(self.file_path)
        self.labels=[]
    def __len__(self):
        return len(self.image)
    def __getitem__(self, index):
        name=self.image[index]
        complete_name=os.path.join(self.file_path,name)
        img=Image.open(complete_name).convert('L')
        for i in self.image:
            self.labels.append(i.split('.')[0])
        label=self.labels[index]
        
        if self.transform:
            img=self.transform(img)

        return img,label
dataset=Mydata(
    file_path=file_path,
    transform=transform
               )
    

data=DataLoader(
    dataset=dataset,
    shuffle=True,
    batch_size=batch_size
)


#展开尺寸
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
    
model=Captcha()
model.to(device)
optimizer=torch.optim.Adam(model.parameters(),learning_rate)
criterion=nn.CrossEntropyLoss()
model.train()
for epoch in range(num_epochs):
    running_loss=0.0
    start_time=time.time()
    for batch_times,(data_org,label) in enumerate(data):
    
        label=to_one_hot(label)
        label.to(device)
        data_org.to(device)
        output=model(data_org)
        loss=criterion(output,label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss+=loss.item()
        
    end_time=time.time()
    print(f"--- Time_consuming:{end_time-start_time}  ERT:{(end_time-start_time)*(num_epochs-1-epoch)}  ---")

    avg_loss=running_loss/batch_size
    print(f"Epoch[{epoch+1}/{num_epochs}] Average Loss:{avg_loss:.4f}")
    print(device)

#torch.save(model,r"D:\model\captcha_complete.pth")









        
