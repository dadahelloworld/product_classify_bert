"""
    希望实现一个全能训练类
"""

import time
from dataclasses import dataclass
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import BertForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
from configuration import config
from preprocess.dataset import get_dataloader, get_dataset


# class Training_Config:
#     """专门存放训练过程中的超参数"""
#     def __init__(self,lr=5e-5,batch_size=16,epochs=10):
#         self.lr = lr
#         self.batch_size = batch_size
#         self.epochs = epochs
@dataclass
class Training_Config:
    epochs:int = 10
    learning_rate:float = 5e-5
    batch_size:int = 16
    output_dir:str = './'
    log_dir: str = "./"
    save_step:int = 20
    early_stop_metric:str="loss"
    patience:int=3
    amp_enabled:bool=True




class Trainer:
    def __init__(self,device,
                 model,
                 valid_dataset,
                 compute_metric,
                 collate_fn,
                 train_dataset=None,
                 training_config=Training_Config()):
        # 设备
        self.device =device
        # 模型
        self.model = model.to(device)
        # 数据
        self.train_dataset = train_dataset
        self.valid_dataset= valid_dataset
        # 数据整理器
        self.collate_fn = collate_fn

        # 评估函数
        self.compute_metric = compute_metric
        # 优化器
        self.optimizer = torch.optim.Adam(model.parameters(),lr=training_config.learning_rate)
        # 训练超参数
        self.training_config = training_config

        # 全局的step
        self.step = 0

        # tensorboard
        self.writer = SummaryWriter(str(Path(self.training_config.log_dir)/time.strftime("%Y-%m-%d_%H-%M-%S")))

        # 早停
        self.early_stop_count = 0
        ## 最优分数
        self.best_score = -float("inf")

        # amp
        self.scalar = torch.amp.GradScaler("cuda",enabled=training_config.amp_enabled)



    def _get_dataloader(self,dataset):
        """根据数据集获取对应的dataloader"""
        dataset.set_format(type="torch")
        generator = torch.Generator()
        generator.manual_seed(42)
        return DataLoader(dataset = dataset,
                          batch_size=self.training_config.batch_size,
                          shuffle=True,
                          collate_fn=self.collate_fn,
                          generator=generator)

    def train(self):
        """训练"""
        # 检查点加载，如果有检查点，加载，如果没有，从头开始训练
        self._load_checkpoint()
        current_step = 0
        dataloader = self._get_dataloader(self.train_dataset)
        for epoch in range(1,1+self.training_config.epochs):
            for batch in tqdm(dataloader,desc=f"EPOCH:{epoch}"):
                current_step += 1
                if current_step <= self.step:
                    continue

                self.step += 1
                loss = self._train_one_batch(batch)
                if self.step % self.training_config.save_step ==0:
                    # 保存检查点
                    self._save_checkpoint()
                    # 记录loss
                    self.writer.add_scalar("LOSS",loss,self.step)

                    # 早停

                    # 1、验证评估->（验证集）评估指标
                    metrics = self.evaluate()

                    # Evaluation: loss:0.12 | accuracy:0.90 | f1:0.88
                    metric_str = " | ".join([f"{k}:{v:.4f}" for k,v in metrics.items()])
                    tqdm.write(f"Evaluation: {metric_str}")

                    # 2、根据评估指标做早停判断
                    if self._should_early_stop(metrics):
                        return

                    # 判断是否保存模型
                    # if loss < self.loss:
                    #     self.loss = loss
                    #     # 保存模型
                    #     tqdm.write("保存模型")
                    #     self.model.save_pretrained(self.training_config.output_dir)


    def _train_one_batch(self, batch):
        """训练一个批次"""
        self.model.train()
        # 把数据放到设备上
        inputs = {k:v.to(self.device) for k,v in batch.items()}
        with torch.autocast(device_type=self.device.type,dtype=torch.float16,
                            enabled=self.training_config.amp_enabled):
            # 前向传播
            outputs = self.model(**inputs)
            # 拿到loss
            loss = outputs.loss
        # 反向传播
        self.scalar.scale(loss).backward()
        # 更新参数
        self.scalar.step(self.optimizer)
        # 更新缩放系数
        self.scalar.update()
        # 梯度清零
        self.optimizer.zero_grad()

        return loss.item()

    def evaluate(self):
        """验证评估"""
        self.model.eval()

        total_loss = 0
        all_predictions = []
        all_labels = []

        dataloader = self._get_dataloader(self.valid_dataset)
        for  batch in tqdm(dataloader,desc="Evaluation"):
            inputs = {k:v.to(self.device) for k,v in batch.items()}
            with torch.no_grad():
                # 前向传播
                outputs = self.model(**inputs)
            # 拿到loss
            loss = outputs.loss
            total_loss += loss.item()

            # 预测值
            logits = outputs.logits # batch_size/num_classes
            predictions = torch.argmax(logits,dim=-1)
            all_predictions.extend(predictions.tolist())

            # 真实值
            labels = batch["labels"]
            all_labels.extend(labels.tolist())

        # 计算评估指标
        ## 平均loss
        loss = total_loss/len(dataloader)

        metrics = self.compute_metric(all_predictions,all_labels)

        return {"loss":loss,**metrics}

    def _should_early_stop(self, metrics)->bool:
        """做早停判断"""
        # metric:{"accuracy":0.9,"precision":0.88,"f1":0.85}
        metric = metrics[self.training_config.early_stop_metric] # 拿到用户的评估指标
        # 定义一个统一的分数（分数越大模型效果越好）
        score = -metric if self.training_config.early_stop_metric=="loss" else metric
        if score > self.best_score:
            tqdm.write("保存模型...")
            self.best_score = score
            self.early_stop_count = 0
            self.model.save_pretrained(self.training_config.output_dir)
            return False
        else:
            self.early_stop_count += 1
            if self.early_stop_count > self.training_config.patience:
                tqdm.write("早停")
                return True
            else:
                return False

    def _save_checkpoint(self):
        """
        保存检查点：

        # 1、模型权重
        # 2、优化器
        # 3、全局step
        # 4、early_stop_count
        # 5、best_score
        # 6、scalar
        :return:
        """
        checkpoint={
            "model":self.model.state_dict(),
            "opt":self.optimizer.state_dict(),
            "step":self.step,
            "count":self.early_stop_count,
            "score":self.best_score,
            "scalar":self.scalar.state_dict()
        }
        file_name = str(config.MODELS_DIR/"checkpoint"/"checkpoint.pt")
        torch.save(checkpoint,file_name)

    def _load_checkpoint(self):
        path = config.MODELS_DIR/"checkpoint"/"checkpoint.pt"
        if path.exists():
            tqdm.write("发现检查点继续训练")
            checkpoint = torch.load(path)
            # {
            #     "model": self.model.state_dict(),
            #     "opt": self.optimizer.state_dict(),
            #     "step": self.step,
            #     "count": self.early_stop_count,
            #     "score": self.best_score,
            #     "scalar": self.scalar.state_dict()
            # }
            self.model.load_state_dict(checkpoint["model"])
            self.optimizer.load_state_dict(checkpoint["opt"])
            self.step = checkpoint["step"]
            self.early_stop_count = checkpoint["count"]
            self.best_score = checkpoint["score"]
            self.scalar.load_state_dict(checkpoint['scalar'])
        else:
            tqdm.write("未发现检查点重新训练")



def train():
    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 模型
    ## 读取labels.txt
    with open(config.MODELS_DIR/'labels.txt',"r",encoding="utf-8") as f:
        # all_labels = [line.strip() for line in f.readlines()]
        all_labels = f.read().split("\n")
    id2label = {index:label for index,label in enumerate(all_labels)}
    label2id = {label:index for index,label in enumerate(all_labels)}

    model = BertForSequenceClassification.from_pretrained(config.PRETRAINED_DIR/'bert-base-chinese',
                                                          num_labels=len(all_labels),
                                                          id2label=id2label,
                                                          label2id=label2id)
    # 分词器
    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_DIR/'bert-base-chinese')


    # 数据
    train_dataset = get_dataset("train")
    valid_dataset = get_dataset("valid")

    collate_fn = DataCollatorWithPadding(tokenizer,padding=True,return_tensors="pt")


    # 评估函数
    def compute_metric(predictions,labels)->dict: # {"accuracy":0.9,"precision":0.88,"f1":0.85}
        accuracy = accuracy_score(labels,predictions)
        f1 = f1_score(labels,predictions,average="weighted")
        return {"accuracy":accuracy,"f1":f1}

    # 超参数
    training_config = Training_Config(output_dir=config.MODELS_DIR,log_dir=config.LOGS_DIR)



    trainer = Trainer(
        device = device,
        model= model,
        train_dataset=train_dataset,
        valid_dataset = valid_dataset,
        compute_metric = compute_metric,
        collate_fn = collate_fn,
        training_config=training_config
    )


    trainer.train()

if __name__ == '__main__':
    train()

