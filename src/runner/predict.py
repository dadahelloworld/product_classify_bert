"""
    实现了一个predictor类，完成通用的预测逻辑
"""
import torch
from transformers import BertForSequenceClassification, AutoTokenizer
from configuration import config

class Predictor:
    def __init__(self,device,model,tokenizer):
        self.device = device
        self.model = model.to(device)
        self.tokenizer = tokenizer
    
    def predict(self,text: str | list):
        """
        前向传播
        text ：str | list
        一条数据：str，一批：list
        分词：tokenizer
        模型：训练好的模型
        device
        """
        is_str =  isinstance(text,str)
        
        if is_str:
            text = [text]
        
        # 分词处理
        inputs = self.tokenizer(text,padding=True,truncation=True,return_tensors="pt")
        
        inputs = {k:v.to(self.device) for k,v in inputs.items()}
        
        # 前向传播
        outputs = self.model(**inputs)
        logits = outputs.logits # len(text) ,num_classes
        predictions = torch.argmax(logits,dim = -1)
        
        # 拿预测结果
        results = [self.model.config.id2label[prediction] for prediction in predictions.tolist()]

        if is_str:
            return results[0]
        else:
            return results


def predict():
    # 设备
    device = torch.device("cuda"  if torch.cuda.is_available() else "cpu")

    # model
    model = BertForSequenceClassification.from_pretrained(config.MODELS_DIR)

    # tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_DIR/'bert-base-chinese')

    predictor = Predictor(
        device=device,
        model=model,
        tokenizer=tokenizer
    )

    res1 = predictor.predict("旺仔特浓小馒头210g")
    res2 = predictor.predict(["脉动水蜜桃味1L","齐心Comix40ml红色快干清洁印油办公文具B3713"])

    print(res1)
    print(res2)

        