"""
    处理http请求，post
"""
import torch
import uvicorn
from fastapi import FastAPI
from transformers import BertForSequenceClassification, AutoTokenizer

from configuration import config
from runner.predict import Predictor
from web.schemas import Title, Category
from web.service import Title_Predict

app = FastAPI(description="商品标题分类预测")


# 创建Predictor类
# 设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# model
model = BertForSequenceClassification.from_pretrained(config.MODELS_DIR)

# tokenizer
tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_DIR / 'bert-base-chinese')

predictor = Predictor(
    device=device,
    model=model,
    tokenizer=tokenizer
)
# 创建一个标题分类类别
title_predict = Title_Predict(predictor)


@app.post("/product_classify")
def get_classify(title:Title)->Category:

    res = title_predict.predict(title.name)

    return  Category(name=res)


def server():
    uvicorn.run("web.app:app",host="0.0.0.0",port=8000)

if __name__ == '__main__':
    server()