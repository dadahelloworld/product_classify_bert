"""
    数据预处理
"""

from datasets import load_dataset, ClassLabel
from openpyxl.formula import tokenizer
from transformers import AutoTokenizer

from configuration import config

def process():
    """数据预处理"""
    # 1.加载数据集
    dataset_dict=load_dataset('csv',data_files={
        'train':str(config.RAW_DATA_DIR/'train.txt'),
        'test': str(config.RAW_DATA_DIR / 'test.txt'),
        'valid': str(config.RAW_DATA_DIR / 'valid.txt'),
    },delimiter='\t')


    # 2.数据清洗
    dataset_dict=dataset_dict.filter(lambda x:x["label"] is not None and x["text_a"] is not None)

    # 3.处理 label（分类标签）
    all_labels=sorted(set(dataset_dict['train']['label']))
    #dataset_dict=dataset_dict.class_encode_column('label')
    dataset_dict=dataset_dict.cast_column('label',str)
    dataset_dict.cast_column('label',ClassLabel(names=all_labels))
    # 保存all_labels
    with open(config.MODELS_DIR/'labels.txt','w',encoding='utf-8') as f:
        f.write('\n'.join(all_labels))


    #4.处理商品标题 text_a
    ## 4.1 加载分词器
    tokenizer=AutoTokenizer.from_pretrained(config.PRETRAINED_DIR/'bert-base-chinese')
    ## 4.2 定义分词器函数
    def tokenize(batch):
        inputs=tokenizer(batch['text_a'],truncation=True,return_token_type_ids=False)
        inputs['labels']=batch['label']
        return inputs

    dataset_dict=dataset_dict.map(tokenize,batched=True,remove_columns=['text_a','label'])

    # 5.保存数据
    dataset_dict.save_to_disk(config.PROCESSED_DATA_DIR)



if __name__ == '__main__':
    process()