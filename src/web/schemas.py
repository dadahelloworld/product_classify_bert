from pydantic import BaseModel

class Title(BaseModel):
    """商品标题类"""
    name: str | list


class Category(BaseModel):
    """预测分类"""
    name: str | list