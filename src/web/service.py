"""
    所有后端服务，业务逻辑
"""

class Title_Predict:
    def __init__(self,predictor):
        self.predictor = predictor

    def predict(self,text: str | list):
        return self.predictor.predict(text)