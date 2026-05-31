import argparse

def main():
    parser = argparse.ArgumentParser(description="商品标题分类器 CLI")
    parser.add_argument(
        "action",
        choices=["process", "train", "evaluate", "predict", "serve"],
        help="操作类型：process | train | evaluate | predict | serve"
    )
    args = parser.parse_args()

    if args.action == "process":
        from preprocess.process import process
        process()

    elif args.action == "train":
        from runner.train import train
        train()

    elif args.action == "evaluate":
        from runner.evaluate import evaluate
        evaluate()

    elif args.action == "predict":
        from runner.predict import predict
        predict()

    elif args.action == "serve":
        from web.app import server
        server()

    else:
        print("未知操作类型，请选择：process / train / evaluate / predict / serve")

if __name__ == "__main__":
    main()
