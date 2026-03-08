import argparse
import os

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--mode", type=str, required=True,
                        help="train / predict / evaluate")

    args = parser.parse_args()

    if args.mode == "train":
        os.system("python src/train.py")

    elif args.mode == "predict":
        os.system("python src/predict.py")

    elif args.mode == "evaluate":
        os.system("python src/evaluate.py")

    else:
        print("Invalid mode")