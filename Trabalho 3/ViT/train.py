"""Train SegFormer-B2 with BCE + Dice.

    python ViT/train.py --epochs 30 --batch-size 4
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # for `common`
sys.path.insert(0, str(HERE))

from common.engine import base_args, run, seed_everything  # noqa: E402
from model import SegFormerB2  # noqa: E402

if __name__ == "__main__":
    p = base_args("SegFormer-B2 forgery segmentation")
    p.add_argument("--checkpoint", default="nvidia/mit-b2")
    p.add_argument("--self-corr", action="store_true", help="self-correlation on the stride-8 features")
    p.set_defaults(lr=6e-4, weight_decay=0.01)  # head 6e-4, encoder 6e-5 (as in the paper)
    args = p.parse_args()
    seed_everything(args.seed)
    run(SegFormerB2(args.checkpoint, pretrained=True, self_corr=args.self_corr), args, HERE)
