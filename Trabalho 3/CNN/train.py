"""Train ConvNeXtV2 + UperNet with BCE + Dice.

    python CNN/train.py --backbone convnextv2_tiny.fcmae_ft_in22k_in1k --epochs 30 --batch-size 4
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # for `common`
sys.path.insert(0, str(HERE))

from common.engine import base_args, run, seed_everything  # noqa: E402
from model import ConvNeXtV2UperNet  # noqa: E402

if __name__ == "__main__":
    p = base_args("ConvNeXtV2 + UperNet forgery segmentation")
    p.add_argument("--backbone", default="convnextv2_tiny.fcmae_ft_in22k_in1k",
                   help="any timm convnextv2_* (e.g. convnextv2_base.fcmae_ft_in22k_in1k_384)")
    p.add_argument("--channels", type=int, default=512, help="UperNet decoder width")
    p.add_argument("--drop-path", type=float, default=0.2)
    p.set_defaults(lr=1e-3)  # head 1e-3, encoder 1e-4
    args = p.parse_args()
    seed_everything(args.seed)
    model = ConvNeXtV2UperNet(args.backbone, pretrained=True, channels=args.channels,
                              drop_path_rate=args.drop_path)
    run(model, args, HERE)
