from pathlib import Path
import torch, sys

D = Path(__file__).resolve().parent
root = D.parent
sys.path.insert(0, str(root / "sources/s2m2/src"))
from s2m2.core.model.s2m2 import S2M2

net = S2M2(128, 1, 1, use_positivity=True, refine_iter=3).eval()
net.my_load_state_dict(
    torch.load(
        root / "weights/s2m2_CH128NTR1.pth", map_location="cpu", weights_only=True
    )["state_dict"]
)
file = root / "models/s2m2_s_544x256.onnx"
if not file.exists():
    t = torch.zeros(1, 3, 256, 544, dtype=torch.float32)
    torch.onnx.export(
        net,
        (t, t.clone()),
        str(file),
        dynamo=True,
        opset_version=18,
        input_names=["left", "right"],
        output_names=["disp", "occ", "conf"],
        external_data=False,
    )
