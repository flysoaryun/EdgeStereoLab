"""Sample timestamp-matched RealSense IR pairs from a ROS1 bag or Cerberus prefix."""

from pathlib import Path
from io import BytesIO
from rosbags.rosbag1 import Reader
from rosbags.rosbag1.reader import Header, read_uint32, ReaderError
from rosbags.typesys import Stores, get_typestore
import argparse, csv, shutil
import cv2, numpy as np

store = get_typestore(Stores.ROS1_NOETIC)


def records(f, partial=False):
    while f.peek(1) if hasattr(f, "peek") else f.tell() < len(f.getbuffer()):
        try:
            h = Header.read(f)
            n = read_uint32(f)
        except ReaderError:
            if partial:
                break
            raise
        payload = f.read(n)
        if len(payload) != n:
            if partial:
                break
            raise ValueError("Incomplete payload")
        yield h, payload


def messages(path, topics):
    if path.suffix == ".prefix":
        with path.open("rb") as f:
            assert f.readline() == b"#ROSBAG V2.0\n"
            mapping = {}
            for h, data in records(f, True):
                if h.get_uint8("op") != 5:
                    continue
                if h["compression"] != b"none":
                    raise ValueError("Provide the full bag for compressed recordings")
                for hdr, msg in records(BytesIO(data)):
                    i = hdr.get_uint32("conn")
                    if hdr.get_uint8("op") == 7:
                        mapping[i] = hdr["topic"].decode()
                    elif hdr.get_uint8("op") == 2 and mapping.get(i) in topics:
                        yield topics.index(mapping[i]), "sensor_msgs/msg/Image", msg
    else:
        with Reader(path) as r:
            streams = [c for c in r.connections if c.topic in topics]
            if {c.topic for c in streams} != set(topics):
                raise ValueError("Missing one or both IR streams")
            for c, _, msg in r.messages(connections=streams):
                yield topics.index(c.topic), c.msgtype, msg


def image(m):
    if hasattr(m, "format"):
        return cv2.imdecode(m.data, cv2.IMREAD_GRAYSCALE)
    if m.encoding.lower() not in ("mono8", "8uc1"):
        raise ValueError(m.encoding)
    return m.data.reshape(m.height, m.step)[:, : m.width]


def sample(args):
    if args.hz <= 0 or args.left == args.right:
        raise ValueError("Check --hz and topics")
    pending = [{}, {}]
    counts = [0, 0]
    last = None
    matched = kept = 0
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "pairs.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["sequence", "stamp_ns", "left", "right", "width", "height"])
        for k, typ, data in messages(args.bag, [args.left, args.right]):
            m = store.deserialize_ros1(data, typ)
            t = m.header.stamp.sec * 10**9 + m.header.stamp.nanosec
            if t <= 0:
                raise ValueError("Missing sensor timestamp")
            counts[k] += 1
            pending[k][t] = m
            if len(pending[k]) > 80:
                pending[k].pop(next(iter(pending[k])))
            if t not in pending[1 - k]:
                continue
            pair = [p.pop(t) for p in pending]
            matched += 1
            if last is not None and t - last < 1e9 / args.hz:
                continue
            a, b = map(image, pair)
            if (
                a is None
                or b is None
                or a.shape != b.shape
                or a.shape[0] < 240
                or a.shape[1] < 424
            ):
                raise ValueError("Bad image dimensions")
            if shutil.disk_usage(args.out).free < 2 * 1024**3:
                raise OSError("Under 2 GiB free")
            names = [f"{t}_{side}.png" for side in ("left", "right")]
            for name, im in zip(names, [a, b]):
                if not cv2.imwrite(str(args.out / name), im):
                    raise IOError(name)
            w.writerow([args.bag.stem, t, *names, a.shape[1], a.shape[0]])
            kept += 1
            last = t
    print(args.bag.name, "left/right", counts, "paired", matched, "saved", kept)
    if not matched:
        raise ValueError("No exact stereo timestamps, inspect bag first")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bag", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--hz", type=float, default=2)
    for side, n in [("left", 1), ("right", 2)]:
        p.add_argument("--" + side, default=f"/camera_forward/infra{n}/image_rect_raw")
    sample(p.parse_args())
