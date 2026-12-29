"""CH4-SHIFT-01 无标签评分入口。先 freeze，后 score。适配和正式评价交本地仓库完成。
示例见随包任务书。文件均以独占新建方式写入，不覆盖。"""
import argparse
from pathlib import Path
import numpy as np

from shift01 import (
    Background, Frozen, fit_background, freeze, predict, starts_from_keys,
)

ROWS = {
    "stage_REC": ("REC", "static"),
    "S3_constant": ("D3", "static"),
    "S3_free": ("D3", "free"),
    "S3_own": ("D3", "own"),
    "S3_catchup": ("D3", "catchup"),
    "S3_joint": ("D3", "joint"),
    "REC_own": ("REC", "own"),
    "S2_joint": ("D2", "joint"),
}
SCHEMA = "CH4-SHIFT-01-v1"


def load_input(path, dataset, role):
    with np.load(path, allow_pickle=False) as npz:
        need = {"dataset", "role", "seg", "row", "sec", "groups", "R", "D3"}
        if not need.issubset(npz.files) or set(npz.files) - need - {"D2"}:
            raise ValueError(f"{path} 输入字段与任务书不符，禁止携带标签和事件")
        d = {k: npz[k] for k in npz.files}
    if d["role"].item() != role or d["dataset"].item() != dataset:
        raise ValueError("子集角色或数据集不匹配")
    groups = d["groups"]
    if groups.dtype.kind not in "iu" or groups.ndim != 1 or not np.array_equal(groups, np.unique(groups)):
        raise ValueError("工段标识须为升序唯一整数")
    if dataset == "swat" and "D2" in d:
        raise ValueError("SWaT 无 S2 授权输入")
    s = starts_from_keys(d["seg"], d["row"], d["sec"])
    for k in ("R", "D3", "D2"):
        if k in d and (d[k].shape != (len(s), len(groups)) or d[k].dtype != np.float64
                       or np.any(d[k] < 0) or not np.isfinite(d[k]).all()):
            raise ValueError(f"{k} 须为有限非负的 float64 工段分量")
    d["starts"] = s
    return d


def pair(d, kind):
    return np.stack([d["R"], np.zeros_like(d["R"]) if kind == "REC" else d[kind]], axis=2)


def save_npz(path, **arrays):
    with path.open("xb") as fh:
        np.savez(fh, **arrays)


def write_normal(dataset, a_path, b_path, out, requested):
    a, b = load_input(a_path, dataset, "A"), load_input(b_path, dataset, "B")
    if not np.array_equal(a["groups"], b["groups"]):
        raise ValueError("A/B 工段不一致")
    out.mkdir(exist_ok=False, parents=True)
    for name in requested:
        kind, mode = ROWS[name]
        xa, xb = pair(a, kind), pair(b, kind)
        bg = fit_background(xa, a["starts"])
        st = freeze(xa, a["starts"], xb, b["starts"], mode, bg)
        save_npz(out / (name+".npz"), schema=SCHEMA, dataset=dataset, groups=a["groups"],
                 method=name, mode=mode, center=bg.center, limit=bg.limit, ref=st.ref,
                 tau=st.tau, cuts=st.cuts, b_gt=st.b_alarms, b_eq=st.b_equal, b_n=st.b_count)
        print(f"{dataset} {name} tau={st.tau:.14g} B_gt={st.b_alarms}/{st.b_count} B_eq={st.b_equal}")


def read_state(out, name, groups, dataset):
    with np.load(out / (name+".npz"), allow_pickle=False) as d:
        if (d["schema"].item() != SCHEMA or d["dataset"].item() != dataset
                or d["method"].item() != name or d["mode"].item() != ROWS[name][1]
                or not np.array_equal(groups, d["groups"])):
            raise ValueError("冻结状态的版本、方法、数据集或工段不一致")
        return Frozen(Background(d["center"], d["limit"]), d["mode"].item(),
                      d["ref"], float(d["tau"].item()), d["cuts"], int(d["b_gt"].item()),
                      int(d["b_eq"].item()), int(d["b_n"].item()))


def write_scores(dataset, t_path, states, out, requested):
    t = load_input(t_path, dataset, "T")
    out.mkdir(exist_ok=False, parents=True)
    save_npz(out / "keys.npz", **{k:t[k] for k in ["seg","row","sec","starts","groups"]})
    s3 = [k for k in requested if ROWS[k][0] == "D3"]
    locked = read_state(states, "S3_constant", t["groups"], dataset).cuts if s3 else None
    for name in requested:
        state = read_state(states, name, t["groups"], dataset)
        kind = ROWS[name][0]
        score, flag, j = predict(pair(t, kind), t["starts"], state)
        extra = {}
        if kind == "D3":
            extra["locked_flag"] = np.any(j > locked, axis=1)
        save_npz(out / (name+".npz"), method=name, dataset=dataset,
                 J=j, score=score, flag=flag, **extra)
        print(f"{dataset} {name} n={len(score)} alarms={int(flag.sum())}")
    order = ["S3_free", "S3_own", "S3_joint", "S3_constant"]
    order = [k for k in order if k in s3]
    for a, b in zip(order, order[1:]):
        with np.load(out/(a+".npz")) as x, np.load(out/(b+".npz")) as y:
            if np.any(x["J"] > y["J"] + 1e-12):
                raise ArithmeticError(f"{a} > {b} 超出理论界限")
            if np.any(x["locked_flag"] & ~y["locked_flag"]):
                raise ArithmeticError(f"{a} 与 {b} 共同限值报警不嵌套")


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "score"])
    parser.add_argument("dataset", choices=["hai", "swat"])
    parser.add_argument("--a", type=Path)
    parser.add_argument("--b", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--states", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--only", choices=["s2", "main"], default="main")
    args = parser.parse_args()
    if args.only == "s2" and args.dataset != "hai":
        parser.error("只允许 HAI21 S2 同构对照")
    rows = ["S2_joint"] if args.only == "s2" else [k for k in ROWS if k != "S2_joint"]
    if args.action == "freeze":
        if not args.a or not args.b or args.test or args.states:
            parser.error("freeze 只需 --a --b --out")
        write_normal(args.dataset, args.a, args.b, args.out, rows)
    else:
        if not args.test or not args.states or args.a or args.b:
            parser.error("score 只需 --test --states --out")
        write_scores(args.dataset, args.test, args.states, args.out, rows)


if __name__ == "__main__":
    cli()
