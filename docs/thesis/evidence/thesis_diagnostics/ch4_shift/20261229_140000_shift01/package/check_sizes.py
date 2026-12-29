"""可选，全尺寸合成工段矩阵的命令行重放。只测试尺寸与路径，非真实实验。"""
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from run_shift01 import save_npz


def main():
    root = Path(__file__).resolve().parent
    rng = np.random.default_rng(713)
    for ds, sizes in (("hai", (92067, 92067, 358488)), ("swat", (49468, 49469, 449793))):
        g = 4 if ds == "hai" else 6
        with TemporaryDirectory() as td:
            tmp = Path(td)
            for part, n in zip(("A","B","T"), sizes):
                ix = np.arange(n)
                seg = ix // (n//3+1)
                r = rng.exponential(size=(n,g))
                d = rng.exponential(.25, size=(n,g))
                if part == "T":
                    r[:,0] += 3.*ix/n
                    d[n//2:n//2+1024,0] += 5.
                extra = {"D2":d*.4} if ds == "hai" else {}
                save_npz(tmp/(part+".npz"), dataset=ds, role=part, seg=seg, row=ix,
                         sec=ix, groups=np.arange(g)+1, R=r, D3=d, **extra)
            for scope in (["main", "s2"] if ds=="hai" else ["main"]):
                start = [sys.executable, "-B", str(root/"run_shift01.py")]
                subprocess.run(start+["freeze",ds,"--a","A.npz","--b","B.npz","--out","f"+scope,
                                      "--only",scope],cwd=td,check=True,stdout=subprocess.DEVNULL)
                subprocess.run(start+["score",ds,"--test","T.npz","--states","f"+scope,
                                      "--out","o"+scope,"--only",scope],cwd=td,check=True,stdout=subprocess.DEVNULL)
                n_methods = 0
                for p in (tmp/("o"+scope)).glob("*.npz"):
                    if p.name == "keys.npz":
                        continue
                    with np.load(p,allow_pickle=False) as z:
                        assert z["score"].shape == (sizes[2],) and z["J"].shape == (sizes[2],g)
                        assert np.isfinite(z["score"]).all() and z["flag"].dtype.kind == "b"
                        n_methods += 1
                assert n_methods == (7 if scope=="main" else 1)
                print("SYNTHETIC ONLY", ds, scope, sizes, n_methods, "OK", flush=True)


if __name__ == "__main__":
    main()
