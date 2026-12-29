"""用合成输入复核无标签校准、落盘和重放，绝不读取真实工程。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
from io import StringIO
import unittest
import numpy as np

from run_shift01 import (load_input, write_normal, write_scores, save_npz, ROWS,
                         read_state, pair)
from shift01 import (predict, stage_pair, mean_A)


def make(path, dataset, role, n, seed):
    rng = np.random.default_rng(seed)
    g, channels, t = (4, 79, 54) if dataset == "hai" else (6, 51, 15)
    target = np.arange(t)[::-1]
    group = np.arange(channels) % g + 1
    # 这个函数只为接口构造样例，不在 B/T 估计任何参考参数。
    fields = {}
    r = rng.random((n, channels))
    d = rng.random((n, t))
    mu = np.full(t, 0.45)
    x = stage_pair(r, d, mu, target, group)
    for k in range(g):
        ids = np.flatnonzero(group == k+1)
        js = [i for i,j in enumerate(target) if j in ids]
        manual = sum(np.maximum(d[:,j]-mu[j],0.) for j in js)/len(ids)
        np.testing.assert_allclose(manual, x[:,k,1], rtol=1e-14, atol=1e-14)
    if dataset == "hai":
        fields["D2"] = x[:,:,1]*.6
    idx = np.arange(n)
    save_npz(path, dataset=dataset, role=role, seg=idx // (n//2), row=idx+63,
             sec=idx+123, groups=np.arange(g)+1, R=x[:,:,0], D3=x[:,:,1], **fields)


class Flow(unittest.TestCase):
    def test_both_shapes_and_frozen_replay(self):
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            for ds in ("hai","swat"):
                root = Path(temp)/ds
                root.mkdir()
                a, b, t = [root/(s+".npz") for s in ("A","B","T")]
                for seed,(path,role,n) in enumerate([(a,"A",2361),(b,"B",2405),(t,"T",4201)]):
                    make(path,ds,role,n,seed)
                methods = list(ROWS) if ds == "hai" else list(ROWS)[:-1]
                f,o = root/"states",root/"result"
                write_normal(ds,a,b,f,methods)
                write_scores(ds,t,f,o,methods)
                x = load_input(t,ds,"T")
                for k in methods:
                    st = read_state(f,k,x["groups"],ds)
                    v = predict(pair(x,ROWS[k][0]),x["starts"],st)
                    with np.load(o/(k+".npz")) as d:
                        for key,arr in zip(("score","flag","J"),v):
                            np.testing.assert_array_equal(d[key],arr)
                with self.assertRaises(FileExistsError):
                    write_normal(ds,a,b,f,methods)

    def test_schema_no_labels_or_role_swap(self):
        with TemporaryDirectory() as temp:
            t = Path(temp)/"T.npz"
            make(t,"hai","T",999,123)
            with self.assertRaises(ValueError):
                load_input(t,"hai","A")
            with np.load(t,allow_pickle=False) as data:
                save_npz(t.with_name("bad.npz"),**dict(data),labels=np.zeros(999))
            with self.assertRaises(ValueError):
                load_input(t.with_name("bad.npz"),"hai","T")

    def test_nonsquare_stage_map(self):
        r=np.arange(42).reshape(7,6)
        d=np.arange(21).reshape(7,3)
        x=stage_pair(r,d,mean_A(d[:3]),[1,4,3],[1,1,2,1,2,3])
        np.testing.assert_allclose(x[:,0,1],(np.maximum(0,d[:,0]-3)+np.maximum(0,d[:,2]-5))/3)
        np.testing.assert_array_equal(x[:,2,1],0.)


if __name__ == "__main__":
    unittest.main()
