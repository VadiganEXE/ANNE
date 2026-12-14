import json,struct,tempfile,unittest
from pathlib import Path
import numpy as np
from anne.checkpoint import write_safetensors_atomic

def make_file(path):
    hdr={"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},
         "b":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}}
    raw=json.dumps(hdr,separators=(",",":")).encode()
    raw+=b" "*((8-len(raw)%8)%8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q",len(raw))); f.write(raw)
        f.write(np.array([1,2],dtype="<f4").tobytes())
        f.write(np.array([3,4],dtype="<f4").tobytes())

class WriterTests(unittest.TestCase):
    def test_patch_does_not_modify_base(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td)/"base.safetensors"; out=Path(td)/"out.safetensors"
            make_file(base); before=base.read_bytes()
            report=write_safetensors_atomic(base,out,{"a":np.array([9,8])})
            self.assertEqual(base.read_bytes(),before)
            self.assertEqual(report["patched_tensor_count"],1)
            self.assertEqual(out.stat().st_size,base.stat().st_size)
    def test_rejects_bad_shape_and_unknown_key(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td)/"base.safetensors"; make_file(base)
            with self.assertRaises(ValueError):
                write_safetensors_atomic(base,Path(td)/"x",{"a":np.zeros((2,1))})
            with self.assertRaises(KeyError):
                write_safetensors_atomic(base,Path(td)/"y",{"x":np.zeros(2)})
    def test_no_clobber_default(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td)/"base.safetensors"; out=Path(td)/"out.safetensors"
            make_file(base); out.write_bytes(b"preserve")
            with self.assertRaises(FileExistsError):
                write_safetensors_atomic(base,out,{"a":np.zeros(2)})
            self.assertEqual(out.read_bytes(),b"preserve")

if __name__=="__main__": unittest.main()
