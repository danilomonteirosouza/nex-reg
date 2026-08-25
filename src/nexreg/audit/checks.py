from __future__ import annotations
from pathlib import Path
import ast, hashlib, json
import numpy as np

def sha256_array(x): return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()

def fairness_audit(train_idx_a,test_idx_a,train_idx_b,test_idx_b,model_hash_a,model_hash_b,evidence_hash_a,evidence_hash_b,cap_a,cap_b):
    checks={
        "train_indices":np.array_equal(train_idx_a,train_idx_b),"test_indices":np.array_equal(test_idx_a,test_idx_b),
        "model":model_hash_a==model_hash_b,"explanations":evidence_hash_a==evidence_hash_b,"region_capacity":int(cap_a)==int(cap_b)}
    return {"pass":all(checks.values()),"checks":checks}

def architecture_audit(root: str|Path):
    root=Path(root); violations=[]
    core=root/"src/nexreg/methods/nex_reg"
    for p in core.rglob("*.py"):
        tree=ast.parse(p.read_text())
        for node in ast.walk(tree):
            if isinstance(node,(ast.Import,ast.ImportFrom)):
                names=[]
                if isinstance(node,ast.Import): names=[a.name for a in node.names]
                else: names=[node.module or ""]
                if any(n.startswith("nexreg.evaluation") for n in names): violations.append(str(p.relative_to(root)))
    return {"pass":not violations,"violations":violations}

def write_json(obj,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(obj,indent=2,default=str))
