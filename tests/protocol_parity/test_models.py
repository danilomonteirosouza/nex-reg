from nexreg.models.training import hp_grid
from nexreg.protocols.granite.constants import BACKGROUND_SIZES,PAPER_ALPHA,CODE_ALPHA

def test_grids_key_values():
    g=hp_grid("bike","rf"); assert g["n_estimators"]==list(range(100,500,50)); assert g["max_depth"][-1] is None
    m=hp_grid("bike","mlp"); assert (30,15) in m["hidden_layer_sizes"]

def test_protocol_constants():
    assert BACKGROUND_SIZES["gbt"]==(1000,2000); assert PAPER_ALPHA==.01 and CODE_ALPHA==.05
