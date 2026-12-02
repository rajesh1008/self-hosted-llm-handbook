import math
from pathlib import Path
import importlib.util
import pytest
from shlh.field.tracker import expected_distinct_experts, observed_distinct_experts, mixed_weight_bytes, moe_split, moe_params_read

spec = importlib.util.spec_from_file_location('inspect_config',Path(__file__).resolve().parents[1]/'labs/ch05/inspect_config.py')
config = importlib.util.module_from_spec(spec); spec.loader.exec_module(config)

def test_independent_and_correlated_routes():
    assert expected_distinct_experts([.25]*8,4)==5.46875
    assert observed_distinct_experts([[0,1],[2,3],[4,5],[6,7]],8,2)==8
    assert observed_distinct_experts([[0,1]]*4,8,2)==2
    assert expected_distinct_experts([.5]*4+[0]*4,4)==3.75

def test_mixed_payload_uses_stored_tensor_inventory():
    assert math.isclose(mixed_weight_bytes(111e9,'MXFP4',6e9,'BF16')/1e9,70.96875)
    with pytest.raises(ValueError): mixed_weight_bytes(-1,'MXFP4',6,'BF16')

@pytest.mark.parametrize('args',[(100,1,8,2),(100,50,8,8),(10,20,8,2)])
def test_invalid_moe_parameter_count(args):
    with pytest.raises(ValueError): moe_split(*args)

def test_invalid_topk_and_batch():
    with pytest.raises(ValueError): moe_params_read(25.2,3.8,128,8,0)
    with pytest.raises(ValueError): observed_distinct_experts([[0,0]],8,2)
    with pytest.raises(ValueError): expected_distinct_experts([.3,.3],2)

def test_missing_kv_head_does_not_impute():
    cfg={'num_hidden_layers':8,'num_attention_heads':8,'hidden_size':1024}
    fields,kv=config.inspect(cfg,verified_full_attention=True)
    assert fields['kv_heads'] is None and kv is None

def test_nested_language_config_takes_precedence_and_scope_is_explicit():
    cfg={'num_hidden_layers':100,'num_key_value_heads':64,'text_config':{'num_hidden_layers':8,'num_key_value_heads':2,'head_dim':64}}
    f,kv=config.inspect(cfg)
    assert f['layers']==8 and f['kv_heads']==2 and kv is None
    assert config.inspect(cfg,verified_full_attention=True)[1]==4096

def test_nondivisible_head_dim_not_guessed():
    f,kv=config.inspect({'num_hidden_layers':8,'num_key_value_heads':2,'hidden_size':100,'num_attention_heads':6},verified_full_attention=True)
    assert f['head_dim'] is None and kv is None
