import struct
import pytest
from shlh.gguf import format as G, grammar as GR


def sample(tmp_path):
    p = tmp_path/'sample.gguf'
    G.write(p, {'general.alignment':32}, [G.TensorInfo('a',(8,),0,data=bytes(32)),G.TensorInfo('b',(8,),0,data=bytes(32))])
    return p

@pytest.mark.parametrize('with_data',[False, True])
def test_truncated_payload_rejected(tmp_path,with_data):
    p=sample(tmp_path); p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError,match='truncated'): G.read(p,with_data=with_data)

def test_overlapping_tensor_header(tmp_path):
    p=sample(tmp_path); b=bytearray(p.read_bytes()); g=G.read(p,False)
    # Locate the exact b tensor descriptor (length/name/dims/type/offset).
    desc=struct.pack('<Q',1)+b'b'+struct.pack('<IQIQ',1,8,0,32)
    i=b.index(desc); struct.pack_into('<Q',b,i+len(desc)-8,0); p.write_bytes(b)
    with pytest.raises(ValueError,match='overlapping'): G.read(p,False)

@pytest.mark.parametrize('off,val,fmt',[(4,99,'<I'),(8,2**63,'<Q'),(16,2**63,'<Q')])
def test_invalid_header_counts_version(tmp_path,off,val,fmt):
    p=sample(tmp_path); b=bytearray(p.read_bytes()); struct.pack_into(fmt,b,off,val);p.write_bytes(b)
    with pytest.raises(ValueError):G.read(p,False)

def test_header_limit(tmp_path):
    p=sample(tmp_path)
    with pytest.raises(ValueError): G.read(p,False,max_header=24)

@pytest.mark.parametrize('dims',[(),(0,),(-1,), (1,1,1,1,1)])
def test_invalid_dims(dims):
    with pytest.raises(ValueError):G.tensor_nbytes(0,dims)

def test_unsupported_type():
    with pytest.raises(ValueError):G.tensor_nbytes(999,(32,))

def test_zero_allowed_mass():
    with pytest.raises(ValueError,match='no positive'):GR.greedy_constrained(lambda _: {'x':1.0}, [('y',)])

def test_prefix_overlap():
    with pytest.raises(ValueError,match='stop token'):GR.greedy_constrained(lambda _: {'a':1.0}, [('a',),('a','b')])

def test_bad_probability():
    with pytest.raises(ValueError,match='distribution'):GR.greedy_constrained(lambda _: {'a':2.0}, [('a',)])


def test_payload_digest_distinguishes_weights_from_template(tmp_path):
    from local.llamacpp.gguf_inventory import tensor_payload_digest, file_sha256
    p=tmp_path/'x.gguf'; t=G.TensorInfo('a',(8,),0,data=bytes(32))
    G.write(p,{'tokenizer.chat_template':'a'},[t]); first=G.read(p,False)
    payload=tensor_payload_digest(p,first);whole=file_sha256(p);meta=G.metadata_digest(first)
    G.write(p,{'tokenizer.chat_template':'much longer template'},[t]);second=G.read(p,False)
    assert G.metadata_digest(second)!=meta and file_sha256(p)!=whole
    assert tensor_payload_digest(p,second)==payload
    t.data=bytes([1])+bytes(31);G.write(p,{'tokenizer.chat_template':'much longer template'},[t]);third=G.read(p,False)
    assert tensor_payload_digest(p,third)!=payload and G.metadata_digest(third)==G.metadata_digest(second)


def test_inventory_lock_cannot_truncate_other_schema(tmp_path):
    from local.llamacpp.gguf_inventory import main
    p=sample(tmp_path); lock=tmp_path/'lock.json';lock.write_text('{"models":[]}')
    with pytest.raises(ValueError,match='separate'):main([str(p),'--lock',str(lock)])
    assert lock.read_text()=='{"models":[]}'
    with pytest.raises(SystemExit):main([str(p),'--lock',str(lock),'--no-file-hash'])
