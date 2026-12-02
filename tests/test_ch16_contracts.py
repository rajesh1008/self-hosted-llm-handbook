from shlh.audio.contracts import Turn, attribute_word, corpus_wer, edit_distance, PlaybackFence
import pytest

def test_edit_distance():
    assert edit_distance('kitten', 'sitting') == 3
    assert edit_distance([], ['a']) == 1
    assert edit_distance(['a'], []) == 1

def test_micro_wer_includes_silence_insertions():
    assert corpus_wer([('pay tax now','pay now'), ('','hello')]) == (2,3,2/3)
    assert corpus_wer([('','noise'),('A','a')]) == (1,1,1.)
    with pytest.raises(ValueError): corpus_wer([('','hello')])

def test_unicode_normalisation():
    assert corpus_wer([('café','CAFE\u0301')]) == (0,1,0.)

def test_attribution_overlap_ambiguity():
    ts = [Turn(0,2,'A'),Turn(1,3,'B')]
    assert attribute_word(0,1,ts) == 'A'
    assert attribute_word(1,2,ts) == 'UNKNOWN'
    assert attribute_word(3,4,ts) == 'UNKNOWN'
    assert attribute_word(2,3,ts) == 'B'

def test_no_double_count():
    assert attribute_word(0,2,[Turn(0,.6,'A'),Turn(0,.6,'A'),Turn(1,2,'B')]) == 'B'
    with pytest.raises(ValueError): Turn(1,0,'A')

def test_barge_in_fence():
    f = PlaybackFence()
    assert f.enqueue(0,b'old')
    assert f.interrupt() == 1
    assert not f.enqueue(0,b'late')
    assert f.dequeue() is None
    assert f.enqueue(1,b'new')
    assert f.dequeue() == b'new'
