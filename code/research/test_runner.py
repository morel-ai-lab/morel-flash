"""Independent checks on the generator, metrics and run lifecycle."""
import json
import pytest
from research import runner as r, tasks as t


def small():
    return dict(r.STUDY, phase='explore', sizes=[32], tasks=['pair'], models=['bind'], seeds=[17], tokens=768)


@pytest.mark.parametrize('bad',[{'tokens':0},{'tokens':131328},{'tokens':True},{'tokens':385},
                                 {'sizes':[128]},{'models':['bind','bind']},{'seeds':[-1]},
                                 {'tasks':[]},{'batch':128},{'phase':'study'}])
def test_config(bad):
    with pytest.raises(ValueError):
        r.validate({**small(),**bad})


def test_grid_and_partitions():
    assert len({r.key(j) for j in r.grid(r.STUDY)})==60
    train,test=t.partition()
    assert len(train)==3968 and len(test)==64
    assert len({frozenset(row) for row in train+test})==4032
    for a,b in train+test:
        assert a[0]<b[0] and a[1]!=b[1] and a[2]!=b[2]
    files=t.generate(small())
    assert files==t.generate(small())
    assert files['pair-17.bin']!=t.generate(dict(small(),seeds=[18]))['pair-18.bin']
    for name,raw in files.items():
        length=t.EVAL['pair'].get(name.split('.')[0],8)
        for off in range(0,len(raw),24*(length+1)):
            row=raw[off:off+length]
            plain=[v for v in row if v!=16]
            semantic=tuple(tuple(plain[j:j+3]) for j in (0,3))
            assert semantic in (train if name=='pair-17.bin' else test)


def test_paired_layout_and_copy_control():
    examples=t.generate(small())
    ref=None
    for tag,length in t.EVAL['pair'].items():
        raw=examples[tag+'.bin'];width=length+1
        rows=[raw[i:i+width] for i in range(0,len(raw),width)]
        assert len(rows)==1536
        plain=[[x for x in row if x!=16] for row in rows]
        if ref is None:ref=plain
        assert plain==ref
        if tag=='gap16':assert all(row[1]==row[5]==16 for row in rows)
        for row in plain:
            q=row[-2]-17
            hit=[a for a in (row[:3],row[3:6]) if a[0]==q%8]
            expected=sorted(hit[0])[1+q//8] if hit else 33
            assert expected==row[-1]
        perfect=[row[-1] for row in rows]
        s,errors=t.pair_scores(raw,length,perfect)
        assert not errors and s['both']==s['with_none']==s['positive']==1 and s['missing_error']==0
        pred=[sorted(row[3:6])[1+(row[-2]-17)//8] for row in plain]
        s,_=t.pair_scores(raw,length,pred)
        assert s['both']==s['changed']==0 and s['positive']==.5 and s['missing_error']==1
        s,_=t.pair_scores(raw,length,[33]*len(rows))
        assert s['positive']==s['missing_error']==0
        with pytest.raises(ValueError):t.pair_scores(raw,length,perfect[:-1])


def test_missing_damaged_and_rehashed(tmp_path,monkeypatch):
    monkeypatch.setattr(r,'BIN',t.ROOT/'research/tasks.py')
    c=small(); m=r.prepare(tmp_path,c)
    assert r.prepare(tmp_path,c)==m
    with pytest.raises(ValueError,match='incomplete'):r.audit(tmp_path)
    with pytest.raises(ValueError,match='different'):r.prepare(tmp_path,dict(c,seeds=[18]))
    data=t.generate(c);j=m['grid'][0];p=tmp_path/'runs'/(r.key(j)+'.json')
    raw=dict(**j,**r.shape(j),losses=[1.]*4,train_s=.1,rss_kib=1,eval={})
    for tag,length in t.EVAL['pair'].items():
        raw['eval'][tag]=dict(nll=[1.]*1536,pred=list(data[tag+'.bin'][length::length+1]),time_ms=[1,3,2])
    # Integrity fixtures live only under pytest's temporary directory.
    rec=dict(job=j,raw=raw,metrics=r.measures(j,raw,data),manifest=t.digest(r.canonical(m)),
             wall_s=1.,sampled_kib=1,estimate_bytes=r.estimate(j))
    r.seal(p,rec);assert len(r.audit(tmp_path)[1])==1
    assert r.resume(tmp_path)==0
    box=json.loads(p.read_bytes()); box['body']['raw']['eval']['t8']['pred'][0]=33
    p.write_bytes(r.canonical(box))
    with pytest.raises(ValueError,match='damaged'):r.audit(tmp_path)
    r.seal(p,box['body'])
    with pytest.raises(ValueError,match='summary'):r.audit(tmp_path)
    (tmp_path/'data'/'t8.bin').write_bytes(b'changed')
    with pytest.raises(ValueError,match='input changed'):r.audit(tmp_path)


def test_failed_run_is_not_resumed_as_complete(tmp_path,monkeypatch):
    monkeypatch.setattr(r,'BIN',t.ROOT/'research/tasks.py')
    r.prepare(tmp_path,small())
    def fail(*_):raise RuntimeError('test failure')
    monkeypatch.setattr(r,'execute_one',fail)
    with pytest.raises(RuntimeError):r.resume(tmp_path)
    assert len(list((tmp_path/'failures').glob('*.json')))==1
    assert not r.audit(tmp_path,partial=True)[1]
