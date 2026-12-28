"""CH4-REF-01 B1 synthetic tests, no external data."""
import numpy as np
from swat_attr import decompose,excess_buckets,event_direct,stats,rawcheck
def test_attr_contingency_and_exact_equality():
    # threshold .5. Check strict inequality, both sufficient, and contributions below threshold.
    r=np.array([[1,0],[2,0],[1,1],[2,2],[0,2],[1.01,1.0]],dtype='f4')
    raw=r.mean(axis=1,dtype='f8')
    c,left,other,need,suff,rem,mis=decompose(r,raw,.5,[0])
    assert np.array_equal(left,other)
    assert not mis.any() and np.array_equal(left+c,raw)
    assert need.tolist()==[False,True,True,False,False,True]
    assert suff.tolist()==[False,True,False,True,False,True]
    assert rem.tolist()==[False,False,False,True,True,False]
    assert np.array_equal(need|rem,raw>.5)
def test_attr_minima():
    r=np.array([[0,0,0,0],[1,0,0,0],[4,0,0,0],[2,2,0,0],[2,2,2,0],[2,2,2,2]],dtype='f4')
    assert excess_buckets(r,r.mean(1),.25).tolist()==[0,0,1,2,3,4]
def test_event_uses_original_keys():
    r=np.array([1,0,0,0,0,0,0,0,0,0,1],dtype=bool)
    ev=dict(id='x',start=0,end=10,onset=0,offset=9)
    z=event_direct([ev],r,np.zeros_like(r),np.arange(11))[0]
    assert z['lost_event'] and z['R_n']==1 and z['delta_cover']==-.1
def test_exclude_steps_over_gap():
    result=stats(np.array([0.,1.,100.,102.]),np.arange(4),np.array([0,1,30,31]),
                 np.array([0,1,0,1],bool),'x')
    assert result['x_max_abs_step']==2 and result['x_change_n']==2
def test_physical_xml_reader_in_memory():
    import io,zipfile
    cols=['c'+str(i) for i in range(51)]
    words=['Timestamp',*cols,' 31/12/2015  09:01:58 PM','01/01/2016 00:00:00']
    alpha='ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    cells=[*alpha,*['A'+l for l in alpha]]
    def row(i,values):
        return '<row>'+''.join(f'<c r="{k}{i}"><v>{v}</v></c>' for k,v in zip(cells,values))+f'<c r="BA{i}" t="s"><v>9999999</v></c></row>'
    z=io.BytesIO();z.name='fixture'
    with zipfile.ZipFile(z,'w') as f:
        f.writestr('xl/sharedStrings.xml','<sst>'+''.join('<si><t>'+t+'</t></si>' for t in words)+'</sst>')
        f.writestr('xl/worksheets/sheet1.xml',row(2,range(52))+row(3,[52,*range(51)])+row(4,[53,*range(51)]))
    z.seek(0)
    t=np.array(['2015-12-31T21:01:58','2016-01-01T00:00:00'],dtype='datetime64[s]').astype('i8')
    assert rawcheck(z,cols,np.tile(np.arange(51),(2,1)).astype('f4'),t)['exact_numeric_cells_after_float32']==102
