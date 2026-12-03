"""Hand-authored span rankings; tests metric semantics, not a retrieval engine."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from shlh.rag.qualification import Gold,evaluate,paired_complete_counts,zero_event_upper
f=frozenset
G=[Gold('expense','en',(f({'limit'}),f({'approval','approval-alt'})),f({'limit','approval','approval-alt','general'})),
   Gold('retention','en',(f({'period'}),f({'exception'})),f({'period','exception','general'})),
   Gold('leave','hi',(f({'leave'}),),f({'leave','general'})),
   Gold('unknown','unanswerable',(),f({'general'})),
   Gold('revoked','forbidden',(),f())]
A={'expense':['limit','general'],'retention':['period','exception'],'leave':['general'],'unknown':['general'],'revoked':[]}
B={'expense':['limit','approval-alt'],'retention':['period','general'],'leave':['leave'],'unknown':[],'revoked':[]}
a,b=evaluate(G,A,2),evaluate(G,B,2)
report={'scope':'hand-authored rankings; no model or independent review','baseline':a,'candidate':b,'paired':paired_complete_counts(a,b),'zero_event_upper_95':{str(n):zero_event_upper(n) for n in (1,2,100,299,1000)}}
path=ROOT/'runs/ch17/qualification_r012.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('baseline','candidate')},indent=2))
