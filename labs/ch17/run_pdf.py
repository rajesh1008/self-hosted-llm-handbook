"""Execute actual local PDF parser on a constructed two-page layout. No OCR or LLM."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from shlh.rag.pdf_source import extract,table_row,verify
from shlh.rag.pdf_fixture import make_pdf,PLAN


def main():
    raw=make_pdf(); art=extract(raw,PLAN)
    out=ROOT/'runs/ch17';out.mkdir(exist_ok=True)
    (out/'policy_fixture_r009.pdf').write_bytes(raw)
    record={'scope':'synthetic two-page PDF, actual pinned CPU extraction, no OCR, no LLM',
            'artifact':art,'hotel':table_row(art,2,1),'verified':verify(raw,PLAN,art)}
    (out/'pdf_fixture_r009.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))

if __name__=='__main__':main()
