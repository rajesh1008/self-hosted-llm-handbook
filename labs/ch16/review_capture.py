"""Convert a manually calibrated synthetic or authorised native capture into a ledger row.
This is not automatic acoustic detection or proof of calibration. Review the raw
capture, device/lock records, quality and privacy evidence independently first.
"""
import argparse,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from shlh.audio.alignment import review_digest
from shlh.audio.capture_evidence import capture_record

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('wav','annotation','software_observation'):p.add_argument(arg,type=pathlib.Path)
    a=p.parse_args()
    if not sys.stdin.isatty() or not sys.stdout.isatty():p.error('review in a private interactive terminal')
    if a.wav.stat().st_size>500_000_000:p.error('reference capture exceeds teaching bound')
    annotation=json.loads(a.annotation.read_text());obs=json.loads(a.software_observation.read_text())
    d=review_digest(annotation)
    print(json.dumps(annotation,indent=2,ensure_ascii=False))
    if input('Approve exact annotation and reviewed physical evidence? Type '+d+': ').strip()!=d:return
    row=capture_record(a.wav.read_bytes(),annotation,d,obs)
    print(json.dumps(row,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
