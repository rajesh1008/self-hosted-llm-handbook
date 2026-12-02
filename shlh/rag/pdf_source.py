"""Pinned, bounded PDF extraction for reviewed layouts, not automatic document understanding.
Coordinates are PyMuPDF's unrotated page coordinates in points, origin top-left.
The region plan is approved separately against the rendered page. No OCR fallback.
"""
from dataclasses import dataclass, asdict
from hashlib import sha256
from importlib.metadata import version
import json
import math

PIN = '1.26.7'
SCHEMA = 'reviewed-pdf-regions/1'


def hash_bytes(data):
    return sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


@dataclass(frozen=True)
class Region:
    page: int  # one-based physical page, not the printed page label
    box: tuple[float, float, float, float]
    kind: str  # 'text' or 'table'


def extract(raw: bytes, plan: tuple[Region, ...]):
    import pymupdf as pm
    if version('PyMuPDF') != PIN:
        raise RuntimeError('unapproved extractor version')
    if not 0 < len(raw) <= 20_000_000 or not 0 < len(plan) <= 500:
        raise ValueError('source or plan outside lab bounds')
    source = hash_bytes(raw)
    plan_hash = hash_bytes(canonical([asdict(r) for r in plan]))
    rows = []
    prior = []
    with pm.open(stream=raw, filetype='pdf') as doc:
        if not doc.is_pdf or doc.needs_pass or doc.page_count > 100:
            raise ValueError('unapproved document')
        for i, r in enumerate(plan):
            if type(r.page) is not int or not 1 <= r.page <= doc.page_count or r.kind not in {'text','table'}:
                raise ValueError('invalid region')
            if len(r.box) != 4 or not all(math.isfinite(x) for x in r.box):
                raise ValueError('invalid coordinates')
            page = doc[r.page-1]; rect = pm.Rect(r.box)
            if page.rotation != 0 or rect.is_empty or not page.rect.contains(rect):
                raise ValueError('unsupported rotation or region')
            if any(p == r.page and (b & rect).get_area() > 0 for p,b in prior):
                raise ValueError('overlapping regions require review')
            prior.append((r.page,rect))
            if r.kind == 'text':
                content = page.get_text('text', clip=rect, sort=True).strip()
                if not content:
                    raise ValueError('empty text; route to separate OCR review')
            else:
                tables = page.find_tables(clip=rect).tables
                if len(tables) != 1:
                    raise ValueError('expected exactly one table')
                t = tables[0]
                cells = t.extract()
                if t.row_count < 2 or t.col_count < 2 or any(len(row) != t.col_count for row in cells):
                    raise ValueError('unsupported table geometry')
                if any(c is None for row in cells for c in row):
                    raise ValueError('merged or missing cells require review')
                content = {'cells': cells, 'cell_boxes': [[list(b) if b else None for b in row.cells] for row in t.rows]}
                if any(b is None for row in content['cell_boxes'] for b in row):
                    raise ValueError('missing cell coordinates')
            record = {'ordinal': i, 'page': r.page, 'box': list(r.box), 'kind': r.kind, 'content': content}
            record['content_sha256'] = hash_bytes(canonical(record))
            rows.append(record)
    result = {'schema': SCHEMA,'pdf_sha256':source,'extractor':f'PyMuPDF=={PIN}', 'plan_sha256':plan_hash, 'regions':rows}
    result['extraction_sha256'] = hash_bytes(canonical(result))
    return result


def verify(raw, plan, artifact):
    """Re-extract with the same reviewed plan; never search for a matching phrase elsewhere."""
    try:
        return extract(raw,plan) == artifact
    except (ValueError,RuntimeError,TypeError):
        return False


def table_row(artifact, ordinal, row):
    """Header + row context. Preserve units in header. Return an extraction-bound locator."""
    region = artifact['regions'][ordinal]
    if region['ordinal'] != ordinal or region['kind'] != 'table' or type(row) is not int or not 1 <= row < len(region['content']['cells']):
        raise ValueError('invalid row')
    cells = region['content']['cells']
    return {'extraction_sha256':artifact['extraction_sha256'],'region_sha256':region['content_sha256'],
            'page':region['page'],'row':row,'header':cells[0], 'values':cells[row],
            'boxes':region['content']['cell_boxes'][row]}


def row_document(artifact, ordinal, row, *, doc_id, tenant, revision, roles):
    """One reviewed row as a derived representation; source wording is in cells, not the separators."""
    from .core import Document
    locator=table_row(artifact,ordinal,row)
    text='; '.join(f'{k}: {v}' for k,v in zip(locator['header'],locator['values']))
    doc=Document(doc_id,tenant,revision,'Reviewed PDF table row',text,frozenset(roles))
    return doc,locator


def verify_row_hit(raw,plan,artifact,locator,doc,hit,current):
    """Both extraction integrity and current ACL/revision must hold; not semantic approval."""
    try:
        if not verify(raw,plan,artifact):return False
        regions=[r for r in artifact['regions'] if r['content_sha256']==locator['region_sha256']]
        if len(regions)!=1:return False
        rebuilt, expected=row_document(artifact,regions[0]['ordinal'],locator['row'],doc_id=doc.doc_id,tenant=doc.tenant,revision=doc.revision,roles=doc.roles)
        return (expected==locator and rebuilt==doc and hit.chunk.source_id==doc.doc_id and hit.chunk.revision==doc.revision and hit.chunk.text==doc.body and current(hit))
    except (ValueError,TypeError,KeyError,IndexError,RuntimeError):return False
