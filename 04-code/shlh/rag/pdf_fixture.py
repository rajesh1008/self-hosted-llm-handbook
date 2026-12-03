"""Original fictional Saffron Ledger test fixture. Not real policy or a production parser benchmark."""
from .pdf_source import Region

PLAN = (Region(1,(30,30,280,180),'text'),Region(1,(310,30,570,180),'text'),Region(2,(30,30,570,180),'table'))


def make_pdf():
    import pymupdf as pm
    with pm.open() as doc:
        p=doc.new_page(width=600,height=400)
        # Draw the right column first: content-stream order is deliberately not reading order.
        p.insert_text((320,55),'Staff must retain a receipt.',fontsize=12)
        p.insert_text((320,80),'Effective 1 December 2026.',fontsize=12)
        p.insert_text((40,55),'Travel policy, revision 2.',fontsize=12)
        p.insert_text((40,80),'Supervisor approval required.',fontsize=12)
        p=doc.new_page(width=600,height=400)
        for x in (40,260,550):p.draw_line((x,40),(x,130))
        for y in (40,70,100,130):p.draw_line((40,y),(550,y))
        for i,(a,b) in enumerate((('Category','Limit (INR)'),('Hotel','8000'),('Taxi','1200'))):
            p.insert_text((50,60+30*i),a,fontsize=12);p.insert_text((270,60+30*i),b,fontsize=12)
        return doc.tobytes(no_new_id=True)
