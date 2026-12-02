"""Small synthetic training corpus and policy documents, NOT customer data."""
from .core import Document
TRAIN=['hotel lodging accommodation travel receipt reimbursement',
       'hotel lodging accommodation travel expenses supervisor approval',
       'invoice records retention archive years financial',
       'invoice records retention preserve statutory documents',
       'password credential security access reset',
       'password credential reset identity account security',
       'यात्रा होटल रसीद खर्च अनुमोदन', 'यात्रा होटल खर्च प्रतिपूर्ति',
       'अभिलेख चालान वर्ष संरक्षण', 'अभिलेख चालान वित्त वर्ष']
DOCS=[Document('retention','india',1,'Retention','Invoice records retention archive seven years.',frozenset({'staff'})),
      Document('travel','india',1,'Travel','Hotel lodging expenses require supervisor approval and a receipt.',frozenset({'staff'})),
      Document('hindi','india',1,'Travel Hindi','यात्रा होटल खर्च के लिए रसीद और अनुमोदन चाहिए।',frozenset({'staff'})),
      Document('password','india',1,'Security','Password credential reset requires identity verification.',frozenset({'staff'})),
      Document('secret','india',1,'Restricted','Hotel lodging accommodation reimbursement secret exception.',frozenset({'audit'})),
      Document('travel','eu',1,'EU Travel','Hotel lodging accommodation requires EU approval.',frozenset({'staff'}))]

