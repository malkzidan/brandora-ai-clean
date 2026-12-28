import json, sys
sys.path.insert(0,'/tmp/wip'); sys.path.insert(0,'/tmp/wip/tests')
from app.offline_demo import OfflineHarness
from deployed_catalog import deployed_products
import app.chat.understanding as U
import app.pipeline.evidence_planner as ep
import app.conversation_api as capi

LIVE_VARIANT="63fbb504-03eb-56e3-98d0-3e4416246649"
class H(OfflineHarness):
    def __init__(self, **kw):
        super().__init__(**kw)
        products=deployed_products()
        for product in products:
            if str(product.get("id"))=="f1b7013e-2d4c-5aea-86a4-8615d667512d":
                for variant in product.get("variants", []):
                    if "160" in str(variant.get("optionValues", {})):
                        variant["id"]=LIVE_VARIANT
        self.backend.products[1]=products

sel={"productId":"f1b7013e-2d4c-5aea-86a4-8615d667512d","variantId":LIVE_VARIANT,
     "shownProductIds":["f1b7013e-2d4c-5aea-86a4-8615d667512d"]}
h=H(); scope=h.backend.scope(1,1); key=tuple(str(v) for v in (scope.business_id,scope.customer_id,scope.conversation_id))
seed=[("عايزة مفرش سرير كروشيه قطن","تمام، مفرش سرير كروشيه قطن: مقاس 120×180 بـ850 جنيه (متاح)، ومقاس 160×200 بـ1050 جنيه (متاح). تحب أنهي المقاس يناسبك أكتر؟"),
      ("160×200","مقاس 160×200 بـ1050 جنيه (متاح). محتاج كام قطعة؟"),
      ("اسمي ملك","تمام يا ملك، لسه محتاجين الكمية الأول. محتاج كام قطعة؟"),
      ("01015193700","تمام، لسه محتاجين الكمية الأول. محتاج كام قطعة؟")]
for t,r in seed:
    h.store(key,{"id":"s-%d"%abs(hash(t)),"senderType":"CUSTOMER","content":t})
    h.store(key,{"id":"r-%d"%abs(hash(t)),"senderType":"AI","content":r})
h.ai_selections[key]=sel
print("contact_detail:", U._contact_detail("شارع الهرم، الجيزة"))
j=h.send(h.body("شارع الهرم، الجيزة")).json()
print("reply:", (j.get("reply") or "")[:120])
print("selection:", j.get("selection"))
