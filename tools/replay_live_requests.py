import json, sys
from pathlib import Path
sys.path.insert(0, '/tmp/wip'); sys.path.insert(0, '/tmp/wip/tests')
from app.offline_demo import OfflineHarness
from deployed_catalog import deployed_products
import app.pipeline.evidence_planner as ep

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

orig_line=ep._line_in_view
def line_patched(query, result, products, history):
    r=orig_line(query, result, products, history)
    print("  _line_in_view pids=%d hist_refs=%d -> %s" % (len(query.product_ids),
          len(getattr(history,'references',()) or ()), getattr(r,'name',None)))
    return r
ep._line_in_view=line_patched
orig_mq=ep._missing_line_question
def mq_patched(product, query, language, history=None):
    r=orig_mq(product, query, language, history)
    print("  _missing_line_question ->", r, "| last assistant:", ep._last_assistant_text(history)[:70].replace("\n"," "))
    return r
ep._missing_line_question=mq_patched

def replay(req_path, seed_turns=()):
    body=json.loads(Path(req_path).read_text())["body"]
    h=H()
    scope=h.backend.scope(1,1)
    key=tuple(str(v) for v in (scope.business_id, scope.customer_id, scope.conversation_id))
    for text, reply in seed_turns:
        h.store(key, {"id": "seed-%d" % abs(hash(text)), "senderType": "CUSTOMER", "content": text})
        h.store(key, {"id": "seedr-%d" % abs(hash(text)), "senderType": "AI", "content": reply})
    h.ai_selections[key]=body["lastSelection"]      # exactly what the live request carried
    print("REPLAY", Path(req_path).name, "|", body["message"], "| lastSelection.variantId:", body["lastSelection"]["variantId"])
    r=h.send(h.body(body["message"]))
    j=r.json() if r.status_code==200 else {}
    print("  status:", r.status_code)
    print("  reply:", (j.get("reply") or r.text)[:150].replace("\n"," | "))
    print("  selection:", j.get("selection"))

seed=[("عايزة مفرش سرير كروشيه قطن","تمام، مفرش سرير كروشيه قطن: مقاس 120×180 بـ850 جنيه (متاح)، ومقاس 160×200 بـ1050 جنيه (متاح). تحب أنهي المقاس يناسبك أكتر؟"),
      ("160×200","مقاس 160×200 بـ1050 جنيه (متاح). محتاج كام قطعة؟")]
replay('/downloads/turn3-name.request-c508a9f6.json', seed)
print()
replay('/downloads/turn6-confirm.request-52380995.json', seed+[("اسمي ملك","تحب أنهي المقاس: 120×180 ولا 160×200؟")])
