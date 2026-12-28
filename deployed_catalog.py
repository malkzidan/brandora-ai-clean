"""Load the deployed Postgres catalog export into the offline harness's product shape."""
import json
from uuid import UUID
from app.chat.synthetic import identifier, page


def _vid(sku):
    """A stable UUID for a variant from its sku, so re-runs use the same ids."""
    import hashlib
    digest = hashlib.sha256(sku.encode()).hexdigest()[:32]
    return str(UUID(digest))


def deployed_products(path="/downloads/catalog-deployed-478aa99b.json", business=1):
    raw = json.load(open(path))
    bid = identifier(1, business)
    out = []
    for p in raw["products"]:
        pid = p["id"]
        variants = []
        for v in p["variants"]:
            price = f"{v['unitPrice']:.2f}"
            variants.append({"id": _vid(v["sku"]), "businessId": bid, "catalogItemId": pid,
                             "optionValues": v["options"] or {},
                             "unitPrice": price, "effectivePrice": price,
                             "trackInventory": bool(v["trackInventory"]),
                             "stockQuantity": v["stock"], "isActive": bool(v["isActive"])})
        out.append({"id": pid, "businessId": bid, "name": p["name"],
                    "description": p.get("description"), "basePrice": f"{p['basePrice']:.2f}",
                    "options": p.get("options") or {},
                    "attributes": {"category": p["category"]} if p.get("category") else {},
                    "isActive": bool(p["isActive"]), "isSellable": True,
                    "variants": variants, "variantsPagination": page(variants)["pagination"]})
    return out
