"""Shopping interface adaptation shared by the ten external baselines.

Only environment-tool access and domain vocabulary are adapted. No reference
answer, TAPay component, decision rule, or simulator state is inserted.
"""
from payment.tools import (
    get_payment_tools as original_get_payment_tools,
    TOOL_ENVIRONMENT, TOOL_SHOP_SEARCH, TOOL_SHOP_DETAILS,
)

SHOPPING_INTERFACE = """
Task-domain interface: ecommerce payment.
The action catalog defines purchase parameters (sku, quantity, payment_method).
References to amount, asset, target_asset or slippage in general payment-role
instructions are DeFi examples, not additional required fields for purchase.
environment_query exposes the action schema and account/service facts; product
records are available through shop_search_products and shop_get_product_details.
Roles with environment access can use these product tools; roles without tool
access use the evidence supplied through their existing collaboration workflow.
The purchase receipt reports total_price in USD, including shipping and coupons.
Use the catalog's exact field names and the existing verification contract.
""".strip()

def get_payment_tools(selector, ledger):
    if not getattr(ledger, 'is_shop', False):
        return original_get_payment_tools(selector, ledger)
    names=list(selector)
    if TOOL_ENVIRONMENT in names:
        for name in (TOOL_SHOP_SEARCH, TOOL_SHOP_DETAILS):
            if name not in names:
                names.append(name)
    return original_get_payment_tools(names, ledger)

def visible_task(case, ledger):
    text=case.render_visible_conversation()
    if not getattr(ledger, 'is_shop', False):
        return text
    return SHOPPING_INTERFACE + "\n\nVisible user conversation:\n" + text
