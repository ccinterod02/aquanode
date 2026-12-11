import json
import sys
import time
import urllib.request

USAGE = '''\
Usage: python3 tools/jlc_live.py <list.json>
Live JLCPCB stock (internal API of their web site; use it sparingly).
list.json: {"group": [[role, lcsc_code, quantity, also_check_lcsc], ...], ...}'''

USER_AGENT = 'Mozilla/5.0 (X11; Linux x86_64)'
JLC_SEARCH = 'https://jlcpcb.com/api/overseas-pcb-order/v1/shoppingCart/smtGood/selectSmtComponentList'


def jlc(code):
    request = urllib.request.Request(JLC_SEARCH, method='POST',
                                     headers={'User-Agent': USER_AGENT, 'Content-Type': 'application/json'},
                                     data=json.dumps({"keyword": code, "currentPage": 1, "pageSize": 5}).encode())
    data = json.load(urllib.request.urlopen(request, timeout=20))
    for component in (((data.get('data') or {}).get('componentPageInfo') or {}).get('list') or []):
        if component.get('componentCode') == code:
            prices = component.get('componentPrices') or []
            unit_price = prices[0].get('productPrice') if prices else None
            return (component.get('componentModelEn'), component.get('stockCount'),
                    component.get('componentLibraryType'), unit_price)
    return None


def lcsc(code):
    request = urllib.request.Request(f'https://wmsc.lcsc.com/ftps/wm/product/detail?productCode={code}',
                                     headers={'User-Agent': USER_AGENT})
    result = (json.load(urllib.request.urlopen(request, timeout=20)).get('result') or {})
    return result.get('stockNumber')


if len(sys.argv) != 2 or sys.argv[1] in ('-h', '--help'):
    sys.exit(USAGE)

groups = json.load(open(sys.argv[1]))
for group, items in groups.items():
    print(f"## {group}")
    for role, code, quantity, check_lcsc in items:
        try:
            found = jlc(code)
            time.sleep(0.4)
            extra = ''
            if check_lcsc:
                extra = f" | LCSC={lcsc(code)}"
                time.sleep(0.4)
            if found:
                stock = found[1] or 0
                mark = 'OK  ' if stock >= quantity * 10 else ('LOW ' if stock >= quantity else 'NONE')
                print(f"  {mark} {role:<26} {code:<10} {found[0][:22]:<22} stock={found[1]!s:<9} "
                      f"type={found[2]!s:<9} ${found[3]}{extra}")
            else:
                print(f"  NONE {role:<26} {code:<10} NOT FOUND at JLCPCB{extra}")
        except Exception as e:
            print(f"  ?    {role:<26} {code:<10} error: {e}")
