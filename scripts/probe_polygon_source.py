import json
import re
import urllib.request
from common import ROOT

out=ROOT/'data/polygon-source';out.mkdir(parents=True,exist_ok=True)
url='https://universe.roboflow.com/daniel-kaldheim-4f58q/price-tags-c79pp/browse'
try:
    raw=urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=40).read().decode('utf-8')
    (out/'public-page.html').write_text(raw,encoding='utf-8')
    match=re.search(r'<script[^>]*id="__NEXT_DATA__"[^>]*>(.*?)</script>',raw,re.S)
    if match:
        data=json.loads(match.group(1));(out/'public-metadata.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
        print(json.dumps(data.get('props',{}).get('pageProps',{}),ensure_ascii=True)[:8000])
    else: print('Public page loaded; no embedded annotation metadata. HTML bytes:',len(raw))
except Exception as e:
    (out/'download-status.json').write_text(json.dumps({'url':url,'error':str(e)}),encoding='utf-8');print(type(e).__name__,str(e))
