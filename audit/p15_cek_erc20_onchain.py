"""Apakah 829 akun bersel kosong benar-benar tanpa transfer ERC20 saat dataset diambil?

Membaca event Transfer (ERC20, 3 topik) dari node Ethereum publik, tanpa API key, lalu membandingkannya
dengan kolom 'Total ERC20 tnxs'. Kontrol: 100 akun fraud berkode spasi (1-5 transfer) dan 74 akun sah
dengan angka 0 (sampel acak, random_state=1). Bukan hasil model, jadi tidak ada hubungannya dengan run Kaggle.

  python audit/p15_cek_erc20_onchain.py pindai <folder> <blok awal> <blok akhir>   (kelipatan 10.000)
  python audit/p15_cek_erc20_onchain.py ringkas <folder> [keluaran.csv]

Potongan disimpan satu per satu, jadi pemindaian bisa dilanjutkan atau dibagi per rentang blok
(maksimal sekitar 4 proses bersamaan). Rentang yang dipakai: 0-11.500.000.
"""
import json, sys, time, os, glob, random, collections, urllib.request
import pandas as pd

NODE = 'https://rpc.mevblocker.io'
LANGKAH = 10000
TRANSFER = '0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef'
N = 'Total ERC20 tnxs'

d = pd.read_csv('data/transaction_dataset.csv', keep_default_na=False, na_values=[''])
d.columns = [c.strip() for c in d.columns]
d['a'] = d.Address.str.lower()
sah = d.a.str.fullmatch('0x[0-9a-f]{40}')
kosong = d[N].isna()
grup = {
    'kosong': d.a[kosong & sah],
    'spasi': d.a[(d.FLAG == 1) & (d['ERC20 most sent token type'] == ' ') & (d[N] <= 5)].sample(100, random_state=1),
    'nol': d.a[(d.FLAG == 0) & (d[N] == 0)].sample(74, random_state=1),
}
grup = {k: sorted(set(v)) for k, v in grup.items()}
peta = {x: k for k, v in grup.items() for x in v}
topik = ['0x' + x[2:].rjust(64, '0') for x in sorted(peta)]   # node menerima maksimal 1.000 topik


def ambil(folder, blok, arah):
    f = f'{folder}/{blok}_{arah}.json'
    if os.path.exists(f):
        return True
    t = [TRANSFER, topik] if arah == 'out' else [TRANSFER, None, topik]
    q = json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'eth_getLogs', 'params': [
        {'fromBlock': hex(blok), 'toBlock': hex(blok + LANGKAH - 1), 'topics': t}]}).encode()
    for i in range(6):
        try:
            r = urllib.request.Request(NODE, q, {'content-type': 'application/json', 'user-agent': 'python-research-script'})
            x = json.load(urllib.request.urlopen(r, timeout=10))
            if isinstance(x.get('result'), list):
                h = [[int(l['blockNumber'], 16), l['address'], '0x' + l['topics'][1][-40:], '0x' + l['topics'][2][-40:],
                      len(l['topics']), l['transactionHash'], l['data'][:66]] for l in x['result'] if len(l['topics']) >= 3]
                json.dump(h, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
                return True
        except Exception:
            pass
        time.sleep(min(8, 2 ** i) + random.random())
    print('GAGAL', blok, arah)
    return False


def pindai(folder, awal, akhir):
    os.makedirs(folder, exist_ok=True)
    ok = [ambil(folder, b, a) for b in range(awal, akhir, LANGKAH) for a in ('in', 'out')]
    print(f'{awal}-{akhir}: {sum(ok)} dari {len(ok)} potongan')


def ringkas(folder, keluar=None):
    ada = {os.path.basename(f)[:-5] for f in glob.glob(folder + '/*_*.json')}
    kurang = [(b, a) for b in range(0, 11500000, LANGKAH) for a in ('in', 'out') if f'{b}_{a}' not in ada]
    print('potongan yang belum ada pada blok 0-11,5 juta:', len(kurang))
    E = collections.defaultdict(set)
    for f in glob.glob(folder + '/*_*.json'):
        for r in json.load(open(f)):
            if r[4] == 3 and r[0] < 11500000:
                for x in {r[2], r[3]} & set(peta):
                    E[x].add(tuple(r))
    B = {x: sorted(r[0] for r in v) for x, v in E.items()}
    n = d.drop_duplicates('a').set_index('a')[N]
    hit = lambda x, c: sum(b < c for b in B.get(x, []))
    cocok = {c: sum(hit(x, c) == n[x] for x in grup['spasi']) for c in range(5000000, 11500001, 10000)}
    m = max(cocok.values()); J = [c for c in cocok if cocok[c] == m]
    print('alamat tidak sah:', d[~sah].groupby(kosong[~sah].map({True: 'kosong', False: 'lain'})).size().to_dict())
    print(f'kontrol spasi: cocok persis paling banyak {m} dari {len(grup["spasi"])}, pada blok {J[0]}-{J[-1]}')
    for c in (3500000, 7000000, J[0], J[-1], 8000000, 9000000, 11500000):
        print(f'akun dengan >=1 transfer sebelum blok {c}:', {k: sum(hit(x, c) > 0 for x in v) for k, v in grup.items()})
    print('transfer pertama akun kosong:', min((B[x][0] for x in grup['kosong'] if x in B), default=None))
    if keluar:
        pd.DataFrame([{'address': x, 'group': peta[x], 'dataset_erc20_tnxs': n[x], f'onchain_before_{J[0]}': hit(x, J[0]),
                       f'onchain_before_{J[-1]}': hit(x, J[-1]), 'first_transfer_block': B[x][0] if x in B else None}
                      for x in sorted(peta, key=lambda x: (peta[x], x))]).to_csv(keluar, index=False)


if __name__ == '__main__':
    if sys.argv[1] == 'pindai':
        pindai(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        ringkas(*sys.argv[2:4])
